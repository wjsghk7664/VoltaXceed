#include "ds41/ds41_remote_pp.h"

#include "ds41/ds41_engine.h"
#include "ds41/ds41_qsfp.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_set>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

namespace vx::ds41 {

namespace {

inline int remote_pp_io_timeout_ms() {
  if (const char* ev = std::getenv("VXDS_REMOTE_PP_TIMEOUT_MS"); ev && *ev) {
    const int v = std::atoi(ev);
    if (v != 0) return v;
  }
  return 30000;
}

inline int remote_pp_load_timeout_ms() {
  if (const char* ev = std::getenv("VXDS_REMOTE_PP_LOAD_TIMEOUT_MS"); ev && *ev) {
    const int v = std::atoi(ev);
    if (v > 0) return v;
  }
  return 300000;
}

inline void spec_tree_to_wire(const SpecTree& t, SpecTreeWire* w) {
  *w = SpecTreeWire{};
  w->M = std::clamp(t.M, 0, Config::kMaxSpecWindow);
  w->is_tree = t.is_tree ? 1 : 0;
  for (int i = 0; i < w->M; ++i) {
    w->tok[i] = t.tok[i];
    w->parent[i] = t.parent[i];
    w->depth[i] = t.depth[i];
  }
}

inline void spec_tree_from_wire(const SpecTreeWire& w, SpecTree* t) {
  *t = SpecTree{};
  t->M = std::clamp(w.M, 0, Config::kMaxSpecWindow);
  t->is_tree = (w.is_tree != 0);
  for (int i = 0; i < t->M; ++i) {
    t->tok[i] = w.tok[i];
    t->parent[i] = w.parent[i];
    t->depth[i] = w.depth[i];
  }
  if (t->M > 0) t->finalize_masks();
}

inline bool send_load_ack(QsfpLink& link, const PpLoadAckMsg& ack, const std::string& detail, std::string* err) {
  PpLoadAckMsg hdr = ack;
  hdr.detail_bytes = static_cast<uint32_t>(detail.size());
  if (detail.empty()) {
    return link.send_frame(MsgType::PpLoadAck, &hdr, sizeof(hdr), err);
  }
  const void* ptrs[2] = {&hdr, detail.data()};
  const uint64_t lens[2] = {sizeof(hdr), static_cast<uint64_t>(detail.size())};
  return link.send_frame_iov(MsgType::PpLoadAck, ptrs, lens, 2, err);
}

inline bool recv_load_ack(QsfpLink& link, PpLoadAckMsg* out_ack, std::string* out_detail, std::string* err) {
  FrameHeader fh{};
  if (!link.recv_header(&fh, err)) return false;
  if (static_cast<MsgType>(fh.type) != MsgType::PpLoadAck) {
    if (err) *err = "Expected PpLoadAck (got MsgType " + std::to_string(fh.type) + ")";
    return false;
  }
  if (fh.payload_bytes < sizeof(PpLoadAckMsg)) {
    if (err) *err = "Truncated PpLoadAck frame";
    return false;
  }
  PpLoadAckMsg ack{};
  if (!link.recv_payload(&ack, sizeof(ack), err)) return false;
  const uint64_t rem = fh.payload_bytes - sizeof(ack);
  if (rem != static_cast<uint64_t>(ack.detail_bytes)) {
    if (err) *err = "PpLoadAck detail_bytes mismatch";
    return false;
  }
  if (out_detail) out_detail->clear();
  if (rem > 0) {
    if (rem > (16ULL << 20)) {
      if (err) *err = "PpLoadAck detail exceeds 16 MiB";
      return false;
    }
    std::string det(static_cast<size_t>(rem), '\0');
    if (!link.recv_payload(det.data(), rem, err)) return false;
    if (out_detail) *out_detail = std::move(det);
  }
  if (out_ack) *out_ack = ack;
  return true;
}

}  // namespace

struct RemotePpClient::Impl {
  QsfpLink link;
  std::string peer_label;
  RemotePpCaps caps{};
  RemotePpLoadInfo load_info{};
  bool connected = false;
  bool ready = false;
  mutable std::mutex stats_mu;
  RemotePpStats stats{};
};

RemotePpClient::RemotePpClient() : impl_(std::make_unique<Impl>()) {}
RemotePpClient::~RemotePpClient() { shutdown(); }

bool RemotePpClient::is_connected() const { return impl_ && impl_->connected && impl_->link.is_connected(); }
bool RemotePpClient::is_ready() const { return impl_ && impl_->ready && impl_->link.is_connected(); }
bool RemotePpClient::is_pipelined_capable() const {
  return is_ready() && ((impl_->caps.cap_flags & kPpWorkerCapMicrobatch) != 0u);
}
const RemotePpCaps& RemotePpClient::caps() const { return impl_->caps; }
const RemotePpLoadInfo& RemotePpClient::load_info() const { return impl_->load_info; }
std::string RemotePpClient::peer_label() const { return impl_ ? impl_->peer_label : std::string{}; }

RemotePpStats RemotePpClient::stats() const {
  if (!impl_) return RemotePpStats{};
  std::lock_guard<std::mutex> lk(impl_->stats_mu);
  return impl_->stats;
}

void RemotePpClient::shutdown() {
  if (!impl_) return;
  if (impl_->link.is_connected()) {
    impl_->link.set_io_timeout_ms(2000);
    std::string ign;
    (void)impl_->link.send_frame(MsgType::PpShutdown, nullptr, 0, &ign);
  }
  impl_->link.close();
  impl_->connected = false;
  impl_->ready = false;
}

bool RemotePpClient::connect_and_probe(const std::string& host, uint16_t port,
                                       const PpCapsReqMsg& req, std::string* err) {
  shutdown();
  impl_->peer_label = host + ":" + std::to_string(port);
  if (!impl_->link.connect_to(host, port, 15000, err)) {
    return false;
  }
  std::string rdma_err;
  const bool rdma_ok = impl_->link.try_upgrade_rdma(/*is_server=*/false, &rdma_err);
  impl_->link.set_io_timeout_ms(remote_pp_io_timeout_ms());
  {
    std::lock_guard<std::mutex> lk(impl_->stats_mu);
    impl_->stats = RemotePpStats{};
    impl_->stats.transport_name = impl_->link.transport_name();
  }
  std::fprintf(stderr, "[ds41-pp] Connected to %s via %s%s\n",
               impl_->peer_label.c_str(), impl_->link.transport_detail().c_str(),
               (!rdma_ok && !rdma_err.empty()) ? (" (" + rdma_err + ")").c_str() : "");

  if (!impl_->link.send_frame(MsgType::PpCapsReq, &req, sizeof(req), err)) {
    shutdown();
    return false;
  }
  FrameHeader fh{};
  if (!impl_->link.recv_header(&fh, err)) {
    shutdown();
    return false;
  }
  if (static_cast<MsgType>(fh.type) != MsgType::PpCapsResp || fh.payload_bytes != sizeof(PpCapsRespMsg)) {
    if (err) *err = "Unexpected PpCapsResp from " + impl_->peer_label;
    shutdown();
    return false;
  }
  PpCapsRespMsg resp{};
  if (!impl_->link.recv_payload(&resp, sizeof(resp), err)) {
    shutdown();
    return false;
  }
  if (resp.status != 0 || resp.n_gpus <= 0 || resp.n_gpus > kMaxRemotePpGpus) {
    if (err) {
      *err = "Remote PP worker " + impl_->peer_label + " rejected PpCapsReq (status=" +
             std::to_string(resp.status) + ", n_gpus=" + std::to_string(resp.n_gpus) + ")";
    }
    shutdown();
    return false;
  }
  impl_->caps = RemotePpCaps{};
  impl_->caps.n_gpus = resp.n_gpus;
  impl_->caps.cap_flags = resp.cap_flags;
  for (int i = 0; i < resp.n_gpus; ++i) {
    impl_->caps.gpu_ids[i] = resp.gpu_ids[i];
    impl_->caps.sm_arch[i] = resp.sm_arch[i];
    impl_->caps.free_bytes[i] = resp.free_bytes[i];
    impl_->caps.total_bytes[i] = resp.total_bytes[i];
  }
  impl_->connected = true;
  return true;
}

bool RemotePpClient::load_remote_stage(const PipelineConfig& master_cfg, int l_split,
                                       const VxdsShard& core_shard,
                                       const VxdsShard* overlay_shard,
                                       const VxdsShard* dspark_shard,
                                       const std::vector<uint32_t>* pop_order,
                                       bool overlay_fit_vram,
                                       std::string* err) {
  if (!is_connected()) {
    if (err) *err = "RemotePpClient::load_remote_stage: not connected";
    return false;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const bool want_dspark = !master_cfg.dspark_path.empty();
  const bool want_overlay = (overlay_shard != nullptr && overlay_shard->is_open());

  bool force_stream = false;
  if (const char* ev = std::getenv("VXDS_PP_FORCE_STREAM"); ev && *ev) {
    force_stream = (std::atoi(ev) != 0);
  }
  const bool worker_has_local =
      !force_stream &&
      ((impl_->caps.cap_flags & kPpWorkerCapLocalModel) != 0u) &&
      (!want_dspark || ((impl_->caps.cap_flags & kPpWorkerCapLocalDspark) != 0u)) &&
      (!want_overlay || ((impl_->caps.cap_flags & kPpWorkerCapLocalOverlay) != 0u));

  struct StreamItem {
    const TensorView* tv = nullptr;
    uint32_t target_shard = 0u;
  };
  std::vector<StreamItem> items;
  uint64_t total_stream_bytes = 0ULL;
  uint32_t n_core = 0u;
  uint32_t n_ov = 0u;

  if (!worker_has_local) {
    std::unordered_set<std::string> seen_core;
    seen_core.reserve(core_shard.tensors().size());
    for (const auto& tv : core_shard.tensors()) {
      if (tv.ptr == nullptr) continue;
      if (!ds41_pp_worker_needs_tensor(tv.name, l_split, want_dspark)) continue;
      if (tv.name.size() >= sizeof(PpLoadTensorHdr::name)) {
        if (err) *err = "RemotePpClient: tensor name too long for PpLoadTensorHdr: " + tv.name;
        return false;
      }
      if (seen_core.insert(tv.name).second) {
        items.push_back(StreamItem{&tv, 0u});
        total_stream_bytes += tv.nbytes;
        ++n_core;
      }
    }
    if (want_dspark && dspark_shard != nullptr && dspark_shard != &core_shard && dspark_shard->is_open()) {
      for (const auto& tv : dspark_shard->tensors()) {
        if (tv.ptr == nullptr) continue;
        if (!ds41_pp_worker_needs_tensor(tv.name, l_split, true)) continue;
        if (tv.name.size() >= sizeof(PpLoadTensorHdr::name)) {
          if (err) *err = "RemotePpClient: DSpark tensor name too long: " + tv.name;
          return false;
        }
        if (seen_core.insert(tv.name).second) {
          items.push_back(StreamItem{&tv, 0u});
          total_stream_bytes += tv.nbytes;
          ++n_core;
        }
      }
    }
    if (want_overlay) {
      std::unordered_set<std::string> seen_ov;
      for (const auto& tv : overlay_shard->tensors()) {
        if (tv.ptr == nullptr) continue;
        if (!ds41_pp_worker_needs_tensor(tv.name, l_split, false)) continue;
        if (tv.name.size() >= sizeof(PpLoadTensorHdr::name)) {
          if (err) *err = "RemotePpClient: overlay tensor name too long: " + tv.name;
          return false;
        }
        if (seen_ov.insert(tv.name).second) {
          items.push_back(StreamItem{&tv, 1u});
          total_stream_bytes += tv.nbytes;
          ++n_ov;
        }
      }
    }
    // PERF #4: Sort streamed tensors strictly by (target_shard, fd, file_offset) so cold disk reads hit
    // 100% monotonic sequential OS readahead (500 MB/s..3+ GB/s instead of random seeks!).
    std::sort(items.begin(), items.end(), [](const StreamItem& a, const StreamItem& b) {
      return ds41_pp_stream_order_less(
          Ds41PpStreamOrderKey{a.target_shard, a.tv->fd, a.tv->file_offset},
          Ds41PpStreamOrderKey{b.target_shard, b.tv->fd, b.tv->file_offset});
    });
  }

  DType primary_dt = DType::VTQ_T2;
  for (const auto& it : items) {
    if (it.target_shard == 0u && it.tv->name.find(".ffn.experts.") != std::string::npos) {
      primary_dt = (it.tv->dtype == DType::FP4_E2M1_X2) ? DType::MXFP4_BLK32 : it.tv->dtype;
      break;
    }
  }

  PpLoadBeginMsg begin{};
  begin.l_begin = l_split;
  begin.l_end = Config::kNumLayers;
  begin.max_ctx = master_cfg.max_ctx;
  begin.max_chunk = master_cfg.max_chunk;
  begin.flags = (want_dspark ? kPpLoadFlagHasDspark : 0u) |
                (worker_has_local ? kPpLoadFlagUseLocalModel : 0u) |
                (master_cfg.strict_lossless ? kPpLoadFlagStrictLossless : 0u) |
                (master_cfg.exact_head ? kPpLoadFlagExactHead : 0u) |
                (master_cfg.ced_min ? kPpLoadFlagCedMin : 0u) |
                (master_cfg.w2_q8 ? kPpLoadFlagW2Q8 : 0u) |
                (overlay_fit_vram ? kPpLoadFlagOverlayFitVram : 0u) |
                (master_cfg.tail_skip_renorm ? kPpLoadFlagTailSkipRenorm : 0u) |
                (vxds_profile_enabled() ? kPpLoadFlagEnableProfile : 0u);
  begin.source_format = static_cast<uint32_t>(core_shard.source_format());
  begin.expert_dtype = static_cast<uint32_t>(primary_dt);
  begin.pf_far_topk = master_cfg.pf_far_topk;
  begin.pf_far_near = master_cfg.pf_far_near;
  begin.tail_skip = master_cfg.tail_skip;
  begin.route_tau = master_cfg.route_tau;
  begin.n_core_tensors = n_core;
  begin.n_overlay_tensors = n_ov;
  begin.pop_entries = (pop_order != nullptr) ? static_cast<uint32_t>(pop_order->size()) : 0u;

  impl_->link.set_io_timeout_ms(remote_pp_load_timeout_ms());
  auto restore_timeout = [&]() { impl_->link.set_io_timeout_ms(remote_pp_io_timeout_ms()); };

  bool sent_begin = false;
  if (begin.pop_entries > 0u) {
    const void* ptrs[2] = {&begin, pop_order->data()};
    const uint64_t lens[2] = {sizeof(begin), static_cast<uint64_t>(begin.pop_entries) * sizeof(uint32_t)};
    sent_begin = impl_->link.send_frame_iov(MsgType::PpLoadBegin, ptrs, lens, 2, err);
  } else {
    sent_begin = impl_->link.send_frame(MsgType::PpLoadBegin, &begin, sizeof(begin), err);
  }
  if (!sent_begin) {
    restore_timeout();
    return false;
  }

  PpLoadAckMsg begin_ack{};
  std::string begin_det;
  if (!recv_load_ack(impl_->link, &begin_ack, &begin_det, err)) {
    restore_timeout();
    return false;
  }
  if (begin_ack.status != 0) {
    restore_timeout();
    if (err) {
      *err = "Remote PP worker rejected PpLoadBegin: " +
             (begin_det.empty() ? ("status=" + std::to_string(begin_ack.status)) : begin_det);
    }
    return false;
  }

  const bool need_stream = ((begin_ack.flags & kPpAckFlagNeedStream) != 0u);
  const auto t_stream0 = std::chrono::steady_clock::now();
  uint64_t streamed_b = 0ULL;
  uint32_t streamed_cnt = 0u;
  if (need_stream) {
    if (items.empty()) {
      restore_timeout();
      if (err) *err = "RemotePpClient: worker requested tensor stream but 0 tensors matched L" + std::to_string(l_split) + "..L39";
      return false;
    }
    std::fprintf(stderr, "[ds41-pp] Streaming L%d..L%d (%u core%s, %.2f GiB) to %s over %s...\n",
                 l_split, Config::kNumLayers - 1, n_core,
                 (n_ov > 0u ? (" + " + std::to_string(n_ov) + " overlay").c_str() : ""),
                 static_cast<double>(total_stream_bytes) / (1024.0 * 1024.0 * 1024.0),
                 impl_->peer_label.c_str(), impl_->link.transport_name());
    for (const auto& it : items) {
      PpLoadTensorHdr th{};
      std::memcpy(th.name, it.tv->name.data(), it.tv->name.size());
      th.name[it.tv->name.size()] = '\0';
      th.dtype = static_cast<uint32_t>(it.tv->dtype);
      th.ndim = it.tv->ndim;
      for (int d = 0; d < 4; ++d) th.shape[d] = it.tv->shape[d];
      th.nbytes = it.tv->nbytes;
      th.target_shard = it.target_shard;
      th.flags = 0u;
      const void* ptrs[2] = {&th, it.tv->ptr};
      const uint64_t lens[2] = {sizeof(th), it.tv->nbytes};
      const int nseg = (it.tv->nbytes > 0ULL) ? 2 : 1;
      if (!impl_->link.send_frame_iov(MsgType::PpLoadTensor, ptrs, lens, nseg, err)) {
        restore_timeout();
        return false;
      }
      streamed_b += it.tv->nbytes;
      ++streamed_cnt;
    }
  }
  const double stream_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_stream0).count();
  if (need_stream && stream_sec > 0.0) {
    const double gbs = (static_cast<double>(streamed_b) / 1e9) / stream_sec;
    std::fprintf(stderr, "[ds41-pp] Streamed %.2f GiB (%u tensors) in %.2fs (%.2f GB/s); waiting for worker GPU init...\n",
                 static_cast<double>(streamed_b) / (1024.0 * 1024.0 * 1024.0), streamed_cnt, stream_sec, gbs);
  }

  if (!impl_->link.send_frame(MsgType::PpLoadEnd, nullptr, 0, err)) {
    restore_timeout();
    return false;
  }

  PpLoadAckMsg end_ack{};
  std::string end_det;
  if (!recv_load_ack(impl_->link, &end_ack, &end_det, err)) {
    restore_timeout();
    return false;
  }
  restore_timeout();

  if (end_ack.status != 0) {
    if (err) {
      *err = "Remote PP worker init failed: " +
             (end_det.empty() ? ("status=" + std::to_string(end_ack.status)) : end_det);
    }
    return false;
  }

  impl_->load_info = RemotePpLoadInfo{};
  impl_->load_info.l_begin = end_ack.l_begin;
  impl_->load_info.l_end = end_ack.l_end;
  impl_->load_info.vram_slots = end_ack.vram_slots;
  impl_->load_info.total_experts = end_ack.total_experts;
  impl_->load_info.n_stages = end_ack.n_stages;
  impl_->load_info.has_dspark = ((end_ack.flags & kPpAckFlagHasDspark) != 0u);
  impl_->load_info.actual_exact_head = ((end_ack.flags & kPpAckFlagExactHead) != 0u);
  impl_->load_info.all_vram = ((end_ack.flags & kPpAckFlagAllVram) != 0u);
  impl_->load_info.used_local_model = !need_stream;
  impl_->load_info.stream_sec = stream_sec;
  impl_->load_info.worker_init_sec = end_ack.init_sec;
  impl_->load_info.streamed_bytes = streamed_b;
  impl_->load_info.streamed_tensors = streamed_cnt;
  impl_->load_info.worker_topology = std::move(end_det);
  impl_->ready = true;

  const double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "[ds41-pp] Worker ready in %.1fs (L%d..L%d, VRAM %d/%d, dspark=%s, exact_head=%s)\n",
               tot_s, impl_->load_info.l_begin, impl_->load_info.l_end - 1,
               impl_->load_info.vram_slots, impl_->load_info.total_experts,
               impl_->load_info.has_dspark ? "ON" : "off",
               impl_->load_info.actual_exact_head ? "FP16" : "FP8");
  return true;
}

bool RemotePpClient::forward_step(const uint16_t* x_fp16, size_t x_elems,
                                  const float* pre_mix, size_t pre_elems,
                                  const int32_t* input_ids, int seqlen, int start_pos,
                                  const uint8_t* image_mask, bool is_prefill, bool run_dspark,
                                  bool return_last_logits, bool return_eval_logits,
                                  const SamplingParams& samp,
                                  const Csa2Handoff* csa2,
                                  const SpecTree* in_tree,
                                  int prompt_total_end_pos,
                                  int32_t* out_n_accepted,
                                  int32_t out_accepted[Config::kMaxSpecWindow],
                                  int8_t out_accepted_nodes[Config::kMaxSpecWindow],
                                  SpecTree* out_next_tree,
                                  float out_draft_conf[Config::kMaxSpecWindow],
                                  std::vector<float>* out_last_logits,
                                  std::vector<float>* out_eval_logits,
                                  DecoderStepProfile* out_prof,
                                  std::string* err) {
  if (!is_ready()) {
    if (err) *err = "RemotePpClient::forward_step: not ready";
    return false;
  }
  const auto t0 = std::chrono::steady_clock::now();

  const bool is_tree = (!is_prefill && in_tree != nullptr && in_tree->M > 0);
  const bool ced_skip = (is_prefill && csa2 != nullptr && csa2->ced_skipped_tail);

  PpForwardReqMsg req{};
  req.start_pos = start_pos;
  req.seqlen = seqlen;
  req.prompt_total_end_pos = prompt_total_end_pos;
  req.flags = (is_prefill ? kPpFwdFlagIsPrefill : 0u) |
              (run_dspark ? kPpFwdFlagRunDspark : 0u) |
              (return_last_logits ? kPpFwdFlagReturnLastLogits : 0u) |
              (return_eval_logits ? kPpFwdFlagReturnEvalLogits : 0u) |
              (is_tree ? kPpFwdFlagHasTree : 0u) |
              (image_mask != nullptr ? kPpFwdFlagHasImageMask : 0u) |
              ((csa2 != nullptr && csa2->cand_mask_bitpacked) ? kPpFwdFlagCandBitpacked : 0u) |
              (ced_skip ? kPpFwdFlagCedSkippedTail : 0u) |
              ((!is_prefill && !is_tree && input_ids != nullptr) ? kPpFwdFlagHasInputIds : 0u);
  req.temperature = samp.temperature;
  req.top_p = samp.top_p;
  req.relax_r = samp.relax_r;
  req.dspark_block = samp.dspark_block;
  req.rng_seed = samp.seed;
  if (csa2 != nullptr) {
    req.comp_len = csa2->comp_len;
    req.topk_k = csa2->topk_k;
    req.cand_rows = csa2->cand_rows;
    req.out_start_pos = csa2->out_start_pos;
    req.out_seqlen = csa2->out_seqlen;
  }
  if (is_tree) spec_tree_to_wire(*in_tree, &req.in_tree);

  const void* ptrs[9];
  uint64_t lens[9];
  int nseg = 0;
  ptrs[nseg] = &req;
  lens[nseg] = sizeof(req);
  ++nseg;

  auto add_seg = [&](const void* p, size_t nbytes, uint32_t* field_out) {
    if (p == nullptr || nbytes == 0) {
      *field_out = 0u;
      return;
    }
    *field_out = static_cast<uint32_t>(nbytes);
    ptrs[nseg] = p;
    lens[nseg] = static_cast<uint64_t>(nbytes);
    ++nseg;
  };

  if (!ced_skip) {
    add_seg(x_fp16, x_elems * sizeof(uint16_t), &req.x_bytes);
    add_seg(pre_mix, pre_elems * sizeof(float), &req.pre_bytes);
  }
  if (csa2 != nullptr) {
    add_seg(csa2->comp_kv.data(), csa2->comp_kv.size() * sizeof(uint16_t), &req.comp_kv_bytes);
    add_seg(csa2->idx_k.data(), csa2->idx_k.size() * sizeof(uint16_t), &req.idx_k_bytes);
    if (!ced_skip) {
      add_seg(csa2->cand_mask.data(), csa2->cand_mask.size(), &req.cand_mask_bytes);
      add_seg(csa2->topk_idxs.data(), csa2->topk_idxs.size() * sizeof(int32_t), &req.topk_idxs_bytes);
    }
  }
  if (!is_prefill && !is_tree && input_ids != nullptr && seqlen > 0) {
    add_seg(input_ids, static_cast<size_t>(seqlen) * sizeof(int32_t), &req.input_ids_bytes);
  }
  if (!ced_skip && image_mask != nullptr && seqlen > 0) {
    add_seg(image_mask, static_cast<size_t>(seqlen), &req.image_mask_bytes);
  }

  uint64_t tx_b = 0ULL;
  for (int i = 0; i < nseg; ++i) tx_b += lens[i];

  const MsgType send_mt = is_prefill ? MsgType::PpPrefillMbReq : MsgType::PpForwardReq;
  const MsgType expect_mt = is_prefill ? MsgType::PpPrefillMbResp : MsgType::PpForwardResp;
  if (!impl_->link.send_frame_iov(send_mt, ptrs, lens, nseg, err)) {
    return false;
  }

  FrameHeader fh{};
  if (!impl_->link.recv_header(&fh, err)) return false;
  if (static_cast<MsgType>(fh.type) != expect_mt) {
    if (err) *err = "RemotePpClient::forward_step: unexpected MsgType " + std::to_string(fh.type);
    return false;
  }
  if (fh.payload_bytes < sizeof(PpForwardRespMsg)) {
    if (err) *err = "RemotePpClient::forward_step: truncated PpForwardRespMsg";
    return false;
  }
  PpForwardRespMsg resp{};
  if (!impl_->link.recv_payload(&resp, sizeof(resp), err)) return false;
  const uint64_t rem = fh.payload_bytes - sizeof(resp);

  if (resp.status != 0) {
    std::string werr;
    if (rem > 0 && rem <= (1ULL << 20)) {
      werr.resize(static_cast<size_t>(rem));
      (void)impl_->link.recv_payload(werr.data(), rem, nullptr);
    }
    if (err) {
      *err = "Remote PP worker forward failed: " +
             (werr.empty() ? ("status=" + std::to_string(resp.status)) : werr);
    }
    return false;
  }

  const uint64_t expected_logits_bytes =
      (resp.n_eval_logits_rows > 0)
          ? static_cast<uint64_t>(resp.n_eval_logits_rows) * static_cast<uint64_t>(Config::kVocabSize) * sizeof(float)
          : 0ULL;
  if (rem != expected_logits_bytes) {
    if (err) *err = "RemotePpClient::forward_step: logits payload size mismatch";
    return false;
  }
  if (expected_logits_bytes > 0ULL) {
    std::vector<float>* dst = return_eval_logits ? out_eval_logits : out_last_logits;
    std::vector<float> discard;
    if (!dst) dst = &discard;
    dst->resize(static_cast<size_t>(resp.n_eval_logits_rows) * static_cast<size_t>(Config::kVocabSize));
    if (!impl_->link.recv_payload(dst->data(), expected_logits_bytes, err)) return false;
  }

  if (out_n_accepted) *out_n_accepted = std::clamp(resp.n_accepted, 0, Config::kMaxSpecWindow);
  if (out_accepted) {
    for (int i = 0; i < Config::kMaxSpecWindow; ++i) out_accepted[i] = resp.accepted_ids[i];
  }
  if (out_accepted_nodes) {
    for (int i = 0; i < Config::kMaxSpecWindow; ++i) out_accepted_nodes[i] = resp.accepted_nodes[i];
  }
  if (out_draft_conf) {
    for (int i = 0; i < Config::kMaxSpecWindow; ++i) out_draft_conf[i] = resp.draft_conf[i];
  }
  if (out_next_tree) {
    if ((resp.flags & kPpRespFlagHasNextTree) != 0u) {
      spec_tree_from_wire(resp.next_tree, out_next_tree);
    } else if (resp.n_accepted > 0) {
      out_next_tree->init_linear(&resp.accepted_ids[resp.n_accepted - 1], 1);
    } else {
      out_next_tree->M = 0;
    }
  }
  if (out_prof) {
    out_prof->layers_ms = resp.layers_ms;
    out_prof->head_ms = resp.head_ms;
    out_prof->dspark_ms = resp.dspark_ms;
    out_prof->worker_graph_hits = resp.worker_graph_hits;
    out_prof->worker_graph_misses = resp.worker_graph_misses;
  }

  const double rtt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  {
    std::lock_guard<std::mutex> lk(impl_->stats_mu);
    impl_->stats.lookups += resp.worker_lookups;
    impl_->stats.vram_hits += resp.worker_vram_hits;
    impl_->stats.ram_h2d_misses += resp.worker_ram_h2d_misses;
    impl_->stats.ram_cpu_misses += resp.worker_ram_cpu_misses;
    ++impl_->stats.forward_calls;
    impl_->stats.tx_bytes += tx_b + sizeof(FrameHeader);
    impl_->stats.rx_bytes += fh.payload_bytes + sizeof(FrameHeader);
    impl_->stats.total_rtt_ms += rtt_ms;
  }
  return true;
}

bool RemotePpClient::commit_and_draft(int start_pos, int seqlen, bool is_prefill, bool run_dspark,
                                      const SpecTree* in_tree,
                                      int n_accepted,
                                      const int32_t accepted_ids[Config::kMaxSpecWindow],
                                      const int8_t accepted_nodes[Config::kMaxSpecWindow],
                                      const SamplingParams& samp,
                                      SpecTree* out_next_tree,
                                      float out_draft_conf[Config::kMaxSpecWindow],
                                      float* out_dspark_ms,
                                      std::string* err) {
  if (!is_ready()) {
    if (err) *err = "RemotePpClient::commit_and_draft: not ready";
    return false;
  }
  PpCommitReqMsg req{};
  req.start_pos = start_pos;
  req.seqlen = seqlen;
  req.n_accepted = std::clamp(n_accepted, 1, Config::kMaxSpecWindow);
  req.dspark_block = samp.dspark_block;
  req.flags = ((in_tree != nullptr && in_tree->is_tree) ? kPpCommitFlagIsTree : 0u) |
              (run_dspark ? kPpCommitFlagRunDspark : 0u) |
              (is_prefill ? kPpCommitFlagIsPrefill : 0u);
  req.temperature = samp.temperature;
  req.top_p = samp.top_p;
  req.relax_r = samp.relax_r;
  req.rng_seed = samp.seed;
  for (int i = 0; i < req.n_accepted; ++i) {
    req.accepted_ids[i] = accepted_ids[i];
    req.accepted_nodes[i] = accepted_nodes[i];
  }
  if (in_tree != nullptr) spec_tree_to_wire(*in_tree, &req.in_tree);

  if (!impl_->link.send_frame(MsgType::PpCommitReq, &req, sizeof(req), err)) return false;

  FrameHeader fh{};
  if (!impl_->link.recv_header(&fh, err)) return false;
  if (static_cast<MsgType>(fh.type) != MsgType::PpCommitResp || fh.payload_bytes < sizeof(PpCommitRespMsg)) {
    if (err) *err = "RemotePpClient::commit_and_draft: invalid PpCommitResp";
    return false;
  }
  PpCommitRespMsg resp{};
  if (!impl_->link.recv_payload(&resp, sizeof(resp), err)) return false;
  const uint64_t rem = fh.payload_bytes - sizeof(resp);
  if (resp.status != 0) {
    std::string werr;
    if (rem > 0 && rem <= (1ULL << 20)) {
      werr.resize(static_cast<size_t>(rem));
      (void)impl_->link.recv_payload(werr.data(), rem, nullptr);
    }
    if (err) {
      *err = "Remote PP worker commit_and_draft failed: " +
             (werr.empty() ? ("status=" + std::to_string(resp.status)) : werr);
    }
    return false;
  }
  if (out_draft_conf) {
    for (int i = 0; i < Config::kMaxSpecWindow; ++i) out_draft_conf[i] = resp.draft_conf[i];
  }
  if (out_next_tree) {
    if ((resp.flags & kPpDraftFlagHasNextTree) != 0u) {
      spec_tree_from_wire(resp.next_tree, out_next_tree);
    } else {
      out_next_tree->init_linear(&accepted_ids[req.n_accepted - 1], 1);
    }
  }
  if (out_dspark_ms) *out_dspark_ms = resp.dspark_ms;
  return true;
}

bool RemotePpClient::draft_initial_tree(int32_t first_token_id, int last_prompt_pos,
                                        const SamplingParams& samp,
                                        SpecTree* out_tree,
                                        float out_draft_conf[Config::kMaxSpecWindow],
                                        bool* out_kv_mutated,
                                        std::string* err) {
  if (out_kv_mutated) *out_kv_mutated = false;
  if (!is_ready()) {
    if (err) *err = "RemotePpClient::draft_initial_tree: not ready";
    return false;
  }
  PpDraftInitReqMsg req{};
  req.first_token_id = first_token_id;
  req.last_prompt_pos = last_prompt_pos;
  req.dspark_block = samp.dspark_block;
  req.temperature = samp.temperature;
  req.top_p = samp.top_p;
  req.relax_r = samp.relax_r;
  req.rng_seed = samp.seed;
  if (!impl_->link.send_frame(MsgType::PpDraftInitReq, &req, sizeof(req), err)) {
    if (out_kv_mutated) *out_kv_mutated = true;
    return false;
  }

  FrameHeader fh{};
  if (!impl_->link.recv_header(&fh, err)) {
    if (out_kv_mutated) *out_kv_mutated = true;
    return false;
  }
  if (static_cast<MsgType>(fh.type) != MsgType::PpDraftInitResp || fh.payload_bytes < sizeof(PpDraftInitRespMsg)) {
    if (err) *err = "RemotePpClient::draft_initial_tree: invalid PpDraftInitResp";
    if (out_kv_mutated) *out_kv_mutated = true;
    return false;
  }
  PpDraftInitRespMsg resp{};
  if (!impl_->link.recv_payload(&resp, sizeof(resp), err)) {
    if (out_kv_mutated) *out_kv_mutated = true;
    return false;
  }
  const uint64_t rem = fh.payload_bytes - sizeof(resp);
  if (out_kv_mutated) *out_kv_mutated = ((resp.flags & kPpDraftFlagKvMutated) != 0u);
  if (resp.status != 0) {
    std::string werr;
    if (rem > 0 && rem <= (1ULL << 20)) {
      werr.resize(static_cast<size_t>(rem));
      (void)impl_->link.recv_payload(werr.data(), rem, nullptr);
    }
    if (err && !werr.empty()) *err = werr;
    if (out_tree) out_tree->init_linear(&first_token_id, 1);
    return false;
  }
  if (out_draft_conf) {
    for (int i = 0; i < Config::kMaxSpecWindow; ++i) out_draft_conf[i] = resp.draft_conf[i];
  }
  if (out_tree) {
    if ((resp.flags & kPpDraftFlagHasNextTree) != 0u) {
      spec_tree_from_wire(resp.next_tree, out_tree);
    } else {
      out_tree->init_linear(&first_token_id, 1);
    }
  }
  return true;
}

bool RemotePpClient::reset_kv(std::string* err) {
  if (!is_ready()) return true;
  if (!impl_->link.send_frame(MsgType::PpResetKv, nullptr, 0, err)) return false;
  FrameHeader fh{};
  if (!impl_->link.recv_header(&fh, err)) return false;
  if (static_cast<MsgType>(fh.type) != MsgType::PpResetKvAck || fh.payload_bytes != sizeof(PpResetKvAckMsg)) {
    if (err) *err = "RemotePpClient::reset_kv: invalid PpResetKvAck";
    return false;
  }
  PpResetKvAckMsg ack{};
  if (!impl_->link.recv_payload(&ack, sizeof(ack), err)) return false;
  if (ack.status != 0) {
    if (err) *err = "RemotePpClient::reset_kv: worker returned error status " + std::to_string(ack.status);
    return false;
  }
  return true;
}

bool RemotePpClient::send_prefill_mb_pipelined(const uint16_t* x_fp16, size_t x_elems,
                                               const float* pre_mix, size_t pre_elems,
                                               int seqlen, int start_pos,
                                               bool run_dspark, bool return_last_logits,
                                               bool expect_reply,
                                               const SamplingParams& samp,
                                               const Csa2Handoff* csa2,
                                               int prompt_total_end_pos,
                                               std::string* err) {
  if (!is_ready()) {
    if (err) *err = "RemotePpClient::send_prefill_mb_pipelined: not ready";
    return false;
  }
  const bool ced_skip = (csa2 != nullptr && csa2->ced_skipped_tail);
  PpForwardReqMsg req{};
  req.start_pos = start_pos;
  req.seqlen = seqlen;
  req.prompt_total_end_pos = prompt_total_end_pos;
  req.flags = kPpFwdFlagIsPrefill |
              (run_dspark ? kPpFwdFlagRunDspark : 0u) |
              (return_last_logits ? kPpFwdFlagReturnLastLogits : 0u) |
              ((csa2 != nullptr && csa2->cand_mask_bitpacked) ? kPpFwdFlagCandBitpacked : 0u) |
              (ced_skip ? kPpFwdFlagCedSkippedTail : 0u) |
              (!expect_reply ? kPpFwdFlagPipelinedNoReply : 0u);
  req.temperature = samp.temperature;
  req.top_p = samp.top_p;
  req.relax_r = samp.relax_r;
  req.dspark_block = samp.dspark_block;
  req.rng_seed = samp.seed;
  if (csa2 != nullptr) {
    req.comp_len = csa2->comp_len;
    req.topk_k = csa2->topk_k;
    req.cand_rows = csa2->cand_rows;
    req.out_start_pos = csa2->out_start_pos;
    req.out_seqlen = csa2->out_seqlen;
  }

  const void* ptrs[7];
  uint64_t lens[7];
  int nseg = 0;
  ptrs[nseg] = &req;
  lens[nseg] = sizeof(req);
  ++nseg;

  auto add_seg = [&](const void* p, size_t nbytes, uint32_t* field_out) {
    if (p == nullptr || nbytes == 0) {
      *field_out = 0u;
      return;
    }
    *field_out = static_cast<uint32_t>(nbytes);
    ptrs[nseg] = p;
    lens[nseg] = static_cast<uint64_t>(nbytes);
    ++nseg;
  };

  if (!ced_skip) {
    add_seg(x_fp16, x_elems * sizeof(uint16_t), &req.x_bytes);
    add_seg(pre_mix, pre_elems * sizeof(float), &req.pre_bytes);
  }
  if (csa2 != nullptr) {
    add_seg(csa2->comp_kv.data(), csa2->comp_kv.size() * sizeof(uint16_t), &req.comp_kv_bytes);
    add_seg(csa2->idx_k.data(), csa2->idx_k.size() * sizeof(uint16_t), &req.idx_k_bytes);
    if (!ced_skip) {
      add_seg(csa2->cand_mask.data(), csa2->cand_mask.size(), &req.cand_mask_bytes);
      add_seg(csa2->topk_idxs.data(), csa2->topk_idxs.size() * sizeof(int32_t), &req.topk_idxs_bytes);
    }
  }

  uint64_t tx_b = 0ULL;
  for (int i = 0; i < nseg; ++i) tx_b += lens[i];
  if (!impl_->link.send_frame_iov(MsgType::PpPrefillMbReq, ptrs, lens, nseg, err)) {
    return false;
  }
  {
    std::lock_guard<std::mutex> lk(impl_->stats_mu);
    impl_->stats.tx_bytes += tx_b + sizeof(FrameHeader);
  }
  return true;
}

bool RemotePpClient::recv_prefill_mb_final(int32_t* out_n_accepted,
                                           int32_t out_accepted[Config::kMaxSpecWindow],
                                           int8_t out_accepted_nodes[Config::kMaxSpecWindow],
                                           SpecTree* out_next_tree,
                                           float out_draft_conf[Config::kMaxSpecWindow],
                                           std::vector<float>* out_last_logits,
                                           DecoderStepProfile* out_prof,
                                           std::string* err) {
  if (!is_ready()) {
    if (err) *err = "RemotePpClient::recv_prefill_mb_final: not ready";
    return false;
  }
  FrameHeader fh{};
  if (!impl_->link.recv_header(&fh, err)) return false;
  if (static_cast<MsgType>(fh.type) != MsgType::PpPrefillMbResp || fh.payload_bytes < sizeof(PpForwardRespMsg)) {
    if (err) *err = "RemotePpClient::recv_prefill_mb_final: invalid PpPrefillMbResp";
    return false;
  }
  PpForwardRespMsg resp{};
  if (!impl_->link.recv_payload(&resp, sizeof(resp), err)) return false;
  const uint64_t rem = fh.payload_bytes - sizeof(resp);
  if (resp.status != 0) {
    std::string werr;
    if (rem > 0 && rem <= (1ULL << 20)) {
      werr.resize(static_cast<size_t>(rem));
      (void)impl_->link.recv_payload(werr.data(), rem, nullptr);
    }
    if (err) {
      *err = "Remote PP worker pipelined prefill failed: " +
             (werr.empty() ? ("status=" + std::to_string(resp.status)) : werr);
    }
    return false;
  }
  const uint64_t expected_logits_bytes =
      (resp.n_eval_logits_rows > 0)
          ? static_cast<uint64_t>(resp.n_eval_logits_rows) * static_cast<uint64_t>(Config::kVocabSize) * sizeof(float)
          : 0ULL;
  if (rem != expected_logits_bytes) {
    if (err) *err = "RemotePpClient::recv_prefill_mb_final: logits payload size mismatch";
    return false;
  }
  if (expected_logits_bytes > 0ULL) {
    std::vector<float> discard;
    std::vector<float>* dst = out_last_logits ? out_last_logits : &discard;
    dst->resize(static_cast<size_t>(resp.n_eval_logits_rows) * static_cast<size_t>(Config::kVocabSize));
    if (!impl_->link.recv_payload(dst->data(), expected_logits_bytes, err)) return false;
  }
  if (out_n_accepted) *out_n_accepted = std::clamp(resp.n_accepted, 0, Config::kMaxSpecWindow);
  if (out_accepted) {
    for (int i = 0; i < Config::kMaxSpecWindow; ++i) out_accepted[i] = resp.accepted_ids[i];
  }
  if (out_accepted_nodes) {
    for (int i = 0; i < Config::kMaxSpecWindow; ++i) out_accepted_nodes[i] = resp.accepted_nodes[i];
  }
  if (out_draft_conf) {
    for (int i = 0; i < Config::kMaxSpecWindow; ++i) out_draft_conf[i] = resp.draft_conf[i];
  }
  if (out_next_tree) {
    if ((resp.flags & kPpRespFlagHasNextTree) != 0u) {
      spec_tree_from_wire(resp.next_tree, out_next_tree);
    } else if (resp.n_accepted > 0) {
      out_next_tree->init_linear(&resp.accepted_ids[resp.n_accepted - 1], 1);
    } else {
      out_next_tree->M = 0;
    }
  }
  if (out_prof) {
    out_prof->layers_ms = resp.layers_ms;
    out_prof->head_ms = resp.head_ms;
    out_prof->dspark_ms = resp.dspark_ms;
    out_prof->worker_graph_hits = resp.worker_graph_hits;
    out_prof->worker_graph_misses = resp.worker_graph_misses;
  }
  {
    std::lock_guard<std::mutex> lk(impl_->stats_mu);
    impl_->stats.lookups += resp.worker_lookups;
    impl_->stats.vram_hits += resp.worker_vram_hits;
    impl_->stats.ram_h2d_misses += resp.worker_ram_h2d_misses;
    impl_->stats.ram_cpu_misses += resp.worker_ram_cpu_misses;
    ++impl_->stats.forward_calls;
    impl_->stats.rx_bytes += fh.payload_bytes + sizeof(FrameHeader);
  }
  return true;
}

bool run_remote_pp_worker(const RemotePpWorkerConfig& cfg, std::string* err) {
  std::vector<int> gpus = cfg.gpu_ids;
  if (gpus.empty()) {
    int cnt = 0;
    const cudaError_t ce = cudaGetDeviceCount(&cnt);
    if (ce != cudaSuccess || cnt <= 0) {
      if (err) *err = "ds41-pp-worker: no CUDA GPUs available";
      return false;
    }
    for (int i = 0; i < cnt; ++i) gpus.push_back(i);
  }
  if (static_cast<int>(gpus.size()) > kMaxRemotePpGpus) {
    gpus.resize(static_cast<size_t>(kMaxRemotePpGpus));
  }

  ResolvedDs41Paths local_rp{};
  bool has_local_model = false;
  if (!cfg.model_path.empty()) {
    std::string rerr;
    ResolveDs41Options ropts{};
    ropts.discover_dspark = true;
    ropts.discover_engram = false;
    ropts.discover_vision = false;
    if (resolve_deepseek_v41_paths(cfg.model_path, &local_rp, &rerr, ropts)) {
      has_local_model = !local_rp.core_paths.empty();
      std::fprintf(stderr, "[ds41-pp-worker] Local model ready: %s (dspark=%s)\n",
                   cfg.model_path.string().c_str(), local_rp.dspark_path.empty() ? "none" : "yes");
    } else {
      std::fprintf(stderr, "[ds41-pp-worker] WARNING: --model '%s' could not be resolved (%s); falling back to RDMA streaming\n",
                   cfg.model_path.string().c_str(), rerr.c_str());
    }
  }
  const bool has_local_overlay = (std::getenv("VXDS_OVERLAY") != nullptr && *std::getenv("VXDS_OVERLAY") != '\0');

  QsfpLink link;
  if (!link.bind_and_listen(cfg.bind_ip, cfg.port, err)) {
    return false;
  }
  {
    std::string gstr;
    for (size_t i = 0; i < gpus.size(); ++i) {
      if (i) gstr += ",";
      gstr += std::to_string(gpus[i]);
    }
    std::fprintf(stderr, "[ds41-pp-worker] Listening on %s:%u | GPUs={%s} | local_model=%s | once=%s\n",
                 cfg.bind_ip.c_str(), static_cast<unsigned>(link.local_listen_port()),
                 gstr.c_str(), has_local_model ? "yes" : "no(1-hop RDMA stream)",
                 cfg.once ? "yes" : "no");
    std::fflush(stderr);
  }

  do {
    std::string peer_ip;
    std::string aerr;
    if (!link.accept_next(&aerr, &peer_ip)) {
      if (err) *err = "ds41-pp-worker accept failed: " + aerr;
      return false;
    }
    std::string rdma_err;
    const bool rdma_ok = link.try_upgrade_rdma(/*is_server=*/true, &rdma_err);
    link.set_io_timeout_ms(remote_pp_io_timeout_ms());
    std::fprintf(stderr, "[ds41-pp-worker] Session from %s via %s%s\n",
                 peer_ip.c_str(), link.transport_detail().c_str(),
                 (!rdma_ok && !rdma_err.empty()) ? (" (" + rdma_err + ")").c_str() : "");
    std::fflush(stderr);

    Ds41StagePipeline pipe;
    bool pipe_ready = false;
    bool pp_wave_failed = false;
    bool worker_prof_enabled = vxds_profile_enabled();
    std::string pp_wave_err;
    ExpertCacheStats prev_cache{};
    uint64_t prev_graph_hits = 0ULL;
    uint64_t prev_graph_misses = 0ULL;
    auto flush_worker_profile = [&](bool reset_after) {
      if (!pipe_ready || !worker_prof_enabled) return;
      const std::string rep = pipe.micro_prof().format_report();
      if (!rep.empty()) {
        std::fprintf(stderr, "[ds41-pp-worker]%s", rep.c_str());
        std::fflush(stderr);
      }
      if (reset_after) {
        pipe.set_micro_prof_enabled(true);
      }
    };
    std::vector<uint16_t> rx_x;
    std::vector<float> rx_pre;
    std::vector<int32_t> rx_ids;
    std::vector<uint8_t> rx_img;
    Csa2Handoff rx_csa2;
    std::vector<float> rx_last_logits;
    std::vector<float> rx_eval_logits;

    bool session_open = true;
    while (session_open) {
      FrameHeader fh{};
      std::string io_err;
      // Wait indefinitely between client requests (`timeout_ms = -1`, matching ds41_remote_aux)
      // while QsfpLink still polls peer socket liveness (TCP POLLHUP / RDMA tcp_peer_closed), so
      // idle `vx serve` sessions survive indefinitely while peer crashes/disconnects fail promptly.
      // Keep bounded IO timeout while an active pipelined prefill wave is in flight.
      link.set_io_timeout_ms(pipe.decoder_pp_wave_active() ? remote_pp_io_timeout_ms() : -1);
      if (!link.recv_header(&fh, &io_err)) {
        std::fprintf(stderr, "[ds41-pp-worker] Session %s closed (%s)\n", peer_ip.c_str(), io_err.c_str());
        break;
      }
      link.set_io_timeout_ms(remote_pp_io_timeout_ms());
      const MsgType mt = static_cast<MsgType>(fh.type);

      if (mt == MsgType::PpShutdown || mt == MsgType::Shutdown) {
        if (fh.payload_bytes > 0) {
          std::vector<uint8_t> tmp(static_cast<size_t>(std::min<uint64_t>(fh.payload_bytes, 4096)));
          (void)link.recv_payload(tmp.data(), tmp.size(), nullptr);
        }
        std::fprintf(stderr, "[ds41-pp-worker] Received PpShutdown from %s\n", peer_ip.c_str());
        break;
      }

      if (mt == MsgType::Ping) {
        std::vector<uint8_t> buf(static_cast<size_t>(fh.payload_bytes));
        if (fh.payload_bytes > 0 && !link.recv_payload(buf.data(), fh.payload_bytes, &io_err)) break;
        if (!link.send_frame(MsgType::Pong, buf.data(), buf.size(), &io_err)) break;
        continue;
      }

      if (mt == MsgType::PpCapsReq) {
        if (fh.payload_bytes != sizeof(PpCapsReqMsg)) break;
        PpCapsReqMsg creq{};
        if (!link.recv_payload(&creq, sizeof(creq), &io_err)) break;

        PpCapsRespMsg resp{};
        if (creq.protocol_ver != kPpProtocolVer) {
          resp.status = -1;
        } else {
          resp.status = 0;
          resp.n_gpus = static_cast<int32_t>(gpus.size());
          resp.cap_flags = kPpWorkerCapBitpackedCand | kPpWorkerCapCedSkip |
                           kPpWorkerCapStreamTensors | kPpWorkerCapMicrobatch |
                           (has_local_model ? kPpWorkerCapLocalModel : 0u) |
                           ((has_local_model && !local_rp.dspark_path.empty()) ? kPpWorkerCapLocalDspark : 0u) |
                           (has_local_overlay ? kPpWorkerCapLocalOverlay : 0u);
          for (size_t i = 0; i < gpus.size(); ++i) {
            const int d = gpus[i];
            resp.gpu_ids[i] = d;
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, d) == cudaSuccess) {
              resp.sm_arch[i] = prop.major * 10 + prop.minor;
            }
            size_t fb = 0, tb = 0;
            if (cudaSetDevice(d) == cudaSuccess && cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
              resp.free_bytes[i] = static_cast<uint64_t>(fb);
              resp.total_bytes[i] = static_cast<uint64_t>(tb);
            } else {
              (void)cudaGetLastError();
            }
          }
        }
        if (!link.send_frame(MsgType::PpCapsResp, &resp, sizeof(resp), &io_err)) break;
        continue;
      }

      if (mt == MsgType::PpLoadBegin) {
        if (fh.payload_bytes < sizeof(PpLoadBeginMsg)) break;
        PpLoadBeginMsg lb{};
        if (!link.recv_payload(&lb, sizeof(lb), &io_err)) break;
        const uint64_t pop_bytes = static_cast<uint64_t>(lb.pop_entries) * sizeof(uint32_t);
        if (fh.payload_bytes != sizeof(lb) + pop_bytes || lb.pop_entries > (1u << 20)) {
          PpLoadAckMsg nack{};
          nack.status = -1;
          (void)send_load_ack(link, nack, "PpLoadBegin payload/pop_entries mismatch", nullptr);
          break;
        }
        std::vector<uint32_t> rx_pop(lb.pop_entries);
        if (pop_bytes > 0 && !link.recv_payload(rx_pop.data(), pop_bytes, &io_err)) break;

        pipe.abort_decoder_pp_wave();
        pp_wave_failed = false;
        pp_wave_err.clear();
        pipe.shutdown();
        pipe_ready = false;
        prev_cache = ExpertCacheStats{};

        const bool want_dspark = ((lb.flags & kPpLoadFlagHasDspark) != 0u);
        const bool use_local = ((lb.flags & kPpLoadFlagUseLocalModel) != 0u) && has_local_model &&
                               (!want_dspark || !local_rp.dspark_path.empty());
        const bool need_stream = !use_local;

        PpLoadAckMsg ack0{};
        ack0.status = 0;
        ack0.l_begin = lb.l_begin;
        ack0.l_end = lb.l_end;
        ack0.flags = need_stream ? kPpAckFlagNeedStream : 0u;
        if (!send_load_ack(link, ack0, {}, &io_err)) break;

        link.set_io_timeout_ms(remote_pp_load_timeout_ms());
        VxdsShard rx_core;
        VxdsShard rx_overlay;
        bool has_rx_overlay = false;
        if (need_stream) {
          rx_core.open_memory_begin(static_cast<SourceFormat>(lb.source_format),
                                    ShardKind::Node1Decoder, "<rdma-stream>");
        }
        bool got_end = false;
        std::string rx_err;
        while (!got_end) {
          FrameHeader th_fh{};
          if (!link.recv_header(&th_fh, &rx_err)) break;
          const MsgType tmt = static_cast<MsgType>(th_fh.type);
          if (tmt == MsgType::PpLoadEnd) {
            if (th_fh.payload_bytes > 0) {
              std::vector<uint8_t> skip(static_cast<size_t>(std::min<uint64_t>(th_fh.payload_bytes, 4096)));
              (void)link.recv_payload(skip.data(), skip.size(), nullptr);
            }
            got_end = true;
            break;
          }
          if (tmt != MsgType::PpLoadTensor || !need_stream || th_fh.payload_bytes < sizeof(PpLoadTensorHdr)) {
            rx_err = "Unexpected frame during PpLoadTensor stream (type=" + std::to_string(th_fh.type) + ")";
            break;
          }
          PpLoadTensorHdr th{};
          if (!link.recv_payload(&th, sizeof(th), &rx_err)) break;
          th.name[sizeof(th.name) - 1] = '\0';
          if (th_fh.payload_bytes != sizeof(th) + th.nbytes || th.nbytes > (8ULL << 30)) {
            rx_err = "PpLoadTensor payload_bytes mismatch or oversize for " + std::string(th.name);
            break;
          }
          std::vector<uint8_t> buf(static_cast<size_t>(th.nbytes));
          if (th.nbytes > 0 && !link.recv_payload(buf.data(), th.nbytes, &rx_err)) break;
          if (th.target_shard == 1u) {
            if (!has_rx_overlay) {
              rx_overlay.open_memory_begin(static_cast<SourceFormat>(lb.source_format),
                                           ShardKind::Node1Decoder, "<rdma-overlay>");
              has_rx_overlay = true;
            }
            if (!rx_overlay.add_memory_tensor(th.name, static_cast<DType>(th.dtype),
                                              th.ndim, th.shape, std::move(buf), /*allow_override=*/true)) {
              rx_err = "Failed adding overlay tensor " + std::string(th.name);
              break;
            }
          } else {
            if (!rx_core.add_memory_tensor(th.name, static_cast<DType>(th.dtype),
                                           th.ndim, th.shape, std::move(buf), /*allow_override=*/true)) {
              rx_err = "Failed adding core tensor " + std::string(th.name);
              break;
            }
          }
        }
        if (!got_end) {
          PpLoadAckMsg nack{};
          nack.status = -2;
          (void)send_load_ack(link, nack, rx_err.empty() ? "Stream aborted" : rx_err, nullptr);
          break;
        }

        const auto t_init0 = std::chrono::steady_clock::now();
        PipelineConfig wcfg{};
        wcfg.l_begin = lb.l_begin;
        wcfg.l_end = lb.l_end;
        wcfg.max_ctx = lb.max_ctx;
        wcfg.max_chunk = lb.max_chunk;
        wcfg.gpu_ids = gpus;
        wcfg.pin_host_ram = true;
        wcfg.strict_lossless = ((lb.flags & kPpLoadFlagStrictLossless) != 0u);
        wcfg.exact_head = ((lb.flags & kPpLoadFlagExactHead) != 0u);
        wcfg.ced_min = ((lb.flags & kPpLoadFlagCedMin) != 0u);
        wcfg.w2_q8 = ((lb.flags & kPpLoadFlagW2Q8) != 0u);
        wcfg.pf_far_topk = lb.pf_far_topk;
        wcfg.pf_far_near = lb.pf_far_near;
        wcfg.tail_skip = lb.tail_skip;
        wcfg.tail_skip_renorm = ((lb.flags & kPpLoadFlagTailSkipRenorm) != 0u);
        wcfg.route_tau = lb.route_tau;

        std::string ierr;
        bool init_ok = false;
        if (need_stream) {
          rx_core.open_memory_finish();
          if (has_rx_overlay) rx_overlay.open_memory_finish();
          const bool ov_fit = ((lb.flags & kPpLoadFlagOverlayFitVram) != 0u);
          init_ok = pipe.init_with_shards(wcfg, std::move(rx_core), std::move(rx_overlay),
                                          std::move(rx_pop), want_dspark, ov_fit, &ierr);
          rx_core.close();
          rx_overlay.close();
          rx_pop.clear();
          rx_pop.shrink_to_fit();
#if defined(__linux__) && defined(__GLIBC__)
          (void)malloc_trim(0);
#endif
        } else {
          wcfg.vxds_path = local_rp.core_paths.front();
          if (local_rp.core_paths.size() > 1) {
            wcfg.extra_vxds_paths.assign(local_rp.core_paths.begin() + 1, local_rp.core_paths.end());
          }
          if (want_dspark) {
            wcfg.dspark_path = local_rp.dspark_path;
            wcfg.embed_for_dspark_path = local_rp.core_paths.front();
          }
          wcfg.popularity_path = local_rp.popularity_path;
          init_ok = pipe.init(wcfg, &ierr);
        }

        const double init_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_init0).count();
        link.set_io_timeout_ms(remote_pp_io_timeout_ms());

        PpLoadAckMsg ack1{};
        if (!init_ok) {
          ack1.status = -3;
          ack1.init_sec = init_sec;
          std::fprintf(stderr, "[ds41-pp-worker] Pipeline init FAILED: %s\n", ierr.c_str());
          (void)send_load_ack(link, ack1, ierr, nullptr);
          break;
        }
        pipe_ready = true;
        worker_prof_enabled = vxds_profile_enabled() || ((lb.flags & kPpLoadFlagEnableProfile) != 0u);
        pipe.set_micro_prof_enabled(worker_prof_enabled);
        prev_cache = pipe.aggregate_cache_stats();
        prev_graph_hits = pipe.total_graph_hits();
        prev_graph_misses = pipe.total_graph_misses();
        const int tot_exp = std::max(1, (pipe.l_end() - pipe.l_begin()) * Config::kNumRoutedExperts);
        const int vram_slots = static_cast<int>(std::llround(pipe.vram_residency_ratio() * static_cast<double>(tot_exp)));
        ack1.status = 0;
        ack1.l_begin = pipe.l_begin();
        ack1.l_end = pipe.l_end();
        ack1.vram_slots = vram_slots;
        ack1.total_experts = tot_exp;
        ack1.n_stages = static_cast<int32_t>(gpus.size());
        ack1.flags = (pipe.has_dspark() ? kPpAckFlagHasDspark : 0u) |
                     (pipe.actual_exact_head() ? kPpAckFlagExactHead : 0u) |
                     ((vram_slots >= tot_exp) ? kPpAckFlagAllVram : 0u);
        ack1.init_sec = init_sec;
        const std::string topo = pipe.topology_summary();
        std::fprintf(stderr, "[ds41-pp-worker] Ready in %.1fs:\n%s", init_sec, topo.c_str());
        std::fflush(stderr);
        if (!send_load_ack(link, ack1, topo, &io_err)) break;
        continue;
      }

      if (mt == MsgType::PpResetKv) {
        if (fh.payload_bytes > 0) {
          std::vector<uint8_t> tmp(static_cast<size_t>(std::min<uint64_t>(fh.payload_bytes, 4096)));
          (void)link.recv_payload(tmp.data(), tmp.size(), nullptr);
        }
        PpResetKvAckMsg ack{};
        pipe.abort_decoder_pp_wave();
        pp_wave_failed = false;
        pp_wave_err.clear();
        if (pipe_ready) {
          flush_worker_profile(/*reset_after=*/true);
          pipe.reset_kv();
        }
        ack.status = 0;
        if (!link.send_frame(MsgType::PpResetKvAck, &ack, sizeof(ack), &io_err)) break;
        continue;
      }

      if (mt == MsgType::PpDraftInitReq) {
        if (fh.payload_bytes != sizeof(PpDraftInitReqMsg)) break;
        PpDraftInitReqMsg dreq{};
        if (!link.recv_payload(&dreq, sizeof(dreq), &io_err)) break;
        PpDraftInitRespMsg resp{};
        std::string derr;
        if (!pipe_ready) {
          resp.status = -1;
          derr = "Worker pipeline not initialized";
        } else {
          SamplingParams samp{};
          samp.temperature = dreq.temperature;
          samp.top_p = dreq.top_p;
          samp.relax_r = dreq.relax_r;
          samp.dspark_block = dreq.dspark_block;
          samp.seed = dreq.rng_seed;
          SpecTree tr{};
          bool kv_mut = false;
          const auto t_d0 = std::chrono::steady_clock::now();
          const bool ok = pipe.draft_initial_tree(dreq.first_token_id, dreq.last_prompt_pos,
                                                  samp, &tr, resp.draft_conf, &kv_mut, &derr);
          resp.dspark_ms = static_cast<float>(
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count());
          if (kv_mut) resp.flags |= kPpDraftFlagKvMutated;
          if (ok) {
            resp.status = 0;
            resp.flags |= kPpDraftFlagHasNextTree;
            spec_tree_to_wire(tr, &resp.next_tree);
          } else {
            resp.status = -2;
            if (!derr.empty()) resp.flags |= kPpDraftFlagHasErrorMsg;
          }
        }
        resp.err_bytes = static_cast<uint32_t>(derr.size());
        if (derr.empty()) {
          if (!link.send_frame(MsgType::PpDraftInitResp, &resp, sizeof(resp), &io_err)) break;
        } else {
          const void* ptrs[2] = {&resp, derr.data()};
          const uint64_t lens[2] = {sizeof(resp), static_cast<uint64_t>(derr.size())};
          if (!link.send_frame_iov(MsgType::PpDraftInitResp, ptrs, lens, 2, &io_err)) break;
        }
        continue;
      }

      if (mt == MsgType::PpCommitReq) {
        if (fh.payload_bytes != sizeof(PpCommitReqMsg)) break;
        PpCommitReqMsg creq{};
        if (!link.recv_payload(&creq, sizeof(creq), &io_err)) break;
        PpCommitRespMsg resp{};
        std::string cerr;
        if (!pipe_ready) {
          resp.status = -1;
          cerr = "Worker pipeline not initialized";
        } else {
          SpecTree tr{};
          const bool has_tr = ((creq.flags & kPpCommitFlagIsTree) != 0u);
          if (has_tr) spec_tree_from_wire(creq.in_tree, &tr);
          SamplingParams samp{};
          samp.temperature = creq.temperature;
          samp.top_p = creq.top_p;
          samp.relax_r = creq.relax_r;
          samp.dspark_block = creq.dspark_block;
          samp.seed = creq.rng_seed;
          SpecTree next_tr{};
          const bool ok = pipe.commit_and_draft_after_eval(
              creq.start_pos, creq.seqlen,
              ((creq.flags & kPpCommitFlagIsPrefill) != 0u),
              ((creq.flags & kPpCommitFlagRunDspark) != 0u),
              has_tr ? &tr : nullptr,
              creq.n_accepted, creq.accepted_ids, creq.accepted_nodes,
              samp, &next_tr, resp.draft_conf, &resp.dspark_ms, &cerr);
          if (ok) {
            resp.status = 0;
            if (next_tr.M > 0) {
              resp.flags |= kPpDraftFlagHasNextTree;
              spec_tree_to_wire(next_tr, &resp.next_tree);
            }
          } else {
            resp.status = -2;
            if (!cerr.empty()) resp.flags |= kPpDraftFlagHasErrorMsg;
          }
        }
        resp.err_bytes = static_cast<uint32_t>(cerr.size());
        if (cerr.empty()) {
          if (!link.send_frame(MsgType::PpCommitResp, &resp, sizeof(resp), &io_err)) break;
        } else {
          const void* ptrs[2] = {&resp, cerr.data()};
          const uint64_t lens[2] = {sizeof(resp), static_cast<uint64_t>(cerr.size())};
          if (!link.send_frame_iov(MsgType::PpCommitResp, ptrs, lens, 2, &io_err)) break;
        }
        continue;
      }

      if (mt == MsgType::PpForwardReq || mt == MsgType::PpPrefillMbReq) {
        const MsgType resp_mt = (mt == MsgType::PpPrefillMbReq) ? MsgType::PpPrefillMbResp : MsgType::PpForwardResp;
        if (fh.payload_bytes < sizeof(PpForwardReqMsg)) break;
        PpForwardReqMsg req{};
        if (!link.recv_payload(&req, sizeof(req), &io_err)) break;
        const uint64_t expected_body =
            static_cast<uint64_t>(req.x_bytes) + static_cast<uint64_t>(req.pre_bytes) +
            static_cast<uint64_t>(req.comp_kv_bytes) + static_cast<uint64_t>(req.idx_k_bytes) +
            static_cast<uint64_t>(req.cand_mask_bytes) + static_cast<uint64_t>(req.topk_idxs_bytes) +
            static_cast<uint64_t>(req.input_ids_bytes) + static_cast<uint64_t>(req.image_mask_bytes);
        if (fh.payload_bytes != sizeof(req) + expected_body) {
          std::fprintf(stderr, "[ds41-pp-worker] PpForwardReq payload length mismatch\n");
          break;
        }

        auto recv_vec = [&](auto& vec, uint32_t nb) -> bool {
          using T = typename std::decay<decltype(vec)>::type::value_type;
          if (nb == 0u) {
            vec.clear();
            return true;
          }
          if ((nb % sizeof(T)) != 0u) return false;
          vec.resize(static_cast<size_t>(nb / sizeof(T)));
          return link.recv_payload(vec.data(), nb, &io_err);
        };

        rx_csa2.comp_len = req.comp_len;
        rx_csa2.topk_k = req.topk_k;
        rx_csa2.cand_rows = req.cand_rows;
        rx_csa2.out_start_pos = req.out_start_pos;
        rx_csa2.out_seqlen = req.out_seqlen;
        rx_csa2.cand_mask_bitpacked = ((req.flags & kPpFwdFlagCandBitpacked) != 0u);
        rx_csa2.ced_skipped_tail = ((req.flags & kPpFwdFlagCedSkippedTail) != 0u);

        if (!recv_vec(rx_x, req.x_bytes) ||
            !recv_vec(rx_pre, req.pre_bytes) ||
            !recv_vec(rx_csa2.comp_kv, req.comp_kv_bytes) ||
            !recv_vec(rx_csa2.idx_k, req.idx_k_bytes) ||
            !recv_vec(rx_csa2.cand_mask, req.cand_mask_bytes) ||
            !recv_vec(rx_csa2.topk_idxs, req.topk_idxs_bytes) ||
            !recv_vec(rx_ids, req.input_ids_bytes) ||
            !recv_vec(rx_img, req.image_mask_bytes)) {
          break;
        }

        PpForwardRespMsg resp{};
        std::string ferr;
        const auto t_f0 = std::chrono::steady_clock::now();
        const bool is_prefill = ((req.flags & kPpFwdFlagIsPrefill) != 0u);
        const bool run_dspark = ((req.flags & kPpFwdFlagRunDspark) != 0u);
        const bool ret_last = ((req.flags & kPpFwdFlagReturnLastLogits) != 0u);
        const bool ret_eval = ((req.flags & kPpFwdFlagReturnEvalLogits) != 0u);
        const bool has_tree = ((req.flags & kPpFwdFlagHasTree) != 0u);
        const bool no_reply = ((req.flags & kPpFwdFlagPipelinedNoReply) != 0u);

        // Phase 3: Unidirectional pipelined micro-batch prefill wave (`GPU 0 -> GPU 1 -> GPU 2` concurrent threads!).
        if (mt == MsgType::PpPrefillMbReq && (no_reply || pipe.decoder_pp_wave_active() || pp_wave_failed)) {
          if (!pipe_ready) {
            if (!pp_wave_failed) {
              pp_wave_failed = true;
              pp_wave_err = "Worker pipeline not initialized";
            }
          } else if (!pp_wave_failed) {
            if (!pipe.decoder_pp_wave_active()) {
              std::string berr;
              if (!pipe.begin_decoder_pp_wave(&berr)) {
                pp_wave_failed = true;
                pp_wave_err = berr.empty() ? "begin_decoder_pp_wave failed" : berr;
              }
            }
            if (!pp_wave_failed) {
              Ds41StagePipeline::PpWorkerMbInput mb{};
              mb.x_fp16 = std::move(rx_x);
              mb.pre_mix = std::move(rx_pre);
              mb.csa2 = std::move(rx_csa2);
              mb.start_pos = req.start_pos;
              mb.seqlen = req.seqlen;
              mb.prompt_total_end_pos = req.prompt_total_end_pos;
              mb.is_final = !no_reply;
              mb.run_dspark = run_dspark;
              mb.return_last_logits = ret_last;
              mb.samp.temperature = req.temperature;
              mb.samp.top_p = req.top_p;
              mb.samp.relax_r = req.relax_r;
              mb.samp.dspark_block = req.dspark_block;
              mb.samp.seed = req.rng_seed;
              std::string serr;
              if (!pipe.submit_decoder_pp_mb(std::move(mb), &serr)) {
                pp_wave_failed = true;
                pp_wave_err = serr.empty() ? "submit_decoder_pp_mb failed" : serr;
                pipe.abort_decoder_pp_wave();
              }
            }
          }
          if (no_reply) {
            // Immediately return to recv_header() so QsfpLink stays 100% unidirectional while PP-3 GPUs run!
            continue;
          }
          // Final micro-batch of the wave: wait for GPU 2 completion and send the SINGLE PpPrefillMbResp!
          Ds41StagePipeline::PpWorkerMbOutput wout{};
          std::string werr;
          bool ok = !pp_wave_failed;
          if (ok) {
            ok = pipe.finish_decoder_pp_wave(&wout, &werr);
          } else {
            pipe.abort_decoder_pp_wave();
            werr = pp_wave_err;
          }
          pp_wave_failed = false;
          pp_wave_err.clear();

          resp.total_ms = static_cast<float>(
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_f0).count());
          resp.layers_ms = wout.prof.layers_ms;
          resp.head_ms = wout.prof.head_ms;
          resp.dspark_ms = wout.prof.dspark_ms;
          if (pipe_ready) {
            const ExpertCacheStats cur_cache = pipe.aggregate_cache_stats();
            resp.worker_lookups = cur_cache.lookups - prev_cache.lookups;
            resp.worker_vram_hits = cur_cache.vram_hits - prev_cache.vram_hits;
            resp.worker_ram_h2d_misses = cur_cache.ram_h2d_misses - prev_cache.ram_h2d_misses;
            resp.worker_ram_cpu_misses = cur_cache.ram_cpu_misses - prev_cache.ram_cpu_misses;
            prev_cache = cur_cache;
            const uint64_t cur_gh = pipe.total_graph_hits();
            const uint64_t cur_gm = pipe.total_graph_misses();
            resp.worker_graph_hits = static_cast<uint32_t>(cur_gh - prev_graph_hits);
            resp.worker_graph_misses = static_cast<uint32_t>(cur_gm - prev_graph_misses);
            prev_graph_hits = cur_gh;
            prev_graph_misses = cur_gm;
          }
          if (!ok) {
            resp.status = -2;
            if (!werr.empty()) resp.flags |= kPpRespFlagHasErrorMsg;
            resp.err_bytes = static_cast<uint64_t>(werr.size());
            if (werr.empty()) {
              if (!link.send_frame(resp_mt, &resp, sizeof(resp), &io_err)) break;
            } else {
              const void* ptrs[2] = {&resp, werr.data()};
              const uint64_t lens[2] = {sizeof(resp), static_cast<uint64_t>(werr.size())};
              if (!link.send_frame_iov(resp_mt, ptrs, lens, 2, &io_err)) break;
            }
          } else {
            resp.status = 0;
            resp.n_accepted = std::clamp(wout.n_accepted, 0, Config::kMaxSpecWindow);
            for (int i = 0; i < Config::kMaxSpecWindow; ++i) {
              resp.accepted_ids[i] = wout.accepted_ids[i];
              resp.accepted_nodes[i] = wout.accepted_nodes[i];
              resp.draft_conf[i] = wout.draft_conf[i];
            }
            if (wout.next_tree.M > 0) {
              resp.flags |= kPpRespFlagHasNextTree;
              spec_tree_to_wire(wout.next_tree, &resp.next_tree);
            }
            if (ret_last && !wout.last_logits.empty()) {
              resp.n_eval_logits_rows = 1;
              const void* ptrs[2] = {&resp, wout.last_logits.data()};
              const uint64_t lens[2] = {sizeof(resp), static_cast<uint64_t>(wout.last_logits.size()) * sizeof(float)};
              if (!link.send_frame_iov(resp_mt, ptrs, lens, 2, &io_err)) break;
            } else {
              if (!link.send_frame(resp_mt, &resp, sizeof(resp), &io_err)) break;
            }
          }
          continue;
        }

        if (!pipe_ready) {
          resp.status = -1;
          ferr = "Worker pipeline not initialized";
        } else {
          SpecTree in_tr{};
          if (has_tree) spec_tree_from_wire(req.in_tree, &in_tr);
          SpecTree next_tr{};
          SamplingParams samp{};
          samp.temperature = req.temperature;
          samp.top_p = req.top_p;
          samp.relax_r = req.relax_r;
          samp.dspark_block = req.dspark_block;
          samp.seed = req.rng_seed;
          int32_t n_acc = 0;
          int32_t n_draft = 0;
          int32_t draft_dummy[Config::kMaxSpecWindow] = {};
          DecoderStepProfile dprof{};
          rx_last_logits.clear();
          rx_eval_logits.clear();

          const bool ok = pipe.forward_decoder(
              rx_x.empty() ? nullptr : rx_x.data(),
              rx_pre.empty() ? nullptr : rx_pre.data(),
              rx_ids.empty() ? nullptr : rx_ids.data(),
              req.seqlen, req.start_pos,
              rx_img.empty() ? nullptr : rx_img.data(),
              is_prefill, run_dspark, ret_last, samp,
              &n_acc, resp.accepted_ids, &n_draft, draft_dummy, resp.draft_conf,
              ret_last ? &rx_last_logits : nullptr,
              &ferr,
              &rx_csa2,
              &dprof,
              has_tree ? &in_tr : nullptr,
              &next_tr,
              req.prompt_total_end_pos,
              /*host_verify_cb=*/nullptr,
              /*gpu_verify_cb=*/nullptr,
              resp.accepted_nodes,
              ret_eval,
              ret_eval ? &rx_eval_logits : nullptr);

          resp.total_ms = static_cast<float>(
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_f0).count());
          resp.layers_ms = dprof.layers_ms;
          resp.head_ms = dprof.head_ms;
          resp.dspark_ms = dprof.dspark_ms;

          const ExpertCacheStats cur_cache = pipe.aggregate_cache_stats();
          resp.worker_lookups = cur_cache.lookups - prev_cache.lookups;
          resp.worker_vram_hits = cur_cache.vram_hits - prev_cache.vram_hits;
          resp.worker_ram_h2d_misses = cur_cache.ram_h2d_misses - prev_cache.ram_h2d_misses;
          resp.worker_ram_cpu_misses = cur_cache.ram_cpu_misses - prev_cache.ram_cpu_misses;
          prev_cache = cur_cache;
          const uint64_t cur_gh = pipe.total_graph_hits();
          const uint64_t cur_gm = pipe.total_graph_misses();
          resp.worker_graph_hits = static_cast<uint32_t>(cur_gh - prev_graph_hits);
          resp.worker_graph_misses = static_cast<uint32_t>(cur_gm - prev_graph_misses);
          prev_graph_hits = cur_gh;
          prev_graph_misses = cur_gm;

          if (!ok) {
            resp.status = -2;
            if (!ferr.empty()) resp.flags |= kPpRespFlagHasErrorMsg;
          } else {
            resp.status = 0;
            resp.n_accepted = n_acc;
            if (next_tr.M > 0) {
              resp.flags |= kPpRespFlagHasNextTree;
              spec_tree_to_wire(next_tr, &resp.next_tree);
            }
            if (ret_eval && !rx_eval_logits.empty()) {
              resp.n_eval_logits_rows = static_cast<int32_t>(rx_eval_logits.size() / Config::kVocabSize);
            } else if (ret_last && !rx_last_logits.empty()) {
              resp.n_eval_logits_rows = 1;
            }
          }
        }

        if (resp.status != 0) {
          resp.err_bytes = static_cast<uint64_t>(ferr.size());
          if (ferr.empty()) {
            if (!link.send_frame(resp_mt, &resp, sizeof(resp), &io_err)) break;
          } else {
            const void* ptrs[2] = {&resp, ferr.data()};
            const uint64_t lens[2] = {sizeof(resp), static_cast<uint64_t>(ferr.size())};
            if (!link.send_frame_iov(resp_mt, ptrs, lens, 2, &io_err)) break;
          }
        } else if (resp.n_eval_logits_rows > 0) {
          const std::vector<float>& lvec = ret_eval ? rx_eval_logits : rx_last_logits;
          const void* ptrs[2] = {&resp, lvec.data()};
          const uint64_t lens[2] = {sizeof(resp), static_cast<uint64_t>(lvec.size()) * sizeof(float)};
          if (!link.send_frame_iov(resp_mt, ptrs, lens, 2, &io_err)) break;
        } else {
          if (!link.send_frame(resp_mt, &resp, sizeof(resp), &io_err)) break;
        }
        continue;
      }

      std::fprintf(stderr, "[ds41-pp-worker] Unknown MsgType %u from %s; closing session\n",
                   static_cast<unsigned>(fh.type), peer_ip.c_str());
      session_open = false;
    }

    flush_worker_profile(/*reset_after=*/false);
    pipe.abort_decoder_pp_wave();
    pipe.shutdown();
    link.close_client();
#if defined(__linux__) && defined(__GLIBC__)
    (void)malloc_trim(0);
#endif
    std::fprintf(stderr, "[ds41-pp-worker] Session %s cleaned up (VRAM + host heap released)\n", peer_ip.c_str());
    std::fflush(stderr);
  } while (!cfg.once);

  link.close();
  return true;
}

}  // namespace vx::ds41
