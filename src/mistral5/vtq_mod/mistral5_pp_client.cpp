// Host-side Mistral 5 2-Node 40GbE RoCEv2 Pipeline Parallel client (M5PpClient)
// and non-CUDA fallback stub for run_m5_pp_worker. Zero CUDA dependencies.
#include "mistral5/vtq_mod/mistral5_pp_remote.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <utility>

namespace vx::mistral5::vtq_mod {

namespace {

template <typename T>
void append_pod(std::vector<uint8_t>& buf, const T& v) {
  const size_t off = buf.size();
  buf.resize(off + sizeof(T));
  std::memcpy(buf.data() + off, &v, sizeof(T));
}

void append_bytes(std::vector<uint8_t>& buf, const void* p, size_t n) {
  if (n == 0) return;
  const size_t off = buf.size();
  buf.resize(off + n);
  std::memcpy(buf.data() + off, p, n);
}

template <typename T>
bool read_pod(const uint8_t* base, size_t total, size_t& off, T* out) {
  if (off + sizeof(T) > total) return false;
  std::memcpy(out, base + off, sizeof(T));
  off += sizeof(T);
  return true;
}

bool read_bytes(const uint8_t* base, size_t total, size_t& off, void* dst, size_t n) {
  if (off + n > total) return false;
  if (n > 0) std::memcpy(dst, base + off, n);
  off += n;
  return true;
}

void serialize_row_shapes(std::vector<uint8_t>& buf, const std::vector<StepRowIn>& rows,
                          const std::vector<int32_t>& pos_ids) {
  const int R = static_cast<int>(rows.size());
  for (int i = 0; i < R; ++i) {
    const auto& row = rows[static_cast<size_t>(i)];
    M5PpDecodeRowMeta m{};
    m.slot = row.slot;
    m.pos = pos_ids[static_cast<size_t>(i)];
    m.token = row.token;
    m.want_logits = row.want_logits ? 1 : 0;
    m.top_k = row.top_k;
    m.mask_words = static_cast<int32_t>(row.shape.mask_words.size());
    m.pen_n = static_cast<int32_t>(std::min(row.shape.pen_ids.size(), row.shape.pen_cnts.size()));
    m.repeat_penalty = row.shape.repeat_penalty;
    m.presence_penalty = row.shape.presence_penalty;
    m.frequency_penalty = row.shape.frequency_penalty;
    m.temperature = row.shape.temperature;
    append_pod(buf, m);
  }
  for (int i = 0; i < R; ++i) {
    const auto& sh = rows[static_cast<size_t>(i)].shape;
    if (!sh.mask_words.empty()) {
      append_bytes(buf, sh.mask_words.data(), sh.mask_words.size() * sizeof(uint32_t));
    }
    const size_t pn = std::min(sh.pen_ids.size(), sh.pen_cnts.size());
    if (pn > 0) {
      append_bytes(buf, sh.pen_ids.data(), pn * sizeof(int32_t));
      append_bytes(buf, sh.pen_cnts.data(), pn * sizeof(int32_t));
    }
  }
}

bool deserialize_step_rows(const uint8_t* base, size_t total, size_t& off, int R, int vocab_size,
                           bool want_probs, std::vector<int32_t>& argmax_out,
                           std::vector<float>* probs_out,
                           std::vector<std::vector<float>>* logits_out,
                           std::vector<TopKRow>* topk_out,
                           std::string* err, const char* tag) {
  argmax_out.assign(static_cast<size_t>(R), -1);
  if (!read_bytes(base, total, off, argmax_out.data(), static_cast<size_t>(R) * sizeof(int32_t))) {
    if (err) *err = std::string("truncated ") + tag + " argmax";
    return false;
  }
  if (want_probs) {
    std::vector<float> tmp_p(static_cast<size_t>(R), 0.0f);
    if (!read_bytes(base, total, off, tmp_p.data(), static_cast<size_t>(R) * sizeof(float))) {
      if (err) *err = std::string("truncated ") + tag + " probs";
      return false;
    }
    if (probs_out) *probs_out = std::move(tmp_p);
  }
  if (logits_out) logits_out->clear();
  if (topk_out) topk_out->clear();
  for (int i = 0; i < R; ++i) {
    uint32_t rflags = 0u;
    if (!read_pod(base, total, off, &rflags)) {
      if (err) *err = std::string("truncated ") + tag + " row flags";
      return false;
    }
    if ((rflags & 1u) != 0u) {
      if (logits_out) {
        if (logits_out->empty()) logits_out->resize(static_cast<size_t>(R));
        auto& lg = (*logits_out)[static_cast<size_t>(i)];
        lg.resize(static_cast<size_t>(vocab_size));
        if (!read_bytes(base, total, off, lg.data(), static_cast<size_t>(vocab_size) * sizeof(float))) {
          if (err) *err = std::string("truncated ") + tag + " logits";
          return false;
        }
      } else {
        const size_t skip = static_cast<size_t>(vocab_size) * sizeof(float);
        if (off + skip > total) {
          if (err) *err = std::string("truncated ") + tag + " logits";
          return false;
        }
        off += skip;
      }
    }
    if ((rflags & 2u) != 0u) {
      TopKRow tk{};
      int32_t k_cnt = 0;
      if (!read_pod(base, total, off, &k_cnt) ||
          !read_pod(base, total, off, &tk.total_valid) ||
          !read_pod(base, total, off, &tk.z_sum) ||
          !read_pod(base, total, off, &tk.max_scaled)) {
        if (err) *err = std::string("truncated ") + tag + " topk header";
        return false;
      }
      tk.has_z_sum = ((rflags & 4u) != 0u);
      if (k_cnt < 0 || k_cnt > 1024) {
        if (err) *err = std::string("invalid ") + tag + " topk count";
        return false;
      }
      tk.ids.resize(static_cast<size_t>(k_cnt));
      tk.vals.resize(static_cast<size_t>(k_cnt));
      if (!read_bytes(base, total, off, tk.ids.data(), static_cast<size_t>(k_cnt) * sizeof(int32_t)) ||
          !read_bytes(base, total, off, tk.vals.data(), static_cast<size_t>(k_cnt) * sizeof(float))) {
        if (err) *err = std::string("truncated ") + tag + " topk arrays";
        return false;
      }
      if (topk_out) {
        if (topk_out->empty()) topk_out->resize(static_cast<size_t>(R));
        (*topk_out)[static_cast<size_t>(i)] = std::move(tk);
      }
    }
  }
  return true;
}

}  // namespace

struct M5PpClient::Impl {
  M5RemoteAuxLink link;
  std::string peer_label;
  M5PpHelloAck caps{};
  bool connected = false;
  int rpc_timeout_ms = 60000;
};

M5PpClient::M5PpClient() : impl_(std::make_unique<Impl>()) {
  impl_->rpc_timeout_ms = m5_ra_timeout_ms_env();
}

M5PpClient::~M5PpClient() { shutdown(); }

bool M5PpClient::connect_and_hello(const std::string& host, uint16_t port,
                                   const M5PpHelloReq& req, M5PpHelloAck* out_ack, std::string* err) {
  impl_->peer_label = host + ":" + std::to_string(port);
  impl_->link.set_io_timeout_ms(std::max(impl_->rpc_timeout_ms, 60000));
  if (!impl_->link.connect_to(host, port, 15000, err)) return false;

  M5PpHelloReq send_req = req;
  send_req.proto_ver = kM5PpProtoVer;
  const bool rdma_want = m5_ra_rdma_enabled_env();
  if (rdma_want) send_req.reserved0 |= kM5RaCapRdma;

  if (!impl_->link.send_frame(M5RaMsgType::PpHello, &send_req, sizeof(send_req), err)) {
    impl_->link.close();
    return false;
  }
  M5RaMsgType rtype{};
  std::vector<uint8_t> payload;
  if (!impl_->link.recv_frame(&rtype, &payload, err)) {
    impl_->link.close();
    return false;
  }
  if (rtype != M5RaMsgType::PpHelloAck || payload.size() != sizeof(M5PpHelloAck)) {
    if (err) *err = "unexpected PpHelloAck response";
    impl_->link.close();
    return false;
  }
  M5PpHelloAck ack{};
  std::memcpy(&ack, payload.data(), sizeof(ack));
  if (ack.status != 0) {
    if (err) {
      if (ack.status == -2) {
        *err = "remote PP worker checkpoint fingerprint mismatch";
      } else if (ack.status == -1) {
        *err = "remote PP worker model/protocol mismatch";
      } else {
        *err = "remote PP worker rejected HELLO (status=" + std::to_string(ack.status) + ")";
      }
    }
    impl_->link.close();
    return false;
  }

  // Optional 40GbE RoCEv2 ibverbs RDMA upgrade when both peers advertise kM5RaCapRdma
  if (rdma_want && (ack.cap_flags & kM5RaCapRdma) != 0u) {
    std::string rdma_err;
    const M5RdmaUpgradeStatus st = impl_->link.try_upgrade_rdma(/*is_server=*/false, true, &rdma_err);
    if (st == M5RdmaUpgradeStatus::Fatal) {
      if (err) *err = "RoCEv2 RDMA upgrade failed: " + rdma_err;
      impl_->link.close();
      return false;
    }
  }

  impl_->caps = ack;
  impl_->connected = true;
  if (out_ack) *out_ack = ack;
  return true;
}

bool M5PpClient::assign(const M5PpAssignReq& req, M5PpAssignAck* out_ack,
                        std::string* out_report, std::string* err) {
  if (!impl_->connected) {
    if (err) *err = "M5PpClient not connected";
    return false;
  }
  // Allow up to 30 minutes for cold multi-shard weight load on worker.
  impl_->link.set_io_timeout_ms(std::max(impl_->rpc_timeout_ms, 1800000));
  if (!impl_->link.send_frame(M5RaMsgType::PpAssign, &req, sizeof(req), err)) {
    impl_->connected = false;
    return false;
  }
  M5RaMsgType rtype{};
  std::vector<uint8_t> payload;
  if (!impl_->link.recv_frame(&rtype, &payload, err)) {
    impl_->connected = false;
    return false;
  }
  impl_->link.set_io_timeout_ms(std::max(impl_->rpc_timeout_ms, 180000));
  if (rtype != M5RaMsgType::PpAssignAck || payload.size() < sizeof(M5PpAssignAck)) {
    if (err) *err = "unexpected PpAssignAck response";
    return false;
  }
  M5PpAssignAck ack{};
  std::memcpy(&ack, payload.data(), sizeof(ack));
  const size_t need = sizeof(M5PpAssignAck) + static_cast<size_t>(ack.report_bytes) + static_cast<size_t>(ack.err_bytes);
  if (payload.size() < need) {
    if (err) *err = "truncated PpAssignAck payload";
    return false;
  }
  if (out_report) {
    out_report->assign(reinterpret_cast<const char*>(payload.data() + sizeof(M5PpAssignAck)), ack.report_bytes);
  }
  if (ack.status != 0) {
    if (err) {
      if (ack.err_bytes > 0) {
        err->assign(reinterpret_cast<const char*>(payload.data() + sizeof(M5PpAssignAck) + ack.report_bytes),
                    ack.err_bytes);
      } else {
        *err = "remote PP worker ASSIGN failed (status=" + std::to_string(ack.status) + ")";
      }
    }
    return false;
  }
  if (out_ack) *out_ack = ack;
  return true;
}

bool M5PpClient::open_slot(int slot, std::string* err) {
  if (!impl_->connected) {
    if (err) *err = "M5PpClient not connected";
    return false;
  }
  M5PpSlotMsg msg{slot, 0u};
  if (!impl_->link.send_frame(M5RaMsgType::PpOpenSlot, &msg, sizeof(msg), err)) {
    impl_->connected = false;
    return false;
  }
  M5RaMsgType rtype{};
  std::vector<uint8_t> payload;
  if (!impl_->link.recv_frame(&rtype, &payload, err)) {
    impl_->connected = false;
    return false;
  }
  if (rtype != M5RaMsgType::PpOpenSlotAck || payload.size() != sizeof(M5PpSlotAck)) {
    if (err) *err = "unexpected PpOpenSlotAck";
    return false;
  }
  M5PpSlotAck ack{};
  std::memcpy(&ack, payload.data(), sizeof(ack));
  if (ack.status != 0) {
    if (err) *err = "remote PP worker failed to open slot " + std::to_string(slot);
    return false;
  }
  return true;
}

bool M5PpClient::close_slot(int slot, std::string* err) {
  if (!impl_->connected) return true;
  M5PpSlotMsg msg{slot, 0u};
  if (!impl_->link.send_frame(M5RaMsgType::PpCloseSlot, &msg, sizeof(msg), err)) {
    impl_->connected = false;
    return false;
  }
  M5RaMsgType rtype{};
  std::vector<uint8_t> payload;
  if (!impl_->link.recv_frame(&rtype, &payload, err)) {
    impl_->connected = false;
    return false;
  }
  return rtype == M5RaMsgType::PpCloseSlotAck;
}

bool M5PpClient::send_prefill_mb(const M5PpPrefillMbHdr& hdr, const void* payload,
                                 uint64_t payload_bytes, std::string* err,
                                 const int32_t* tokens, int n_tokens) {
  if (!impl_->connected) {
    if (err) *err = "M5PpClient not connected";
    return false;
  }
  M5PpPrefillMbHdr send_hdr = hdr;
  const bool has_toks = (tokens != nullptr && n_tokens > 0);
  if (has_toks) send_hdr.flags |= kM5PpFlagHasTokens;
  const void* ptrs[3] = {&send_hdr, nullptr, nullptr};
  uint64_t lens[3] = {sizeof(send_hdr), 0ULL, 0ULL};
  int n_iov = 1;
  if (payload_bytes > 0) {
    ptrs[n_iov] = payload;
    lens[n_iov] = payload_bytes;
    ++n_iov;
  }
  if (has_toks) {
    ptrs[n_iov] = tokens;
    lens[n_iov] = static_cast<uint64_t>(n_tokens) * sizeof(int32_t);
    ++n_iov;
  }
  if (!impl_->link.send_frame_iov(M5RaMsgType::PpPrefillMb, ptrs, lens, n_iov, err)) {
    impl_->connected = false;
    return false;
  }
  return true;
}

bool M5PpClient::recv_prefill_resp(int vocab_size, int32_t* argmax_out,
                                   std::vector<float>* last_logits_out,
                                   std::vector<std::vector<float>>* all_logits_out,
                                   std::vector<float>* remote_stage_ms_out,
                                   std::string* err) {
  if (!impl_->connected) {
    if (err) *err = "M5PpClient not connected";
    return false;
  }
  M5RaMsgType rtype{};
  std::vector<uint8_t> payload;
  if (!impl_->link.recv_frame(&rtype, &payload, err)) {
    impl_->connected = false;
    return false;
  }
  if (rtype != M5RaMsgType::PpPrefillResp || payload.size() < sizeof(M5PpPrefillRespHdr)) {
    if (err) *err = "unexpected PpPrefillResp frame";
    return false;
  }
  M5PpPrefillRespHdr hdr{};
  std::memcpy(&hdr, payload.data(), sizeof(hdr));
  if (hdr.status != 0) {
    if (err) {
      if (hdr.err_bytes > 0 && sizeof(hdr) + hdr.err_bytes <= payload.size()) {
        err->assign(reinterpret_cast<const char*>(payload.data() + sizeof(hdr)), hdr.err_bytes);
      } else {
        *err = "remote PP worker prefill failed (status=" + std::to_string(hdr.status) + ")";
      }
    }
    return false;
  }
  if (argmax_out) *argmax_out = hdr.argmax;
  if (remote_stage_ms_out) {
    const int ns = std::clamp(hdr.n_stages, 0, kM5PpMaxStages);
    remote_stage_ms_out->assign(hdr.stage_ms, hdr.stage_ms + ns);
  }
  if (hdr.n_logits_rows > 0) {
    const size_t row_bytes = static_cast<size_t>(vocab_size) * sizeof(float);
    const size_t expect_bytes = sizeof(hdr) + static_cast<size_t>(hdr.n_logits_rows) * row_bytes;
    if (payload.size() < expect_bytes) {
      if (err) *err = "truncated PpPrefillResp logits payload";
      return false;
    }
    const uint8_t* lp = payload.data() + sizeof(hdr);
    if (all_logits_out) {
      for (int i = 0; i < hdr.n_logits_rows; ++i) {
        std::vector<float> row(static_cast<size_t>(vocab_size));
        std::memcpy(row.data(), lp + static_cast<size_t>(i) * row_bytes, row_bytes);
        all_logits_out->push_back(std::move(row));
      }
    }
    if (last_logits_out) {
      last_logits_out->resize(static_cast<size_t>(vocab_size));
      std::memcpy(last_logits_out->data(),
                  lp + static_cast<size_t>(hdr.n_logits_rows - 1) * row_bytes,
                  row_bytes);
    }
  }
  return true;
}

bool M5PpClient::decode_batch(const std::vector<StepRowIn>& rows, const std::vector<int32_t>& pos_ids,
                              const void* streams_data, uint64_t streams_bytes, bool is_f16,
                              int vocab_size, StepOut& out, std::string* err) {
  if (!impl_->connected) {
    if (err) *err = "M5PpClient not connected";
    return false;
  }
  const int R = static_cast<int>(rows.size());
  if (R <= 0 || static_cast<int>(pos_ids.size()) != R) {
    if (err) *err = "invalid decode_batch row/pos_id count";
    return false;
  }

  std::vector<uint8_t> meta_buf;
  meta_buf.reserve(static_cast<size_t>(R) * sizeof(M5PpDecodeRowMeta) + 256u);
  serialize_row_shapes(meta_buf, rows, pos_ids);

  M5PpDecodeReqHdr hdr{};
  hdr.R = R;
  hdr.flags = is_f16 ? kM5PpFlagFp16 : 0u;
  hdr.streams_bytes = static_cast<uint32_t>(streams_bytes);
  hdr.meta_bytes = static_cast<uint32_t>(meta_buf.size());

  const void* ptrs[3] = {&hdr, streams_data, meta_buf.data()};
  const uint64_t lens[3] = {sizeof(hdr), streams_bytes, static_cast<uint64_t>(meta_buf.size())};
  if (!impl_->link.send_frame_iov(M5RaMsgType::PpDecodeReq, ptrs, lens, 3, err)) {
    impl_->connected = false;
    return false;
  }

  M5RaMsgType rtype{};
  std::vector<uint8_t> resp;
  if (!impl_->link.recv_frame(&rtype, &resp, err)) {
    impl_->connected = false;
    return false;
  }
  if (rtype != M5RaMsgType::PpDecodeResp || resp.size() < sizeof(M5PpDecodeRespHdr)) {
    if (err) *err = "unexpected PpDecodeResp";
    return false;
  }
  M5PpDecodeRespHdr rhdr{};
  std::memcpy(&rhdr, resp.data(), sizeof(rhdr));
  if (rhdr.status != 0) {
    if (err) {
      if (rhdr.err_bytes > 0 && sizeof(rhdr) + rhdr.err_bytes <= resp.size()) {
        err->assign(reinterpret_cast<const char*>(resp.data() + sizeof(rhdr)), rhdr.err_bytes);
      } else {
        *err = "remote PP decode failed (status=" + std::to_string(rhdr.status) + ")";
      }
    }
    return false;
  }
  if (rhdr.R != R) {
    if (err) *err = "remote PP decode row count mismatch";
    return false;
  }

  size_t off = sizeof(rhdr);
  return deserialize_step_rows(resp.data(), resp.size(), off, R, vocab_size, false,
                               out.argmax, nullptr, &out.logits, &out.topk, err, "PpDecodeResp");
}

bool M5PpClient::mtp_draft_chain_greedy(int slot, int32_t root_token, int depth,
                                        std::vector<int32_t>& draft_toks_out,
                                        std::vector<float>* draft_probs_out,
                                        bool* out_ok_fused, std::string* err) {
  if (out_ok_fused) *out_ok_fused = false;
  if (!impl_->connected) {
    if (err) *err = "M5PpClient not connected";
    return false;
  }
  M5PpMtpDraftChainReq req{};
  req.slot = slot;
  req.root_token = root_token;
  req.depth = depth;
  req.want_probs = (draft_probs_out != nullptr) ? 1 : 0;
  if (!impl_->link.send_frame(M5RaMsgType::PpMtpDraftChain, &req, sizeof(req), err)) {
    impl_->connected = false;
    return false;
  }
  M5RaMsgType rtype{};
  std::vector<uint8_t> resp;
  if (!impl_->link.recv_frame(&rtype, &resp, err)) {
    impl_->connected = false;
    return false;
  }
  if (rtype != M5RaMsgType::PpMtpDraftChainResp || resp.size() < sizeof(M5PpMtpDraftChainResp)) {
    if (err) *err = "unexpected PpMtpDraftChainResp";
    return false;
  }
  M5PpMtpDraftChainResp rh{};
  std::memcpy(&rh, resp.data(), sizeof(rh));
  if (rh.status != 0) {
    if (err) {
      if (rh.err_bytes > 0 && sizeof(rh) + rh.err_bytes <= resp.size()) {
        err->assign(reinterpret_cast<const char*>(resp.data() + sizeof(rh)), rh.err_bytes);
      } else {
        *err = "remote PP mtp_draft_chain_greedy failed";
      }
    }
    return false;
  }
  if (rh.ok_fused == 0) {
    if (out_ok_fused) *out_ok_fused = false;
    return true;
  }
  if (rh.depth != depth || depth < 0) {
    if (err) *err = "PpMtpDraftChainResp depth mismatch";
    return false;
  }
  size_t off = sizeof(rh);
  draft_toks_out.resize(static_cast<size_t>(depth));
  if (!read_bytes(resp.data(), resp.size(), off, draft_toks_out.data(),
                  static_cast<size_t>(depth) * sizeof(int32_t))) {
    if (err) *err = "truncated PpMtpDraftChainResp tokens";
    return false;
  }
  if (draft_probs_out) {
    draft_probs_out->resize(static_cast<size_t>(depth));
    if (!read_bytes(resp.data(), resp.size(), off, draft_probs_out->data(),
                    static_cast<size_t>(depth) * sizeof(float))) {
      if (err) *err = "truncated PpMtpDraftChainResp probs";
      return false;
    }
  }
  if (out_ok_fused) *out_ok_fused = true;
  return true;
}

bool M5PpClient::mtp_draft_chain_sampled(int slot, int32_t root_token, int depth,
                                         int32_t root_pos, uint64_t seed,
                                         float temperature, int top_k, float top_p, float min_p,
                                         std::vector<int32_t>& draft_toks_out,
                                         std::vector<std::vector<int32_t>>& dist_toks_out,
                                         std::vector<std::vector<double>>& dist_probs_out,
                                         bool* out_ok_fused, std::string* err) {
  if (out_ok_fused) *out_ok_fused = false;
  if (!impl_->connected) {
    if (err) *err = "M5PpClient not connected";
    return false;
  }
  M5PpMtpDraftSampledReq req{};
  req.slot = slot;
  req.root_token = root_token;
  req.depth = depth;
  req.root_pos = root_pos;
  req.seed = seed;
  req.temperature = temperature;
  req.top_k = top_k;
  req.top_p = top_p;
  req.min_p = min_p;
  if (!impl_->link.send_frame(M5RaMsgType::PpMtpDraftSampled, &req, sizeof(req), err)) {
    impl_->connected = false;
    return false;
  }
  M5RaMsgType rtype{};
  std::vector<uint8_t> resp;
  if (!impl_->link.recv_frame(&rtype, &resp, err)) {
    impl_->connected = false;
    return false;
  }
  if (rtype != M5RaMsgType::PpMtpDraftSampledResp || resp.size() < sizeof(M5PpMtpDraftSampledResp)) {
    if (err) *err = "unexpected PpMtpDraftSampledResp";
    return false;
  }
  M5PpMtpDraftSampledResp rh{};
  std::memcpy(&rh, resp.data(), sizeof(rh));
  if (rh.status != 0) {
    if (err) {
      if (rh.err_bytes > 0 && sizeof(rh) + rh.err_bytes <= resp.size()) {
        err->assign(reinterpret_cast<const char*>(resp.data() + sizeof(rh)), rh.err_bytes);
      } else {
        *err = "remote PP mtp_draft_chain_sampled failed";
      }
    }
    return false;
  }
  if (rh.ok_fused == 0) {
    if (out_ok_fused) *out_ok_fused = false;
    return true;
  }
  if (rh.depth != depth || depth < 0) {
    if (err) *err = "PpMtpDraftSampledResp depth mismatch";
    return false;
  }
  size_t off = sizeof(rh);
  const size_t total = resp.size();
  const uint8_t* base = resp.data();
  draft_toks_out.resize(static_cast<size_t>(depth));
  if (!read_bytes(base, total, off, draft_toks_out.data(), static_cast<size_t>(depth) * sizeof(int32_t))) {
    if (err) *err = "truncated PpMtpDraftSampledResp tokens";
    return false;
  }
  dist_toks_out.assign(static_cast<size_t>(depth), {});
  dist_probs_out.assign(static_cast<size_t>(depth), {});
  for (int k = 0; k < depth; ++k) {
    int32_t nk = 0;
    if (!read_pod(base, total, off, &nk) || nk < 0 || nk > 1024) {
      if (err) *err = "invalid PpMtpDraftSampledResp dist count";
      return false;
    }
    dist_toks_out[static_cast<size_t>(k)].resize(static_cast<size_t>(nk));
    dist_probs_out[static_cast<size_t>(k)].resize(static_cast<size_t>(nk));
    if (!read_bytes(base, total, off, dist_toks_out[static_cast<size_t>(k)].data(),
                    static_cast<size_t>(nk) * sizeof(int32_t)) ||
        !read_bytes(base, total, off, dist_probs_out[static_cast<size_t>(k)].data(),
                    static_cast<size_t>(nk) * sizeof(double))) {
      if (err) *err = "truncated PpMtpDraftSampledResp dist";
      return false;
    }
  }
  if (out_ok_fused) *out_ok_fused = true;
  return true;
}

bool M5PpClient::mtp_draft_step(const std::vector<int>& req_slots, const std::vector<int32_t>& tokens,
                                bool use_trunk_h, bool want_logits, int top_k,
                                const LogitShapeRow* shapes, int vocab_size,
                                std::vector<std::vector<float>>* logits_out,
                                std::vector<TopKRow>* topk_out,
                                std::vector<int32_t>& argmax_out,
                                std::vector<float>* argmax_prob_out,
                                std::string* err) {
  if (!impl_->connected) {
    if (err) *err = "M5PpClient not connected";
    return false;
  }
  const int B = static_cast<int>(req_slots.size());
  if (B <= 0 || static_cast<int>(tokens.size()) != B) {
    if (err) *err = "invalid mtp_draft_step batch size";
    return false;
  }
  std::vector<uint8_t> meta_buf;
  meta_buf.reserve(static_cast<size_t>(B) * 64u + 64u);
  for (int i = 0; i < B; ++i) {
    const int32_t sl = static_cast<int32_t>(req_slots[static_cast<size_t>(i)]);
    append_pod(meta_buf, sl);
  }
  append_bytes(meta_buf, tokens.data(), static_cast<size_t>(B) * sizeof(int32_t));
  const uint32_t has_shapes = (shapes != nullptr) ? 1u : 0u;
  append_pod(meta_buf, has_shapes);
  if (shapes != nullptr) {
    std::vector<StepRowIn> tmp_rows(static_cast<size_t>(B));
    std::vector<int32_t> tmp_pos(static_cast<size_t>(B), 0);
    for (int i = 0; i < B; ++i) {
      tmp_rows[static_cast<size_t>(i)].slot = req_slots[static_cast<size_t>(i)];
      tmp_rows[static_cast<size_t>(i)].want_logits = want_logits;
      tmp_rows[static_cast<size_t>(i)].top_k = top_k;
      tmp_rows[static_cast<size_t>(i)].shape = shapes[i];
    }
    serialize_row_shapes(meta_buf, tmp_rows, tmp_pos);
  }

  M5PpMtpDraftStepReq req{};
  req.B = B;
  req.use_trunk_h = use_trunk_h ? 1 : 0;
  req.want_logits = want_logits ? 1 : 0;
  req.top_k = top_k;
  req.want_probs = (argmax_prob_out != nullptr) ? 1 : 0;
  req.meta_bytes = static_cast<uint32_t>(meta_buf.size());

  const void* ptrs[2] = {&req, meta_buf.data()};
  const uint64_t lens[2] = {sizeof(req), meta_buf.size()};
  if (!impl_->link.send_frame_iov(M5RaMsgType::PpMtpDraftStep, ptrs, lens, 2, err)) {
    impl_->connected = false;
    return false;
  }
  M5RaMsgType rtype{};
  std::vector<uint8_t> resp;
  if (!impl_->link.recv_frame(&rtype, &resp, err)) {
    impl_->connected = false;
    return false;
  }
  if (rtype != M5RaMsgType::PpMtpDraftStepResp || resp.size() < sizeof(M5PpMtpDraftStepResp)) {
    if (err) *err = "unexpected PpMtpDraftStepResp";
    return false;
  }
  M5PpMtpDraftStepResp rh{};
  std::memcpy(&rh, resp.data(), sizeof(rh));
  if (rh.status != 0) {
    if (err) {
      if (rh.err_bytes > 0 && sizeof(rh) + rh.err_bytes <= resp.size()) {
        err->assign(reinterpret_cast<const char*>(resp.data() + sizeof(rh)), rh.err_bytes);
      } else {
        *err = "remote PP mtp_draft_step failed";
      }
    }
    return false;
  }
  if (rh.B != B) {
    if (err) *err = "PpMtpDraftStepResp batch size mismatch";
    return false;
  }
  size_t off = sizeof(rh);
  return deserialize_step_rows(resp.data(), resp.size(), off, B, vocab_size,
                               argmax_prob_out != nullptr, argmax_out, argmax_prob_out,
                               logits_out, topk_out, err, "PpMtpDraftStepResp");
}

bool M5PpClient::verify_chains(const std::vector<ChainVerifyIn>& chains,
                               const std::vector<int32_t>& pos_ids,
                               const std::vector<int32_t>& ch_slots,
                               const std::vector<int32_t>& ch_offs,
                               const std::vector<int32_t>& ch_lens,
                               const void* streams_data, uint64_t streams_bytes, bool is_f16,
                               int vocab_size, std::vector<ChainVerifyOut>& out, std::string* err) {
  if (!impl_->connected) {
    if (err) *err = "M5PpClient not connected";
    return false;
  }
  const int n_chains = static_cast<int>(chains.size());
  const int R = static_cast<int>(pos_ids.size());
  if (n_chains <= 0 || R <= 0 ||
      static_cast<int>(ch_slots.size()) != n_chains ||
      static_cast<int>(ch_offs.size()) != n_chains ||
      static_cast<int>(ch_lens.size()) != n_chains) {
    if (err) *err = "invalid verify_chains metadata";
    return false;
  }

  std::vector<StepRowIn> flat_rows;
  flat_rows.reserve(static_cast<size_t>(R));
  std::vector<int32_t> flat_tokens;
  flat_tokens.reserve(static_cast<size_t>(R));
  for (int ci = 0; ci < n_chains; ++ci) {
    const auto& ch = chains[static_cast<size_t>(ci)];
    const int len = static_cast<int>(ch.tokens.size());
    for (int t = 0; t < len; ++t) {
      StepRowIn sr{};
      sr.slot = ch.slot;
      sr.token = ch.tokens[static_cast<size_t>(t)];
      sr.want_logits = ch.want_logits;
      sr.top_k = ch.top_k;
      if (static_cast<size_t>(t) < ch.shapes.size()) {
        sr.shape = ch.shapes[static_cast<size_t>(t)];
      }
      flat_rows.push_back(std::move(sr));
      flat_tokens.push_back(ch.tokens[static_cast<size_t>(t)]);
    }
  }
  if (static_cast<int>(flat_rows.size()) != R) {
    if (err) *err = "verify_chains row count mismatch";
    return false;
  }

  std::vector<uint8_t> meta_buf;
  meta_buf.reserve(static_cast<size_t>(n_chains) * 12u + static_cast<size_t>(R) * (sizeof(M5PpDecodeRowMeta) + 4u) + 256u);
  append_bytes(meta_buf, ch_slots.data(), static_cast<size_t>(n_chains) * sizeof(int32_t));
  append_bytes(meta_buf, ch_offs.data(), static_cast<size_t>(n_chains) * sizeof(int32_t));
  append_bytes(meta_buf, ch_lens.data(), static_cast<size_t>(n_chains) * sizeof(int32_t));
  append_bytes(meta_buf, flat_tokens.data(), static_cast<size_t>(R) * sizeof(int32_t));
  serialize_row_shapes(meta_buf, flat_rows, pos_ids);

  M5PpVerifyReqHdr hdr{};
  hdr.R = R;
  hdr.n_chains = n_chains;
  hdr.flags = is_f16 ? kM5PpFlagFp16 : 0u;
  hdr.streams_bytes = static_cast<uint32_t>(streams_bytes);
  hdr.meta_bytes = static_cast<uint32_t>(meta_buf.size());

  const void* ptrs[3] = {&hdr, streams_data, meta_buf.data()};
  const uint64_t lens[3] = {sizeof(hdr), streams_bytes, meta_buf.size()};
  if (!impl_->link.send_frame_iov(M5RaMsgType::PpVerifyReq, ptrs, lens, 3, err)) {
    impl_->connected = false;
    return false;
  }

  M5RaMsgType rtype{};
  std::vector<uint8_t> resp;
  if (!impl_->link.recv_frame(&rtype, &resp, err)) {
    impl_->connected = false;
    return false;
  }
  if (rtype != M5RaMsgType::PpVerifyResp || resp.size() < sizeof(M5PpDecodeRespHdr)) {
    if (err) *err = "unexpected PpVerifyResp";
    return false;
  }
  M5PpDecodeRespHdr rhdr{};
  std::memcpy(&rhdr, resp.data(), sizeof(rhdr));
  if (rhdr.status != 0) {
    if (err) {
      if (rhdr.err_bytes > 0 && sizeof(rhdr) + rhdr.err_bytes <= resp.size()) {
        err->assign(reinterpret_cast<const char*>(resp.data() + sizeof(rhdr)), rhdr.err_bytes);
      } else {
        *err = "remote PP verify_chains failed (status=" + std::to_string(rhdr.status) + ")";
      }
    }
    return false;
  }
  if (rhdr.R != R) {
    if (err) *err = "remote PP verify_chains row count mismatch";
    return false;
  }

  std::vector<int32_t> flat_am;
  std::vector<std::vector<float>> flat_lg;
  std::vector<TopKRow> flat_tk;
  size_t off = sizeof(rhdr);
  if (!deserialize_step_rows(resp.data(), resp.size(), off, R, vocab_size, false,
                             flat_am, nullptr, &flat_lg, &flat_tk, err, "PpVerifyResp")) {
    return false;
  }

  out.assign(static_cast<size_t>(n_chains), {});
  for (int ci = 0; ci < n_chains; ++ci) {
    const int o0 = ch_offs[static_cast<size_t>(ci)];
    const int len = ch_lens[static_cast<size_t>(ci)];
    auto& co = out[static_cast<size_t>(ci)];
    co.argmax.resize(static_cast<size_t>(len));
    const bool want_lg = chains[static_cast<size_t>(ci)].want_logits;
    const bool want_tk = (!want_lg && chains[static_cast<size_t>(ci)].top_k > 0);
    if (want_lg) co.logits.resize(static_cast<size_t>(len));
    if (want_tk) co.topk.resize(static_cast<size_t>(len));
    for (int t = 0; t < len; ++t) {
      const size_t ri = static_cast<size_t>(o0 + t);
      co.argmax[static_cast<size_t>(t)] = flat_am[ri];
      if (want_lg && ri < flat_lg.size()) co.logits[static_cast<size_t>(t)] = std::move(flat_lg[ri]);
      if (want_tk && ri < flat_tk.size()) co.topk[static_cast<size_t>(t)] = std::move(flat_tk[ri]);
    }
  }
  return true;
}

bool M5PpClient::commit_chains(const std::vector<ChainCommitIn>& commits, std::string* err) {
  if (!impl_->connected) {
    if (err) *err = "M5PpClient not connected";
    return false;
  }
  if (commits.empty()) return true;
  std::vector<uint8_t> pay;
  pay.reserve(commits.size() * 48u);
  for (const auto& cm : commits) {
    M5PpCommitItemWire w{};
    w.slot = cm.slot;
    w.n_accept_total = cm.n_accept_total;
    w.n_tokens = static_cast<int32_t>(cm.tokens.size());
    w.bonus_token = cm.bonus_token;
    append_pod(pay, w);
    if (!cm.tokens.empty()) {
      append_bytes(pay, cm.tokens.data(), cm.tokens.size() * sizeof(int32_t));
    }
  }
  M5PpCommitReqHdr hdr{};
  hdr.n_commits = static_cast<int32_t>(commits.size());
  hdr.payload_bytes = static_cast<uint32_t>(pay.size());
  const void* ptrs[2] = {&hdr, pay.data()};
  const uint64_t lens[2] = {sizeof(hdr), pay.size()};
  if (!impl_->link.send_frame_iov(M5RaMsgType::PpCommitReq, ptrs, lens, 2, err)) {
    impl_->connected = false;
    return false;
  }
  M5RaMsgType rtype{};
  std::vector<uint8_t> resp;
  if (!impl_->link.recv_frame(&rtype, &resp, err)) {
    impl_->connected = false;
    return false;
  }
  if (rtype != M5RaMsgType::PpCommitResp || resp.size() < sizeof(M5PpCommitRespHdr)) {
    if (err) *err = "unexpected PpCommitResp";
    return false;
  }
  M5PpCommitRespHdr rh{};
  std::memcpy(&rh, resp.data(), sizeof(rh));
  if (rh.status != 0) {
    if (err) {
      if (rh.err_bytes > 0 && sizeof(rh) + rh.err_bytes <= resp.size()) {
        err->assign(reinterpret_cast<const char*>(resp.data() + sizeof(rh)), rh.err_bytes);
      } else {
        *err = "remote PP commit_chains failed (status=" + std::to_string(rh.status) + ")";
      }
    }
    return false;
  }
  return true;
}

bool M5PpClient::fetch_last_lm_logits_row(int row_idx, int vocab_size, std::vector<float>& out_logits,
                                          std::string* err) {
  if (!impl_->connected) {
    if (err) *err = "M5PpClient not connected";
    return false;
  }
  M5PpFetchLogitsReq req{};
  req.row_idx = row_idx;
  if (!impl_->link.send_frame(M5RaMsgType::PpFetchLogitsReq, &req, sizeof(req), err)) {
    impl_->connected = false;
    return false;
  }
  M5RaMsgType rtype{};
  std::vector<uint8_t> resp;
  if (!impl_->link.recv_frame(&rtype, &resp, err)) {
    impl_->connected = false;
    return false;
  }
  if (rtype != M5RaMsgType::PpFetchLogitsResp || resp.size() < sizeof(M5PpFetchLogitsResp)) {
    if (err) *err = "unexpected PpFetchLogitsResp";
    return false;
  }
  M5PpFetchLogitsResp rh{};
  std::memcpy(&rh, resp.data(), sizeof(rh));
  if (rh.status != 0) {
    if (err) {
      if (rh.err_bytes > 0 && sizeof(rh) + rh.err_bytes <= resp.size()) {
        err->assign(reinterpret_cast<const char*>(resp.data() + sizeof(rh)), rh.err_bytes);
      } else {
        *err = "remote PP fetch_last_lm_logits_row unavailable";
      }
    }
    return false;
  }
  if (rh.n_vocab != vocab_size ||
      sizeof(rh) + static_cast<size_t>(vocab_size) * sizeof(float) != resp.size()) {
    if (err) *err = "remote PP fetch_last_lm_logits_row payload size mismatch";
    return false;
  }
  out_logits.resize(static_cast<size_t>(vocab_size));
  std::memcpy(out_logits.data(), resp.data() + sizeof(rh), static_cast<size_t>(vocab_size) * sizeof(float));
  return true;
}

bool M5PpClient::send_head_prefill_wave(int slot, int pos0, const int32_t* tokens, int n_tokens, int mb_rows,
                                        std::string* err) {
  if (!impl_->connected) {
    if (err) *err = "M5PpClient not connected";
    return false;
  }
  M5PpHeadPrefillWaveHdr hdr{};
  hdr.slot = slot;
  hdr.pos0 = pos0;
  hdr.n_tokens = n_tokens;
  hdr.mb_rows = mb_rows;
  const void* ptrs[2] = {&hdr, tokens};
  const uint64_t lens[2] = {sizeof(hdr), static_cast<uint64_t>(std::max(0, n_tokens)) * sizeof(int32_t)};
  if (!impl_->link.send_frame_iov(M5RaMsgType::PpHeadPrefillWave, ptrs, lens, n_tokens > 0 ? 2 : 1, err)) {
    impl_->connected = false;
    return false;
  }
  return true;
}

bool M5PpClient::recv_head_prefill_mb(void* out_streams_buf, uint64_t buf_cap_bytes,
                                      int* out_mb_idx, int* out_cb, uint64_t* out_streams_bytes, bool* out_is_f16,
                                      std::vector<float>* out_stage_ms, std::string* err) {
  if (!impl_->connected) {
    if (err) *err = "M5PpClient not connected";
    return false;
  }
  M5RaMsgType rtype{};
  std::vector<uint8_t> resp;
  if (!impl_->link.recv_frame(&rtype, &resp, err)) {
    impl_->connected = false;
    return false;
  }
  if (rtype != M5RaMsgType::PpHeadPrefillResp || resp.size() < sizeof(M5PpHeadStreamsRespHdr)) {
    if (err) *err = "unexpected PpHeadPrefillResp";
    return false;
  }
  M5PpHeadStreamsRespHdr rh{};
  std::memcpy(&rh, resp.data(), sizeof(rh));
  if (rh.status != 0) {
    if (err) {
      if (rh.err_bytes > 0 && sizeof(rh) + rh.err_bytes <= resp.size()) {
        err->assign(reinterpret_cast<const char*>(resp.data() + sizeof(rh)), rh.err_bytes);
      } else {
        *err = "remote PP head prefill failed (status=" + std::to_string(rh.status) + ")";
      }
    }
    return false;
  }
  if (sizeof(rh) + rh.streams_bytes != resp.size() || rh.streams_bytes > buf_cap_bytes) {
    if (err) *err = "PpHeadPrefillResp streams size mismatch";
    return false;
  }
  if (rh.streams_bytes > 0u) {
    std::memcpy(out_streams_buf, resp.data() + sizeof(rh), rh.streams_bytes);
  }
  if (out_mb_idx) *out_mb_idx = rh.mb_idx;
  if (out_cb) *out_cb = rh.R;
  if (out_streams_bytes) *out_streams_bytes = rh.streams_bytes;
  if (out_is_f16) *out_is_f16 = ((rh.flags & kM5PpFlagFp16) != 0u);
  if (out_stage_ms) {
    const int nms = std::clamp(rh.n_stage_ms, 0, kM5PpMaxStages);
    out_stage_ms->assign(rh.stage_ms, rh.stage_ms + nms);
  }
  return true;
}

bool M5PpClient::head_decode_batch(const std::vector<int32_t>& slots, const std::vector<int32_t>& pos_ids,
                                   const std::vector<int32_t>& tokens,
                                   void* out_streams_buf, uint64_t buf_cap_bytes,
                                   uint64_t* out_streams_bytes, bool* out_is_f16, std::string* err) {
  if (!impl_->connected) {
    if (err) *err = "M5PpClient not connected";
    return false;
  }
  const int R = static_cast<int>(slots.size());
  if (R <= 0 || static_cast<int>(pos_ids.size()) != R || static_cast<int>(tokens.size()) != R) {
    if (err) *err = "head_decode_batch invalid array sizes";
    return false;
  }
  M5PpHeadDecodeReqHdr hdr{};
  hdr.R = R;
  const uint64_t vec_b = static_cast<uint64_t>(R) * sizeof(int32_t);
  const void* ptrs[4] = {&hdr, slots.data(), pos_ids.data(), tokens.data()};
  const uint64_t lens[4] = {sizeof(hdr), vec_b, vec_b, vec_b};
  if (!impl_->link.send_frame_iov(M5RaMsgType::PpHeadDecodeReq, ptrs, lens, 4, err)) {
    impl_->connected = false;
    return false;
  }
  M5RaMsgType rtype{};
  std::vector<uint8_t> resp;
  if (!impl_->link.recv_frame(&rtype, &resp, err)) {
    impl_->connected = false;
    return false;
  }
  if (rtype != M5RaMsgType::PpHeadDecodeResp || resp.size() < sizeof(M5PpHeadStreamsRespHdr)) {
    if (err) *err = "unexpected PpHeadDecodeResp";
    return false;
  }
  M5PpHeadStreamsRespHdr rh{};
  std::memcpy(&rh, resp.data(), sizeof(rh));
  if (rh.status != 0) {
    if (err) {
      if (rh.err_bytes > 0 && sizeof(rh) + rh.err_bytes <= resp.size()) {
        err->assign(reinterpret_cast<const char*>(resp.data() + sizeof(rh)), rh.err_bytes);
      } else {
        *err = "remote PP head decode failed (status=" + std::to_string(rh.status) + ")";
      }
    }
    return false;
  }
  if (rh.R != R || sizeof(rh) + rh.streams_bytes != resp.size() || rh.streams_bytes > buf_cap_bytes) {
    if (err) *err = "PpHeadDecodeResp streams size mismatch";
    return false;
  }
  if (rh.streams_bytes > 0u) {
    std::memcpy(out_streams_buf, resp.data() + sizeof(rh), rh.streams_bytes);
  }
  if (out_streams_bytes) *out_streams_bytes = rh.streams_bytes;
  if (out_is_f16) *out_is_f16 = ((rh.flags & kM5PpFlagFp16) != 0u);
  return true;
}

bool M5PpClient::head_verify_chains(const std::vector<ChainCommitIn>& prev_commits,
                                    const std::vector<int32_t>& tokens, const std::vector<int32_t>& pos_ids,
                                    const std::vector<int32_t>& ch_slots, const std::vector<int32_t>& ch_offs,
                                    const std::vector<int32_t>& ch_lens,
                                    void* out_streams_buf, uint64_t buf_cap_bytes,
                                    uint64_t* out_streams_bytes, bool* out_is_f16, std::string* err) {
  if (!impl_->connected) {
    if (err) *err = "M5PpClient not connected";
    return false;
  }
  const int R = static_cast<int>(tokens.size());
  const int n_ch = static_cast<int>(ch_slots.size());
  const int n_pc = static_cast<int>(prev_commits.size());
  std::vector<uint8_t> pay;
  pay.reserve(static_cast<size_t>(n_pc) * sizeof(M5PpHeadCommitPair) +
              static_cast<size_t>(n_ch) * 12u + static_cast<size_t>(R) * 8u);
  for (const auto& cm : prev_commits) {
    M5PpHeadCommitPair cp{cm.slot, cm.n_accept_total};
    append_pod(pay, cp);
  }
  append_bytes(pay, ch_slots.data(), static_cast<size_t>(n_ch) * sizeof(int32_t));
  append_bytes(pay, ch_offs.data(), static_cast<size_t>(n_ch) * sizeof(int32_t));
  append_bytes(pay, ch_lens.data(), static_cast<size_t>(n_ch) * sizeof(int32_t));
  append_bytes(pay, tokens.data(), static_cast<size_t>(R) * sizeof(int32_t));
  append_bytes(pay, pos_ids.data(), static_cast<size_t>(R) * sizeof(int32_t));

  M5PpHeadVerifyReqHdr hdr{};
  hdr.R = R;
  hdr.n_chains = n_ch;
  hdr.n_prev_commits = n_pc;
  hdr.payload_bytes = static_cast<uint32_t>(pay.size());
  const void* ptrs[2] = {&hdr, pay.data()};
  const uint64_t lens[2] = {sizeof(hdr), pay.size()};
  if (!impl_->link.send_frame_iov(M5RaMsgType::PpHeadVerifyReq, ptrs, lens, 2, err)) {
    impl_->connected = false;
    return false;
  }

  M5RaMsgType rtype{};
  std::vector<uint8_t> resp;
  if (!impl_->link.recv_frame(&rtype, &resp, err)) {
    impl_->connected = false;
    return false;
  }
  if (rtype != M5RaMsgType::PpHeadVerifyResp || resp.size() < sizeof(M5PpHeadStreamsRespHdr)) {
    if (err) *err = "unexpected PpHeadVerifyResp";
    return false;
  }
  M5PpHeadStreamsRespHdr rh{};
  std::memcpy(&rh, resp.data(), sizeof(rh));
  if (rh.status != 0) {
    if (err) {
      if (rh.err_bytes > 0 && sizeof(rh) + rh.err_bytes <= resp.size()) {
        err->assign(reinterpret_cast<const char*>(resp.data() + sizeof(rh)), rh.err_bytes);
      } else {
        *err = "remote PP head verify failed (status=" + std::to_string(rh.status) + ")";
      }
    }
    return false;
  }
  if (rh.R != R || sizeof(rh) + rh.streams_bytes != resp.size() || rh.streams_bytes > buf_cap_bytes) {
    if (err) *err = "PpHeadVerifyResp streams size mismatch";
    return false;
  }
  if (rh.streams_bytes > 0u) {
    std::memcpy(out_streams_buf, resp.data() + sizeof(rh), rh.streams_bytes);
  }
  if (out_streams_bytes) *out_streams_bytes = rh.streams_bytes;
  if (out_is_f16) *out_is_f16 = ((rh.flags & kM5PpFlagFp16) != 0u);
  return true;
}

void M5PpClient::shutdown() {
  if (!impl_) return;
  if (impl_->connected && impl_->link.is_connected()) {
    impl_->link.set_io_timeout_ms(2000);
    (void)impl_->link.send_frame(M5RaMsgType::PpShutdown, nullptr, 0, nullptr);
  }
  impl_->connected = false;
  impl_->link.close();
}

bool M5PpClient::is_connected() const { return impl_ && impl_->connected && impl_->link.is_connected(); }
bool M5PpClient::is_rdma() const { return impl_ && impl_->link.is_rdma(); }
const char* M5PpClient::transport_name() const { return impl_ ? impl_->link.transport_name() : "TCP"; }
std::string M5PpClient::transport_detail() const { return impl_ ? impl_->link.transport_detail() : std::string("TCP"); }
const std::string& M5PpClient::peer_label() const { return impl_->peer_label; }
const M5PpHelloAck& M5PpClient::caps() const { return impl_->caps; }

#if !defined(VX_M5_HAVE_CUDA_WORKER)
bool run_m5_pp_worker(const M5PpWorkerConfig& cfg, std::string* err) {
  (void)cfg;
  if (err) *err = "vx m5-pp-worker requires a CUDA build (built with VX_CUDA=OFF)";
  return false;
}
#endif

}  // namespace vx::mistral5::vtq_mod
