#pragma once
// 2-Node 40GbE RoCEv2 Pipeline Parallel client & worker for Mistral 5 (`--pp-peer` <-> `vx m5-pp-worker`).
// Host-safe header (zero CUDA includes) so vxhost, vxcuda, and vx CLI compile cleanly on Linux & Windows.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "mistral5/vtq_mod/mistral5_engine.h"
#include "mistral5/vtq_mod/mistral5_pp_plan.h"

namespace vx::mistral5::vtq_mod {

struct M5PpWorkerConfig {
  std::string model_path;
  std::string drafter_path;  // optional --drafter <mtp.gguf> override (empty = auto-discover next to model_path)
  std::string bind_ip = "0.0.0.0";
  uint16_t port = kM5PpDefaultPort;
  std::vector<int> gpu_ids;  // empty = auto-detect all sm_70+ GPUs
  int load_threads = 0;      // 0 = auto
  bool once = false;         // true = exit after first client disconnects
};

class M5PpClient {
 public:
  M5PpClient();
  ~M5PpClient();
  M5PpClient(const M5PpClient&) = delete;
  M5PpClient& operator=(const M5PpClient&) = delete;

  bool connect_and_hello(const std::string& host, uint16_t port,
                         const M5PpHelloReq& req, M5PpHelloAck* out_ack, std::string* err = nullptr);

  bool assign(const M5PpAssignReq& req, M5PpAssignAck* out_ack, std::string* out_report, std::string* err = nullptr);

  bool open_slot(int slot, std::string* err = nullptr);
  bool close_slot(int slot, std::string* err = nullptr);

  bool send_prefill_mb(const M5PpPrefillMbHdr& hdr, const void* payload, uint64_t payload_bytes,
                       std::string* err = nullptr,
                       const int32_t* tokens = nullptr, int n_tokens = 0);

  bool recv_prefill_resp(int vocab_size, int32_t* argmax_out,
                         std::vector<float>* last_logits_out,
                         std::vector<std::vector<float>>* all_logits_out,
                         std::vector<float>* remote_stage_ms_out,
                         std::string* err = nullptr);

  bool decode_batch(const std::vector<StepRowIn>& rows, const std::vector<int32_t>& pos_ids,
                    const void* streams_data, uint64_t streams_bytes, bool is_f16,
                    int vocab_size, StepOut& out, std::string* err = nullptr);

  bool mtp_draft_chain_greedy(int slot, int32_t root_token, int depth,
                              std::vector<int32_t>& draft_toks_out,
                              std::vector<float>* draft_probs_out,
                              bool* out_ok_fused, std::string* err = nullptr);

  bool mtp_draft_chain_sampled(int slot, int32_t root_token, int depth,
                               int32_t root_pos, uint64_t seed,
                               float temperature, int top_k, float top_p, float min_p,
                               std::vector<int32_t>& draft_toks_out,
                               std::vector<std::vector<int32_t>>& dist_toks_out,
                               std::vector<std::vector<double>>& dist_probs_out,
                               bool* out_ok_fused, std::string* err = nullptr);

  bool mtp_draft_step(const std::vector<int>& req_slots, const std::vector<int32_t>& tokens,
                      bool use_trunk_h, bool want_logits, int top_k,
                      const LogitShapeRow* shapes, int vocab_size,
                      std::vector<std::vector<float>>* logits_out,
                      std::vector<TopKRow>* topk_out,
                      std::vector<int32_t>& argmax_out,
                      std::vector<float>* argmax_prob_out,
                      std::string* err = nullptr);

  bool verify_chains(const std::vector<ChainVerifyIn>& chains,
                     const std::vector<int32_t>& pos_ids,
                     const std::vector<int32_t>& ch_slots,
                     const std::vector<int32_t>& ch_offs,
                     const std::vector<int32_t>& ch_lens,
                     const void* streams_data, uint64_t streams_bytes, bool is_f16,
                     int vocab_size, std::vector<ChainVerifyOut>& out, std::string* err = nullptr);

  bool commit_chains(const std::vector<ChainCommitIn>& commits, std::string* err = nullptr);

  bool fetch_last_lm_logits_row(int row_idx, int vocab_size, std::vector<float>& out_logits,
                                std::string* err = nullptr);

  // Remote-Head RPCs (when remote worker owns HEAD stages L0..L_cut-1 and primary owns TAIL + NVLink4 + lm_head + MTP).
  bool send_head_prefill_wave(int slot, int pos0, const int32_t* tokens, int n_tokens, int mb_rows,
                              std::string* err = nullptr);
  bool recv_head_prefill_mb(void* out_streams_buf, uint64_t buf_cap_bytes,
                            int* out_mb_idx, int* out_cb, uint64_t* out_streams_bytes, bool* out_is_f16,
                            std::vector<float>* out_stage_ms = nullptr, std::string* err = nullptr);
  bool head_decode_batch(const std::vector<int32_t>& slots, const std::vector<int32_t>& pos_ids,
                         const std::vector<int32_t>& tokens,
                         void* out_streams_buf, uint64_t buf_cap_bytes,
                         uint64_t* out_streams_bytes, bool* out_is_f16, std::string* err = nullptr);
  bool head_verify_chains(const std::vector<ChainCommitIn>& prev_commits,
                          const std::vector<int32_t>& tokens, const std::vector<int32_t>& pos_ids,
                          const std::vector<int32_t>& ch_slots, const std::vector<int32_t>& ch_offs,
                          const std::vector<int32_t>& ch_lens,
                          void* out_streams_buf, uint64_t buf_cap_bytes,
                          uint64_t* out_streams_bytes, bool* out_is_f16, std::string* err = nullptr);

  void shutdown();

  bool is_connected() const;
  bool is_rdma() const;
  const char* transport_name() const;
  std::string transport_detail() const;
  const std::string& peer_label() const;
  const M5PpHelloAck& caps() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Runs the persistent remote PP worker daemon (`vx m5-pp-worker`).
bool run_m5_pp_worker(const M5PpWorkerConfig& cfg, std::string* err = nullptr);

}  // namespace vx::mistral5::vtq_mod
