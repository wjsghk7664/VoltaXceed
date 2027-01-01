// Persistent 2-Node 40GbE RoCEv2 Pipeline-Parallel Tail Worker Daemon for Mistral 5 (`vx m5-pp-worker`).
//
// Runs on secondary GPU server (e.g., `epyc2`: 2x V100-16G + 1x V100-32G = 64 GiB VRAM):
// - Opens <model.gguf> once, validates Mistral 5 architecture, computes checkpoint fingerprint, and
//   probes local sm_70+ GPUs (VRAM, NVLink NativeAtomicSupported, P2P, Linux strict-IOMMU).
// - On PpHello: reports node topology + baseline free VRAM and upgrades TCP -> RoCEv2 ibverbs RDMA.
// - On PpAssign: instantiates (or reuses cached!) `Mistral5Engine` with `cfg.pp_tail.active = true`
//   covering the exact DP-assigned remote stages and layer ranges (`[layer_beg, layer_end)` + `lm_head`).
// - On PpPrefillMb: receives FP16/FP32 [cb, 3, D] activation micro-batches over RoCEv2 and streams them
//   asynchronously into the remote multi-stage pipeline while immediately returning to receive MB k+1.
// - On PpDecodeReq: runs batched decode across remote stages + `lm_head` / GPU Top-K / logit shaping.
#include "mistral5/vtq_mod/mistral5_pp_remote.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "core/error.h"
#include "core/kv_mode.h"
#include "gguf/gguf.h"
#include "mistral5/vtq_mod/mistral5_engine.h"
#include "mistral5/vtq_mod/mistral5_kernels.cuh"
#include "mistral5/mistral5_remote_aux.h"
#include "model/qwen4exp.h"
#include "platform/platform.h"

namespace vx::mistral5::vtq_mod {

namespace {

inline bool pp_worker_host_iommu_strict_pcie() {
#if defined(__linux__)
  std::error_code ec;
  bool has_groups = false;
  if (std::filesystem::exists("/sys/kernel/iommu_groups", ec)) {
    for (auto it = std::filesystem::directory_iterator("/sys/kernel/iommu_groups", ec);
         !ec && it != std::filesystem::directory_iterator(); ++it) {
      has_groups = true;
      break;
    }
  }
  if (!has_groups) return false;
  std::ifstream f("/proc/cmdline");
  std::string cmdline;
  if (f && std::getline(f, cmdline)) {
    std::istringstream iss(cmdline);
    std::string tok;
    while (iss >> tok) {
      if (tok == "iommu=pt" || tok == "iommu.passthrough=1" ||
          tok == "amd_iommu=off" || tok == "intel_iommu=off") {
        return false;
      }
    }
  }
  return true;
#else
  return false;
#endif
}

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

void deserialize_row_shapes(const uint8_t* meta_base, size_t meta_total, size_t& off, int R,
                            std::vector<StepRowIn>& rows, std::vector<int32_t>& pos_ids) {
  std::vector<M5PpDecodeRowMeta> metas(static_cast<size_t>(R));
  for (int i = 0; i < R; ++i) {
    if (!read_pod(meta_base, meta_total, off, &metas[static_cast<size_t>(i)])) {
      fail("m5-pp-worker: truncated PpDecodeRowMeta");
    }
  }
  rows.assign(static_cast<size_t>(R), {});
  pos_ids.assign(static_cast<size_t>(R), 0);
  for (int i = 0; i < R; ++i) {
    const auto& m = metas[static_cast<size_t>(i)];
    auto& row = rows[static_cast<size_t>(i)];
    row.slot = m.slot;
    row.token = m.token;
    row.want_logits = (m.want_logits != 0);
    row.top_k = m.top_k;
    row.shape.repeat_penalty = m.repeat_penalty;
    row.shape.presence_penalty = m.presence_penalty;
    row.shape.frequency_penalty = m.frequency_penalty;
    row.shape.temperature = m.temperature;
    pos_ids[static_cast<size_t>(i)] = m.pos;
    if (m.mask_words > 0) {
      row.shape.mask_words.resize(static_cast<size_t>(m.mask_words));
      if (!read_bytes(meta_base, meta_total, off, row.shape.mask_words.data(),
                      static_cast<size_t>(m.mask_words) * sizeof(uint32_t))) {
        fail("m5-pp-worker: truncated decode mask_words");
      }
    }
    if (m.pen_n > 0) {
      row.shape.pen_ids.resize(static_cast<size_t>(m.pen_n));
      row.shape.pen_cnts.resize(static_cast<size_t>(m.pen_n));
      if (!read_bytes(meta_base, meta_total, off, row.shape.pen_ids.data(),
                      static_cast<size_t>(m.pen_n) * sizeof(int32_t)) ||
          !read_bytes(meta_base, meta_total, off, row.shape.pen_cnts.data(),
                      static_cast<size_t>(m.pen_n) * sizeof(int32_t))) {
        fail("m5-pp-worker: truncated decode penalties");
      }
    }
  }
}

void serialize_step_rows(std::vector<uint8_t>& tx_buf, int R,
                         const std::vector<int32_t>& argmax,
                         const std::vector<float>* probs,
                         const std::vector<std::vector<float>>* logits,
                         const std::vector<TopKRow>* topk) {
  tx_buf.clear();
  tx_buf.reserve(static_cast<size_t>(R) * 16u + 64u);
  for (int i = 0; i < R; ++i) {
    const int32_t v = (static_cast<size_t>(i) < argmax.size()) ? argmax[static_cast<size_t>(i)] : -1;
    append_pod(tx_buf, v);
  }
  if (probs) {
    for (int i = 0; i < R; ++i) {
      const float p = (static_cast<size_t>(i) < probs->size()) ? (*probs)[static_cast<size_t>(i)] : 0.0f;
      append_pod(tx_buf, p);
    }
  }
  for (int i = 0; i < R; ++i) {
    const bool has_lg = (logits && static_cast<size_t>(i) < logits->size() && !(*logits)[static_cast<size_t>(i)].empty());
    const bool has_tk = (topk && static_cast<size_t>(i) < topk->size() && !(*topk)[static_cast<size_t>(i)].ids.empty());
    uint32_t rflags = 0u;
    if (has_lg) rflags |= 1u;
    if (has_tk) {
      rflags |= 2u;
      if ((*topk)[static_cast<size_t>(i)].has_z_sum) rflags |= 4u;
    }
    append_pod(tx_buf, rflags);
    if (has_lg) {
      const auto& lg = (*logits)[static_cast<size_t>(i)];
      append_bytes(tx_buf, lg.data(), lg.size() * sizeof(float));
    }
    if (has_tk) {
      const auto& tk = (*topk)[static_cast<size_t>(i)];
      const int32_t k_cnt = static_cast<int32_t>(std::min(tk.ids.size(), tk.vals.size()));
      append_pod(tx_buf, k_cnt);
      append_pod(tx_buf, tk.total_valid);
      append_pod(tx_buf, tk.z_sum);
      append_pod(tx_buf, tk.max_scaled);
      if (k_cnt > 0) {
        append_bytes(tx_buf, tk.ids.data(), static_cast<size_t>(k_cnt) * sizeof(int32_t));
        append_bytes(tx_buf, tk.vals.data(), static_cast<size_t>(k_cnt) * sizeof(float));
      }
    }
  }
}

}  // namespace

bool run_m5_pp_worker(const M5PpWorkerConfig& cfg, std::string* err) {
  if (cfg.model_path.empty()) {
    if (err) *err = "m5-pp-worker: missing <model.gguf> path";
    return false;
  }
  int n_dev = 0;
  if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
    if (err) *err = "m5-pp-worker: no CUDA GPUs available";
    return false;
  }

  std::vector<int> devs = cfg.gpu_ids;
  if (devs.empty()) {
    for (int d = 0; d < n_dev; ++d) {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, d) == cudaSuccess && prop.major >= 7) {
        devs.push_back(d);
      }
    }
  } else {
    for (int d : devs) {
      if (d < 0 || d >= n_dev) {
        if (err) *err = "m5-pp-worker: invalid GPU id " + std::to_string(d);
        return false;
      }
    }
  }
  if (devs.empty()) {
    if (err) *err = "m5-pp-worker: no sm_70+ CUDA GPUs found";
    return false;
  }
  if (static_cast<int>(devs.size()) > kM5PpMaxNodeGpus) {
    devs.resize(static_cast<size_t>(kM5PpMaxNodeGpus));
  }

  gguf::ModelFiles mf;
  model::ModelBinding mb;
  M5CheckpointFingerprint ck_fp{};
  try {
    mf = gguf::ModelFiles::open(platform::utf8_path(cfg.model_path));
    mb = model::bind_model(mf);
    if (!mb.hp.is_mistral5()) {
      if (err) *err = "m5-pp-worker: model architecture '" + mb.hp.arch + "' is not mistral5";
      return false;
    }
    ck_fp = compute_m5_checkpoint_fingerprint(mf, mb.hp);
  } catch (const std::exception& e) {
    if (err) *err = std::string("m5-pp-worker: failed to open model: ") + e.what();
    return false;
  }

  // Optional auto-discovery (or explicit --drafter) of native mistral5_mtp sidecar on worker node
  std::string mtp_path;
  uint64_t mtp_total_bytes = 0ULL;
  if (cfg.drafter_path != "none" && cfg.drafter_path != "off") {
    std::string cand_path = cfg.drafter_path;
    if (cand_path.empty() && !mb.hp.mtp_file.empty() && !mf.shards().empty()) {
      const auto dir = mf.shards()[0].path.parent_path();
      const auto cand = dir / platform::utf8_path(mb.hp.mtp_file);
      if (std::filesystem::exists(cand)) cand_path = platform::path_to_utf8(cand);
    }
    if (!cand_path.empty()) {
      try {
        gguf::ModelFiles mtp_probe = gguf::ModelFiles::open(platform::utf8_path(cand_path));
        const auto* ma = mtp_probe.kv("general.architecture");
        if (ma && ma->as_string() == "mistral5_mtp") {
          uint64_t tb = 0ULL;
          for (const auto* t : mtp_probe.tensors()) tb += t->nbytes;
          mtp_path = cand_path;
          mtp_total_bytes = tb;
        } else {
          std::fprintf(stderr, "[m5-pp-worker] Note: ignoring drafter '%s' (arch is not mistral5_mtp)\n",
                       cand_path.c_str());
        }
      } catch (const std::exception& e) {
        std::fprintf(stderr, "[m5-pp-worker] Note: could not open MTP sidecar '%s': %s\n",
                     cand_path.c_str(), e.what());
      }
    }
  }
  const bool has_mtp_sidecar = !mtp_path.empty();

  const bool strict_iommu = pp_worker_host_iommu_strict_pcie();
  const int ng = static_cast<int>(devs.size());
  std::vector<int> sm_arches(static_cast<size_t>(ng), 70);
  std::vector<uint64_t> startup_total(static_cast<size_t>(ng), 0ULL);
  std::vector<uint64_t> startup_free(static_cast<size_t>(ng), 0ULL);
  std::vector<uint32_t> nvlink_masks(static_cast<size_t>(ng), 0u);
  std::vector<uint32_t> p2p_masks(static_cast<size_t>(ng), 0u);

  const std::string fp_hex = format_m5_checkpoint_fingerprint(ck_fp);
  std::fprintf(stderr,
               "[m5-pp-worker] Model: %s (%d layers, D=%d, V=%d, fp=%s, strict_iommu=%d, mtp=%s)\n",
               cfg.model_path.c_str(), mb.hp.n_layer, mb.hp.n_embd, mb.hp.effective_vocab(),
               fp_hex.c_str(), strict_iommu ? 1 : 0,
               has_mtp_sidecar ? std::format("{:.2f} GB", static_cast<double>(mtp_total_bytes) / 1e9).c_str() : "none");

  for (int i = 0; i < ng; ++i) {
    const int d = devs[static_cast<size_t>(i)];
    cudaSetDevice(d);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, d);
    size_t fb = 0, tb = 0;
    cudaMemGetInfo(&fb, &tb);
    sm_arches[static_cast<size_t>(i)] = prop.major * 10 + prop.minor;
    startup_total[static_cast<size_t>(i)] = static_cast<uint64_t>(tb);
    startup_free[static_cast<size_t>(i)] = static_cast<uint64_t>(fb);
    std::fprintf(stderr, "  GPU %d (%s, sm_%d%d): %.2f / %.2f GiB free\n",
                 d, prop.name, prop.major, prop.minor,
                 static_cast<double>(fb) / static_cast<double>(1ULL << 30),
                 static_cast<double>(tb) / static_cast<double>(1ULL << 30));
  }
  for (int i = 0; i < ng; ++i) {
    for (int j = 0; j < ng; ++j) {
      if (i == j) continue;
      int can_ij = 0, can_ji = 0;
      (void)cudaDeviceCanAccessPeer(&can_ij, devs[static_cast<size_t>(i)], devs[static_cast<size_t>(j)]);
      (void)cudaDeviceCanAccessPeer(&can_ji, devs[static_cast<size_t>(j)], devs[static_cast<size_t>(i)]);
      if (can_ij && can_ji) p2p_masks[static_cast<size_t>(i)] |= (1u << j);
      int nvl_ij = 0, nvl_ji = 0;
      if (cudaDeviceGetP2PAttribute(&nvl_ij, cudaDevP2PAttrNativeAtomicSupported,
                                    devs[static_cast<size_t>(i)], devs[static_cast<size_t>(j)]) == cudaSuccess &&
          cudaDeviceGetP2PAttribute(&nvl_ji, cudaDevP2PAttrNativeAtomicSupported,
                                    devs[static_cast<size_t>(j)], devs[static_cast<size_t>(i)]) == cudaSuccess &&
          nvl_ij != 0 && nvl_ji != 0) {
        nvlink_masks[static_cast<size_t>(i)] |= (1u << j);
      }
    }
  }
  // Probe cuBLAS availability upfront so missing libcublas.so.12 on a remote GPU server is caught immediately!
  bool cublas_probe_ok = false;
  {
    kern::CublasCtx probe_cb{};
    cudaSetDevice(devs[0]);
    kern::cublas_init(probe_cb, devs[0], nullptr);
    cublas_probe_ok = probe_cb.usable;
    kern::cublas_destroy(probe_cb);
  }
  if (!cublas_probe_ok) {
    std::fprintf(stderr,
                 "[m5-pp-worker] WARNING: libcublas.so.12 unavailable (prefill will run ~10x slower without Volta "
                 "Tensor Core cuBLAS)! Set LD_LIBRARY_PATH or VX_CUBLAS_LIB=/path/to/libcublas.so.12\n");
  }
  std::fprintf(stderr, "[m5-pp-worker] Listening on %s:%u (%d GPU(s), cuBLAS=%s, persistent engine cache enabled) ...\n",
               cfg.bind_ip.c_str(), static_cast<unsigned>(cfg.port), ng, cublas_probe_ok ? "on" : "OFF");
  std::fflush(stderr);

  M5RemoteAuxLink link;
  if (!link.bind_and_listen(cfg.bind_ip, cfg.port, err)) {
    return false;
  }

  const int rpc_tmo_ms = std::max(m5_ra_timeout_ms_env(), 180000);

  // Persistent cached tail engine across client reconnects (0.0 s reload across repeated runs!)
  std::unique_ptr<Mistral5Engine> cached_engine;
  M5PpAssignReq cached_assign{};
  bool has_cached_assign = false;
  bool cached_is_head = false;
  std::string cached_report;

  // Persistent reusable I/O staging buffers (avoid per-MB allocations!)
  std::vector<uint8_t> rx_buf;
  std::vector<uint8_t> tx_buf;
  std::vector<float> tx_logits_flat;

  bool exit_worker = false;
  while (!exit_worker) {
    std::string peer_ip;
    std::string aerr;
    if (!link.accept_next(&aerr, &peer_ip)) {
      if (err) *err = aerr;
      return false;
    }
    std::fprintf(stderr, "[m5-pp-worker] Primary connected from %s\n", peer_ip.empty() ? "peer" : peer_ip.c_str());
    std::fflush(stderr);

    std::set<int> sess_open_slots;
    uint64_t sess_mbs = 0;
    uint64_t sess_decodes = 0;

    while (true) {
      M5RaFrameHdr hdr{};
      std::string rerr;
      link.set_io_timeout_ms(-1);
      if (!link.recv_header(&hdr, &rerr)) {
        std::fprintf(stderr,
                     "[m5-pp-worker] Primary disconnected (%s) after %llu prefill MBs, %llu decode steps\n",
                     rerr.c_str(),
                     static_cast<unsigned long long>(sess_mbs),
                     static_cast<unsigned long long>(sess_decodes));
        std::fflush(stderr);
        break;
      }
      link.set_io_timeout_ms(rpc_tmo_ms);
      const auto mt = static_cast<M5RaMsgType>(hdr.type);

      if (mt == M5RaMsgType::Ping) {
        rx_buf.resize(static_cast<size_t>(hdr.payload_bytes));
        if (hdr.payload_bytes > 0 && !link.recv_payload(rx_buf.data(), hdr.payload_bytes, &rerr)) break;
        if (!link.send_frame(M5RaMsgType::Pong, rx_buf.data(), hdr.payload_bytes, &rerr)) break;
        continue;
      }

      if (mt == M5RaMsgType::PpShutdown || mt == M5RaMsgType::Shutdown) {
        if (hdr.payload_bytes > 0) {
          rx_buf.resize(static_cast<size_t>(hdr.payload_bytes));
          (void)link.recv_payload(rx_buf.data(), hdr.payload_bytes, &rerr);
        }
        std::fprintf(stderr, "[m5-pp-worker] Clean client shutdown (%llu MBs, %llu decodes; cached engine=%s)\n",
                     static_cast<unsigned long long>(sess_mbs),
                     static_cast<unsigned long long>(sess_decodes),
                     cached_engine ? "retained" : "none");
        std::fflush(stderr);
        if (mt == M5RaMsgType::Shutdown) exit_worker = true;
        break;
      }

      if (mt == M5RaMsgType::PpHello) {
        if (hdr.payload_bytes != sizeof(M5PpHelloReq)) break;
        M5PpHelloReq hreq{};
        if (!link.recv_payload(&hreq, sizeof(hreq), &rerr)) break;

        M5PpHelloAck ack{};
        const bool arch_match = (hreq.proto_ver == kM5PpProtoVer) &&
                                (hreq.n_layer == mb.hp.n_layer) &&
                                (hreq.n_embd == mb.hp.n_embd) &&
                                (hreq.n_vocab == mb.hp.effective_vocab());
        const M5CheckpointFingerprint req_fp{hreq.checkpoint_fp_lo, hreq.checkpoint_fp_hi};
        const bool fp_match = req_fp.valid() && (req_fp == ck_fp);
        if (!arch_match) ack.status = -1;
        else if (!fp_match) ack.status = -2;
        else if (ng <= 0) ack.status = -3;
        else ack.status = 0;

        const bool match = (ack.status == 0);
        const bool rdma_want = match && ((hreq.reserved0 & kM5RaCapRdma) != 0u) && m5_ra_rdma_enabled_env();
        ack.n_gpus = ng;
        ack.strict_iommu = strict_iommu ? 1 : 0;
        ack.cap_flags = rdma_want ? kM5RaCapRdma : 0u;
        ack.checkpoint_fp_lo = ck_fp.lo;
        ack.checkpoint_fp_hi = ck_fp.hi;
        ack.has_mtp = has_mtp_sidecar ? 1 : 0;
        ack.mtp_total_bytes = mtp_total_bytes;
        for (int i = 0; i < ng; ++i) {
          cudaSetDevice(devs[static_cast<size_t>(i)]);
          size_t fb = 0, tb = 0;
          cudaMemGetInfo(&fb, &tb);
          ack.gpu_ids[i] = devs[static_cast<size_t>(i)];
          ack.sm_arch[i] = sm_arches[static_cast<size_t>(i)];
          ack.total_bytes[i] = static_cast<uint64_t>(tb);
          // When a cached engine is already resident in VRAM, report at least startup baseline free VRAM
          // so the primary DP planner sees true node capacity (matching assign reuses VRAM; mismatched assign frees it first).
          ack.free_bytes[i] = cached_engine
                                  ? std::max<uint64_t>(static_cast<uint64_t>(fb), startup_free[static_cast<size_t>(i)])
                                  : static_cast<uint64_t>(fb);
          ack.nvlink_mask[i] = nvlink_masks[static_cast<size_t>(i)];
          ack.p2p_mask[i] = p2p_masks[static_cast<size_t>(i)];
        }
        if (!link.send_frame(M5RaMsgType::PpHelloAck, &ack, sizeof(ack), &rerr)) break;

        if (!match) {
          std::fprintf(stderr,
                       "[m5-pp-worker] PpHello mismatch (status=%d): primary(ver=%u,L=%d,D=%d,V=%d,fp=%s) "
                       "vs worker(ver=%u,L=%d,D=%d,V=%d,fp=%s)\n",
                       ack.status, hreq.proto_ver, hreq.n_layer, hreq.n_embd, hreq.n_vocab,
                       format_m5_checkpoint_fingerprint(req_fp).c_str(),
                       kM5PpProtoVer, mb.hp.n_layer, mb.hp.n_embd, mb.hp.effective_vocab(), fp_hex.c_str());
          std::fflush(stderr);
        } else if (rdma_want) {
          std::string rdma_detail;
          const M5RdmaUpgradeStatus ust =
              link.try_upgrade_rdma(/*is_server=*/true, /*rdma_allowed=*/true, &rdma_detail);
          if (ust == M5RdmaUpgradeStatus::Fatal) {
            std::fprintf(stderr, "[m5-pp-worker] RDMA handshake fatal (%s); closing client session\n",
                         rdma_detail.c_str());
            std::fflush(stderr);
            break;
          }
          std::fprintf(stderr, "[m5-pp-worker] Active transport: %s%s\n",
                       link.transport_name(),
                       rdma_detail.empty() ? "" : (std::string(" [") + rdma_detail + "]").c_str());
          std::fflush(stderr);
        } else {
          std::fprintf(stderr, "[m5-pp-worker] Active transport: TCP\n");
          std::fflush(stderr);
        }
        continue;
      }

      if (mt == M5RaMsgType::PpAssign) {
        if (hdr.payload_bytes != sizeof(M5PpAssignReq)) break;
        M5PpAssignReq areq{};
        if (!link.recv_payload(&areq, sizeof(areq), &rerr)) break;

        M5PpAssignAck ack{};
        std::string report_s;
        std::string err_s;

        // Close any lingering slots from previous session before reusing or rebuilding engine
        if (cached_engine) {
          for (int sl : sess_open_slots) {
            try { cached_engine->pp_tail_close_slot(sl); } catch (...) {}
          }
          sess_open_slots.clear();
        }

        const bool reuse_ok = cached_engine && has_cached_assign &&
                              (std::memcmp(&areq, &cached_assign, sizeof(areq)) == 0);
        if (reuse_ok) {
          const EngineInfo& ei = cached_engine->info();
          ack.status = 0;
          ack.n_stages = areq.n_stages;
          ack.n_gpus = ei.world_size;
          ack.all_vram = !ei.offloading ? 1 : 0;
          ack.expert_residency = ei.expert_residency;
          ack.load_sec = 0.0;
          ack.has_mtp = ei.has_mtp ? 1 : 0;
          ack.mtp_depth = ei.mtp_depth;
          ack.mtp_max_adaptive_depth = ei.mtp_max_adaptive_depth;
          ack.mtp_graphs = ei.mtp_graphs ? 1 : 0;
          ack.max_ver_chains = cached_engine->max_verify_chains();
          ack.max_ver_rows = cached_engine->max_verify_rows();
          report_s = cached_report;
          std::fprintf(stderr, "[m5-pp-worker] Reused cached %s engine (L%d..L%d, %d stage(s), mtp=%d, 0.00 s)\n",
                       cached_is_head ? "head" : "tail",
                       areq.layer_beg, areq.layer_end - 1, areq.n_stages, ack.has_mtp);
          std::fflush(stderr);
        } else {
          // Release previous engine VRAM cleanly before constructing new assignment
          cached_engine.reset();
          has_cached_assign = false;
          cached_is_head = false;
          cached_report.clear();

          const auto t_ld0 = std::chrono::steady_clock::now();
          try {
            if (areq.n_stages <= 0 || areq.n_stages > kM5PpMaxStages) {
              fail("m5-pp-worker: invalid n_stages={}", areq.n_stages);
            }
            if (areq.layer_beg < 0 || areq.layer_end <= areq.layer_beg || areq.layer_end > mb.hp.n_layer) {
              fail("m5-pp-worker: invalid layer range [{}, {})", areq.layer_beg, areq.layer_end);
            }
            const bool want_head = ((areq.flags & kM5PpFlagRemoteHead) != 0u);
            Mistral5Config ecfg{};
            ecfg.devices.clear();
            ecfg.max_context = std::max(2, areq.max_context);
            ecfg.max_requests = std::clamp(areq.max_requests, 1, 4096);
            ecfg.max_rows = std::clamp(areq.max_rows, 1, 65536);
            ecfg.prefill_chunk = std::clamp(areq.mb_rows, 64, 4096);
            ecfg.kv_mode = static_cast<KvMode>(areq.kv_mode);
            if ((areq.flags & kM5PpFlagKvRamForceOn) != 0u) {
              ecfg.kv_ram_policy = KvRamPolicy::ForceOn;
              ecfg.kv_ram = true;
            } else if ((areq.flags & kM5PpFlagKvRamForceOff) != 0u) {
              ecfg.kv_ram_policy = KvRamPolicy::ForceOff;
              ecfg.kv_ram = false;
            } else {
              ecfg.kv_ram_policy = KvRamPolicy::Auto;
              ecfg.kv_ram = false;
            }
            ecfg.exact_mode = ((areq.flags & kM5PpFlagExact) != 0u);
            ecfg.reproducible = ((areq.flags & kM5PpFlagDet) != 0u);
            ecfg.load_threads = cfg.load_threads > 0 ? cfg.load_threads : areq.load_threads;
            ecfg.vram_margin_gb = areq.vram_margin_gb;
            ecfg.expert_vram_gb = areq.expert_vram_gb;
            if (want_head) {
              // Remote head runs L0..L_cut-1 (no lm_head or MTP drafter); keep draft_depth > 0 when primary
              // uses MTP so head ranks allocate d_gdp_S_ver / d_gdp_qkv_ver for speculative verify!
              ecfg.drafter_path = "none";
              const bool need_ver = ((areq.flags & kM5PpFlagWantMtp) != 0u) && areq.draft_depth > 0;
              ecfg.draft_depth = need_ver ? std::clamp(areq.draft_depth, 1, 15) : 0;
              ecfg.draft_depth_explicit = ((areq.flags & kM5PpFlagAdaptiveMtp) == 0u);
            } else {
              const bool want_mtp = ((areq.flags & kM5PpFlagWantMtp) != 0u) && has_mtp_sidecar && areq.draft_depth > 0;
              if (want_mtp) {
                ecfg.drafter_path = mtp_path;
                ecfg.draft_depth = std::clamp(areq.draft_depth, 1, 15);
                ecfg.draft_depth_explicit = ((areq.flags & kM5PpFlagAdaptiveMtp) == 0u);
              } else {
                ecfg.drafter_path = "none";
                ecfg.draft_depth = 0;
                ecfg.draft_depth_explicit = true;
              }
            }
            ecfg.pp_enable = true;
            ecfg.pp_tail.active = true;
            ecfg.pp_tail.is_head = want_head;
            ecfg.pp_tail.layer_beg = areq.layer_beg;
            ecfg.pp_tail.layer_end = areq.layer_end;
            ecfg.pp_tail.mb_rows = ecfg.prefill_chunk;

            for (int s = 0; s < areq.n_stages; ++s) {
              const auto& sw = areq.stages[s];
              if (sw.n_gpus <= 0 || sw.n_gpus > kM5PpMaxGpusPerStage) {
                fail("m5-pp-worker: invalid stage {} n_gpus={}", s, sw.n_gpus);
              }
              std::vector<int> sg;
              sg.reserve(static_cast<size_t>(sw.n_gpus));
              for (int k = 0; k < sw.n_gpus; ++k) {
                sg.push_back(sw.gpu_ids[k]);
                ecfg.devices.push_back(sw.gpu_ids[k]);
              }
              ecfg.pp_tail.stage_gpus.push_back(std::move(sg));
              ecfg.pp_tail.stage_layer_begs.push_back(sw.layer_beg);
              ecfg.pp_tail.stage_layer_ends.push_back(sw.layer_end);
            }

            cached_engine = std::make_unique<Mistral5Engine>(mf, mb, ecfg);
            cached_assign = areq;
            has_cached_assign = true;
            cached_is_head = want_head;
            const double load_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ld0).count();
            const EngineInfo& ei = cached_engine->info();
            cached_report = ei.load_report;

            ack.status = 0;
            ack.n_stages = areq.n_stages;
            ack.n_gpus = ei.world_size;
            ack.all_vram = !ei.offloading ? 1 : 0;
            ack.expert_residency = ei.expert_residency;
            ack.load_sec = load_s;
            ack.has_mtp = ei.has_mtp ? 1 : 0;
            ack.mtp_depth = ei.mtp_depth;
            ack.mtp_max_adaptive_depth = ei.mtp_max_adaptive_depth;
            ack.mtp_graphs = ei.mtp_graphs ? 1 : 0;
            ack.max_ver_chains = cached_engine->max_verify_chains();
            ack.max_ver_rows = cached_engine->max_verify_rows();
            report_s = cached_report;
            std::fprintf(stderr,
                         "[m5-pp-worker] %s engine loaded (L%d..L%d, %d stage(s), %d GPU(s), residency=%.1f%%, "
                         "mtp=%d[d=%d..%d,g=%d], ver=%dx%d, %.2f s)\n",
                         want_head ? "Head" : "Tail",
                         areq.layer_beg, areq.layer_end - 1, areq.n_stages, ei.world_size,
                         ei.expert_residency * 100.0, ack.has_mtp, ack.mtp_depth, ack.mtp_max_adaptive_depth,
                         ack.mtp_graphs, ack.max_ver_chains, ack.max_ver_rows, load_s);
            std::fflush(stderr);
          } catch (const std::exception& e) {
            cached_engine.reset();
            has_cached_assign = false;
            ack.status = -1;
            err_s = e.what();
            std::fprintf(stderr, "[m5-pp-worker] PpAssign failed: %s\n", err_s.c_str());
            std::fflush(stderr);
          }
        }

        ack.report_bytes = static_cast<uint32_t>(report_s.size());
        ack.err_bytes = static_cast<uint32_t>(err_s.size());
        const void* ptrs[3] = {&ack, report_s.data(), err_s.data()};
        const uint64_t lens[3] = {sizeof(ack), report_s.size(), err_s.size()};
        if (!link.send_frame_iov(M5RaMsgType::PpAssignAck, ptrs, lens, 3, &rerr)) break;
        continue;
      }

      if (mt == M5RaMsgType::PpOpenSlot) {
        if (hdr.payload_bytes != sizeof(M5PpSlotMsg)) break;
        M5PpSlotMsg msg{};
        if (!link.recv_payload(&msg, sizeof(msg), &rerr)) break;
        M5PpSlotAck ack{0, msg.slot};
        if (!cached_engine) {
          ack.status = -1;
        } else {
          try {
            cached_engine->pp_tail_open_slot(msg.slot);
            sess_open_slots.insert(msg.slot);
          } catch (const std::exception& e) {
            std::fprintf(stderr, "[m5-pp-worker] PpOpenSlot(%d) failed: %s\n", msg.slot, e.what());
            std::fflush(stderr);
            ack.status = -1;
          }
        }
        if (!link.send_frame(M5RaMsgType::PpOpenSlotAck, &ack, sizeof(ack), &rerr)) break;
        continue;
      }

      if (mt == M5RaMsgType::PpCloseSlot) {
        if (hdr.payload_bytes != sizeof(M5PpSlotMsg)) break;
        M5PpSlotMsg msg{};
        if (!link.recv_payload(&msg, sizeof(msg), &rerr)) break;
        M5PpSlotAck ack{0, msg.slot};
        if (cached_engine) {
          try {
            cached_engine->pp_tail_close_slot(msg.slot);
            sess_open_slots.erase(msg.slot);
          } catch (...) {
            ack.status = -1;
          }
        }
        if (!link.send_frame(M5RaMsgType::PpCloseSlotAck, &ack, sizeof(ack), &rerr)) break;
        continue;
      }

      if (mt == M5RaMsgType::PpPrefillMb) {
        if (hdr.payload_bytes < sizeof(M5PpPrefillMbHdr)) break;
        M5PpPrefillMbHdr mbh{};
        if (!link.recv_payload(&mbh, sizeof(mbh), &rerr)) break;
        const uint64_t data_b = hdr.payload_bytes - sizeof(mbh);
        const bool has_tokens = ((mbh.flags & kM5PpFlagHasTokens) != 0u);
        const uint64_t tok_b = has_tokens ? static_cast<uint64_t>(std::max(0, mbh.cb)) * sizeof(int32_t) : 0ULL;
        if (data_b != static_cast<uint64_t>(mbh.payload_bytes) + tok_b) {
          std::fprintf(stderr, "[m5-pp-worker] PpPrefillMb payload mismatch (%llu vs %u + %llu)\n",
                       static_cast<unsigned long long>(data_b), mbh.payload_bytes,
                       static_cast<unsigned long long>(tok_b));
          break;
        }
        if (rx_buf.size() < static_cast<size_t>(data_b)) rx_buf.resize(static_cast<size_t>(data_b));
        if (data_b > 0 && !link.recv_payload(rx_buf.data(), data_b, &rerr)) break;

        const bool is_f16 = ((mbh.flags & kM5PpFlagFp16) != 0u);
        const bool is_first = ((mbh.flags & kM5PpFlagIsFirst) != 0u);
        const bool is_final = ((mbh.flags & kM5PpFlagIsFinal) != 0u);
        const bool want_last = ((mbh.flags & kM5PpFlagWantLastLogits) != 0u);
        const bool want_am = ((mbh.flags & kM5PpFlagWantArgmax) != 0u);
        const bool want_all = ((mbh.flags & kM5PpFlagWantAllLogits) != 0u);
        const int32_t* mb_tokens = (has_tokens && mbh.cb > 0)
                                       ? reinterpret_cast<const int32_t*>(rx_buf.data() + mbh.payload_bytes)
                                       : nullptr;

        ++sess_mbs;
        std::string wave_err;
        try {
          if (!cached_engine) fail("m5-pp-worker: PpPrefillMb received before PpAssign");
          if (is_first) {
            cached_engine->pp_tail_begin_wave(mbh.slot);
          }
          cached_engine->pp_tail_submit_mb(mbh.slot, mbh.pos0, mbh.cb, rx_buf.data(), is_f16,
                                           is_final, want_last, want_am, want_all, mb_tokens);
          if (is_final) {
            int32_t am = -1;
            std::vector<float> last_lg;
            std::vector<std::vector<float>> all_lg;
            std::vector<float> st_ms;
            cached_engine->pp_tail_finish_wave(&am,
                                               want_last ? &last_lg : nullptr,
                                               want_all ? &all_lg : nullptr,
                                               &st_ms);
            M5PpPrefillRespHdr rh{};
            rh.status = 0;
            rh.argmax = am;
            rh.n_stages = std::min<int32_t>(static_cast<int32_t>(st_ms.size()), kM5PpMaxStages);
            for (int i = 0; i < rh.n_stages; ++i) rh.stage_ms[i] = st_ms[static_cast<size_t>(i)];

            const void* ptrs[2] = {&rh, nullptr};
            uint64_t lens[2] = {sizeof(rh), 0ULL};
            int n_iov = 1;
            if (want_all && !all_lg.empty()) {
              const size_t V = all_lg[0].size();
              rh.n_logits_rows = static_cast<int32_t>(all_lg.size());
              tx_logits_flat.resize(all_lg.size() * V);
              for (size_t i = 0; i < all_lg.size(); ++i) {
                std::memcpy(tx_logits_flat.data() + i * V, all_lg[i].data(), V * sizeof(float));
              }
              ptrs[1] = tx_logits_flat.data();
              lens[1] = tx_logits_flat.size() * sizeof(float);
              n_iov = 2;
            } else if (want_last && !last_lg.empty()) {
              rh.n_logits_rows = 1;
              ptrs[1] = last_lg.data();
              lens[1] = last_lg.size() * sizeof(float);
              n_iov = 2;
            }
            if (!link.send_frame_iov(M5RaMsgType::PpPrefillResp, ptrs, lens, n_iov, &rerr)) break;
          }
        } catch (const std::exception& e) {
          wave_err = e.what();
          std::fprintf(stderr, "[m5-pp-worker] PpPrefillMb(mb=%d) failed: %s\n", mbh.mb_idx, wave_err.c_str());
          std::fflush(stderr);
          if (is_final) {
            M5PpPrefillRespHdr rh{};
            rh.status = -1;
            rh.err_bytes = static_cast<uint32_t>(wave_err.size());
            const void* ptrs[2] = {&rh, wave_err.data()};
            const uint64_t lens[2] = {sizeof(rh), wave_err.size()};
            (void)link.send_frame_iov(M5RaMsgType::PpPrefillResp, ptrs, lens, wave_err.empty() ? 1 : 2, &rerr);
          }
          break;
        }
        continue;
      }

      if (mt == M5RaMsgType::PpDecodeReq) {
        if (hdr.payload_bytes < sizeof(M5PpDecodeReqHdr)) break;
        M5PpDecodeReqHdr dh{};
        if (!link.recv_payload(&dh, sizeof(dh), &rerr)) break;
        const uint64_t need_b = static_cast<uint64_t>(dh.streams_bytes) + static_cast<uint64_t>(dh.meta_bytes);
        if (hdr.payload_bytes != sizeof(dh) + need_b) break;
        if (rx_buf.size() < static_cast<size_t>(need_b)) rx_buf.resize(static_cast<size_t>(need_b));
        if (need_b > 0 && !link.recv_payload(rx_buf.data(), need_b, &rerr)) break;

        ++sess_decodes;
        const uint8_t* streams_ptr = rx_buf.data();
        const uint8_t* meta_base = rx_buf.data() + static_cast<size_t>(dh.streams_bytes);
        const size_t meta_total = static_cast<size_t>(dh.meta_bytes);
        const bool is_f16 = ((dh.flags & kM5PpFlagFp16) != 0u);

        std::string derr;
        StepOut sout{};
        bool ok = true;
        try {
          if (!cached_engine) fail("m5-pp-worker: PpDecodeReq received before PpAssign");
          if (dh.R <= 0 || dh.R > 4096) fail("m5-pp-worker: invalid decode R={}", dh.R);

          size_t off = 0;
          std::vector<StepRowIn> rows;
          std::vector<int32_t> pos_ids;
          deserialize_row_shapes(meta_base, meta_total, off, dh.R, rows, pos_ids);
          cached_engine->pp_tail_decode_batch(rows, pos_ids, streams_ptr, is_f16, sout);
        } catch (const std::exception& e) {
          ok = false;
          derr = e.what();
          std::fprintf(stderr, "[m5-pp-worker] PpDecodeReq failed: %s\n", derr.c_str());
          std::fflush(stderr);
        }

        if (!ok) {
          M5PpDecodeRespHdr rh{};
          rh.status = -1;
          rh.R = dh.R;
          rh.err_bytes = static_cast<uint32_t>(derr.size());
          const void* ptrs[2] = {&rh, derr.data()};
          const uint64_t lens[2] = {sizeof(rh), derr.size()};
          if (!link.send_frame_iov(M5RaMsgType::PpDecodeResp, ptrs, lens, derr.empty() ? 1 : 2, &rerr)) break;
          continue;
        }

        serialize_step_rows(tx_buf, dh.R, sout.argmax, nullptr, &sout.logits, &sout.topk);
        M5PpDecodeRespHdr rh{};
        rh.status = 0;
        rh.R = dh.R;
        rh.payload_bytes = static_cast<uint32_t>(tx_buf.size());
        const void* ptrs[2] = {&rh, tx_buf.data()};
        const uint64_t lens[2] = {sizeof(rh), tx_buf.size()};
        if (!link.send_frame_iov(M5RaMsgType::PpDecodeResp, ptrs, lens, 2, &rerr)) break;
        continue;
      }

      if (mt == M5RaMsgType::PpMtpDraftChain) {
        if (hdr.payload_bytes != sizeof(M5PpMtpDraftChainReq)) break;
        M5PpMtpDraftChainReq dreq{};
        if (!link.recv_payload(&dreq, sizeof(dreq), &rerr)) break;
        M5PpMtpDraftChainResp rh{};
        std::vector<int32_t> toks;
        std::vector<float> probs;
        std::string derr;
        try {
          if (!cached_engine) fail("m5-pp-worker: PpMtpDraftChain before PpAssign");
          const bool ok_f = cached_engine->mtp_draft_chain_greedy(
              dreq.slot, dreq.root_token, dreq.depth, toks, dreq.want_probs ? &probs : nullptr);
          rh.status = 0;
          rh.ok_fused = ok_f ? 1 : 0;
          rh.depth = ok_f ? static_cast<int32_t>(toks.size()) : 0;
        } catch (const std::exception& e) {
          rh.status = -1;
          derr = e.what();
          rh.err_bytes = static_cast<uint32_t>(derr.size());
          std::fprintf(stderr, "[m5-pp-worker] PpMtpDraftChain failed: %s\n", derr.c_str());
          std::fflush(stderr);
        }
        if (rh.status != 0) {
          const void* ptrs[2] = {&rh, derr.data()};
          const uint64_t lens[2] = {sizeof(rh), derr.size()};
          if (!link.send_frame_iov(M5RaMsgType::PpMtpDraftChainResp, ptrs, lens, derr.empty() ? 1 : 2, &rerr)) break;
        } else if (rh.ok_fused != 0) {
          const void* ptrs[3] = {&rh, toks.data(), probs.data()};
          const uint64_t lens[3] = {
              sizeof(rh),
              toks.size() * sizeof(int32_t),
              (dreq.want_probs ? probs.size() * sizeof(float) : 0ULL),
          };
          if (!link.send_frame_iov(M5RaMsgType::PpMtpDraftChainResp, ptrs, lens, dreq.want_probs ? 3 : 2, &rerr)) break;
        } else {
          if (!link.send_frame(M5RaMsgType::PpMtpDraftChainResp, &rh, sizeof(rh), &rerr)) break;
        }
        continue;
      }

      if (mt == M5RaMsgType::PpMtpDraftSampled) {
        if (hdr.payload_bytes != sizeof(M5PpMtpDraftSampledReq)) break;
        M5PpMtpDraftSampledReq sreq{};
        if (!link.recv_payload(&sreq, sizeof(sreq), &rerr)) break;
        M5PpMtpDraftSampledResp rh{};
        std::vector<int32_t> toks;
        std::vector<std::vector<int32_t>> dtoks;
        std::vector<std::vector<double>> dprobs;
        std::string derr;
        try {
          if (!cached_engine) fail("m5-pp-worker: PpMtpDraftSampled before PpAssign");
          const bool ok_f = cached_engine->mtp_draft_chain_sampled(
              sreq.slot, sreq.root_token, sreq.depth, sreq.root_pos, sreq.seed,
              sreq.temperature, sreq.top_k, sreq.top_p, sreq.min_p, toks, dtoks, dprobs);
          rh.status = 0;
          rh.ok_fused = ok_f ? 1 : 0;
          rh.depth = ok_f ? static_cast<int32_t>(toks.size()) : 0;
        } catch (const std::exception& e) {
          rh.status = -1;
          derr = e.what();
          rh.err_bytes = static_cast<uint32_t>(derr.size());
          std::fprintf(stderr, "[m5-pp-worker] PpMtpDraftSampled failed: %s\n", derr.c_str());
          std::fflush(stderr);
        }
        if (rh.status != 0) {
          const void* ptrs[2] = {&rh, derr.data()};
          const uint64_t lens[2] = {sizeof(rh), derr.size()};
          if (!link.send_frame_iov(M5RaMsgType::PpMtpDraftSampledResp, ptrs, lens, derr.empty() ? 1 : 2, &rerr)) break;
        } else if (rh.ok_fused != 0) {
          tx_buf.clear();
          append_bytes(tx_buf, toks.data(), toks.size() * sizeof(int32_t));
          for (int k = 0; k < rh.depth; ++k) {
            const int32_t nk = static_cast<int32_t>(std::min(dtoks[static_cast<size_t>(k)].size(),
                                                             dprobs[static_cast<size_t>(k)].size()));
            append_pod(tx_buf, nk);
            if (nk > 0) {
              append_bytes(tx_buf, dtoks[static_cast<size_t>(k)].data(), static_cast<size_t>(nk) * sizeof(int32_t));
              append_bytes(tx_buf, dprobs[static_cast<size_t>(k)].data(), static_cast<size_t>(nk) * sizeof(double));
            }
          }
          rh.payload_bytes = static_cast<uint32_t>(tx_buf.size());
          const void* ptrs[2] = {&rh, tx_buf.data()};
          const uint64_t lens[2] = {sizeof(rh), tx_buf.size()};
          if (!link.send_frame_iov(M5RaMsgType::PpMtpDraftSampledResp, ptrs, lens, 2, &rerr)) break;
        } else {
          if (!link.send_frame(M5RaMsgType::PpMtpDraftSampledResp, &rh, sizeof(rh), &rerr)) break;
        }
        continue;
      }

      if (mt == M5RaMsgType::PpMtpDraftStep) {
        if (hdr.payload_bytes < sizeof(M5PpMtpDraftStepReq)) break;
        M5PpMtpDraftStepReq dreq{};
        if (!link.recv_payload(&dreq, sizeof(dreq), &rerr)) break;
        if (hdr.payload_bytes != sizeof(dreq) + dreq.meta_bytes) break;
        if (rx_buf.size() < dreq.meta_bytes) rx_buf.resize(dreq.meta_bytes);
        if (dreq.meta_bytes > 0 && !link.recv_payload(rx_buf.data(), dreq.meta_bytes, &rerr)) break;

        std::string derr;
        std::vector<int32_t> am;
        std::vector<float> probs;
        std::vector<std::vector<float>> lgs;
        std::vector<TopKRow> tks;
        bool ok = true;
        try {
          if (!cached_engine) fail("m5-pp-worker: PpMtpDraftStep before PpAssign");
          if (dreq.B <= 0 || dreq.B > 1024) fail("m5-pp-worker: invalid PpMtpDraftStep B={}", dreq.B);
          size_t off = 0;
          std::vector<int> req_slots(static_cast<size_t>(dreq.B));
          for (int i = 0; i < dreq.B; ++i) {
            int32_t sl = -1;
            if (!read_pod(rx_buf.data(), dreq.meta_bytes, off, &sl)) fail("m5-pp-worker: truncated mtp slots");
            req_slots[static_cast<size_t>(i)] = sl;
          }
          std::vector<int32_t> tokens(static_cast<size_t>(dreq.B));
          if (!read_bytes(rx_buf.data(), dreq.meta_bytes, off, tokens.data(),
                          static_cast<size_t>(dreq.B) * sizeof(int32_t))) {
            fail("m5-pp-worker: truncated mtp tokens");
          }
          uint32_t has_shapes = 0u;
          if (!read_pod(rx_buf.data(), dreq.meta_bytes, off, &has_shapes)) {
            fail("m5-pp-worker: truncated mtp has_shapes");
          }
          if (has_shapes != 0u) {
            std::vector<StepRowIn> srows;
            std::vector<int32_t> spos;
            deserialize_row_shapes(rx_buf.data(), dreq.meta_bytes, off, dreq.B, srows, spos);
            std::vector<LogitShapeRow> shapes(static_cast<size_t>(dreq.B));
            for (int i = 0; i < dreq.B; ++i) shapes[static_cast<size_t>(i)] = std::move(srows[static_cast<size_t>(i)].shape);
            cached_engine->mtp_draft_batch_shaped(
                req_slots, tokens, dreq.use_trunk_h != 0, dreq.top_k, shapes, tks, am,
                dreq.want_probs ? &probs : nullptr);
          } else {
            cached_engine->mtp_draft_batch(
                req_slots, tokens, dreq.use_trunk_h != 0, dreq.want_logits != 0, lgs, am,
                dreq.want_probs ? &probs : nullptr);
          }
        } catch (const std::exception& e) {
          ok = false;
          derr = e.what();
          std::fprintf(stderr, "[m5-pp-worker] PpMtpDraftStep failed: %s\n", derr.c_str());
          std::fflush(stderr);
        }
        if (!ok) {
          M5PpMtpDraftStepResp rh{};
          rh.status = -1;
          rh.B = dreq.B;
          rh.err_bytes = static_cast<uint32_t>(derr.size());
          const void* ptrs[2] = {&rh, derr.data()};
          const uint64_t lens[2] = {sizeof(rh), derr.size()};
          if (!link.send_frame_iov(M5RaMsgType::PpMtpDraftStepResp, ptrs, lens, derr.empty() ? 1 : 2, &rerr)) break;
          continue;
        }
        serialize_step_rows(tx_buf, dreq.B, am, dreq.want_probs ? &probs : nullptr, &lgs, &tks);
        M5PpMtpDraftStepResp rh{};
        rh.status = 0;
        rh.B = dreq.B;
        rh.payload_bytes = static_cast<uint32_t>(tx_buf.size());
        const void* ptrs[2] = {&rh, tx_buf.data()};
        const uint64_t lens[2] = {sizeof(rh), tx_buf.size()};
        if (!link.send_frame_iov(M5RaMsgType::PpMtpDraftStepResp, ptrs, lens, 2, &rerr)) break;
        continue;
      }

      if (mt == M5RaMsgType::PpVerifyReq) {
        if (hdr.payload_bytes < sizeof(M5PpVerifyReqHdr)) break;
        M5PpVerifyReqHdr vh{};
        if (!link.recv_payload(&vh, sizeof(vh), &rerr)) break;
        const uint64_t need_b = static_cast<uint64_t>(vh.streams_bytes) + static_cast<uint64_t>(vh.meta_bytes);
        if (hdr.payload_bytes != sizeof(vh) + need_b) break;
        if (rx_buf.size() < static_cast<size_t>(need_b)) rx_buf.resize(static_cast<size_t>(need_b));
        if (need_b > 0 && !link.recv_payload(rx_buf.data(), need_b, &rerr)) break;

        ++sess_decodes;
        const uint8_t* streams_ptr = rx_buf.data();
        const uint8_t* meta_base = rx_buf.data() + static_cast<size_t>(vh.streams_bytes);
        const size_t meta_total = static_cast<size_t>(vh.meta_bytes);
        const bool is_f16 = ((vh.flags & kM5PpFlagFp16) != 0u);

        std::string derr;
        std::vector<int32_t> flat_am;
        std::vector<std::vector<float>> flat_lg;
        std::vector<TopKRow> flat_tk;
        bool ok = true;
        try {
          if (!cached_engine) fail("m5-pp-worker: PpVerifyReq before PpAssign");
          if (vh.R <= 0 || vh.R > 4096 || vh.n_chains <= 0 || vh.n_chains > 1024) {
            fail("m5-pp-worker: invalid PpVerifyReq R={} n_chains={}", vh.R, vh.n_chains);
          }
          size_t off = 0;
          std::vector<int32_t> ch_slots(static_cast<size_t>(vh.n_chains));
          std::vector<int32_t> ch_offs(static_cast<size_t>(vh.n_chains));
          std::vector<int32_t> ch_lens(static_cast<size_t>(vh.n_chains));
          std::vector<int32_t> flat_tokens(static_cast<size_t>(vh.R));
          if (!read_bytes(meta_base, meta_total, off, ch_slots.data(), static_cast<size_t>(vh.n_chains) * sizeof(int32_t)) ||
              !read_bytes(meta_base, meta_total, off, ch_offs.data(), static_cast<size_t>(vh.n_chains) * sizeof(int32_t)) ||
              !read_bytes(meta_base, meta_total, off, ch_lens.data(), static_cast<size_t>(vh.n_chains) * sizeof(int32_t)) ||
              !read_bytes(meta_base, meta_total, off, flat_tokens.data(), static_cast<size_t>(vh.R) * sizeof(int32_t))) {
            fail("m5-pp-worker: truncated PpVerifyReq chain metadata");
          }
          std::vector<StepRowIn> flat_rows;
          std::vector<int32_t> pos_ids;
          deserialize_row_shapes(meta_base, meta_total, off, vh.R, flat_rows, pos_ids);

          std::vector<ChainVerifyIn> chains(static_cast<size_t>(vh.n_chains));
          for (int ci = 0; ci < vh.n_chains; ++ci) {
            const int o0 = ch_offs[static_cast<size_t>(ci)];
            const int len = ch_lens[static_cast<size_t>(ci)];
            if (o0 < 0 || len <= 0 || o0 + len > vh.R) fail("m5-pp-worker: invalid verify chain bounds");
            auto& ch = chains[static_cast<size_t>(ci)];
            ch.slot = ch_slots[static_cast<size_t>(ci)];
            ch.want_logits = flat_rows[static_cast<size_t>(o0)].want_logits;
            ch.top_k = flat_rows[static_cast<size_t>(o0)].top_k;
            ch.tokens.resize(static_cast<size_t>(len));
            bool any_sh = false;
            for (int t = 0; t < len; ++t) {
              ch.tokens[static_cast<size_t>(t)] = flat_tokens[static_cast<size_t>(o0 + t)];
              const auto& sh = flat_rows[static_cast<size_t>(o0 + t)].shape;
              if (sh.has_mask() || sh.has_penalties() || sh.has_temperature()) any_sh = true;
            }
            if (any_sh) {
              ch.shapes.resize(static_cast<size_t>(len));
              for (int t = 0; t < len; ++t) {
                ch.shapes[static_cast<size_t>(t)] = std::move(flat_rows[static_cast<size_t>(o0 + t)].shape);
              }
            }
          }

          std::vector<ChainVerifyOut> vout;
          cached_engine->pp_tail_verify_chains(chains, pos_ids, ch_slots, ch_offs, ch_lens,
                                               streams_ptr, is_f16, vout);
          flat_am.assign(static_cast<size_t>(vh.R), -1);
          bool any_lg = false, any_tk = false;
          for (const auto& co : vout) {
            if (!co.logits.empty()) any_lg = true;
            if (!co.topk.empty()) any_tk = true;
          }
          if (any_lg) flat_lg.resize(static_cast<size_t>(vh.R));
          if (any_tk) flat_tk.resize(static_cast<size_t>(vh.R));
          for (int ci = 0; ci < vh.n_chains; ++ci) {
            const int o0 = ch_offs[static_cast<size_t>(ci)];
            const int len = ch_lens[static_cast<size_t>(ci)];
            auto& co = vout[static_cast<size_t>(ci)];
            for (int t = 0; t < len; ++t) {
              const size_t ri = static_cast<size_t>(o0 + t);
              if (static_cast<size_t>(t) < co.argmax.size()) flat_am[ri] = co.argmax[static_cast<size_t>(t)];
              if (any_lg && static_cast<size_t>(t) < co.logits.size()) flat_lg[ri] = std::move(co.logits[static_cast<size_t>(t)]);
              if (any_tk && static_cast<size_t>(t) < co.topk.size()) flat_tk[ri] = std::move(co.topk[static_cast<size_t>(t)]);
            }
          }
        } catch (const std::exception& e) {
          ok = false;
          derr = e.what();
          std::fprintf(stderr, "[m5-pp-worker] PpVerifyReq failed: %s\n", derr.c_str());
          std::fflush(stderr);
        }

        if (!ok) {
          M5PpDecodeRespHdr rh{};
          rh.status = -1;
          rh.R = vh.R;
          rh.err_bytes = static_cast<uint32_t>(derr.size());
          const void* ptrs[2] = {&rh, derr.data()};
          const uint64_t lens[2] = {sizeof(rh), derr.size()};
          if (!link.send_frame_iov(M5RaMsgType::PpVerifyResp, ptrs, lens, derr.empty() ? 1 : 2, &rerr)) break;
          continue;
        }

        serialize_step_rows(tx_buf, vh.R, flat_am, nullptr, &flat_lg, &flat_tk);
        M5PpDecodeRespHdr rh{};
        rh.status = 0;
        rh.R = vh.R;
        rh.payload_bytes = static_cast<uint32_t>(tx_buf.size());
        const void* ptrs[2] = {&rh, tx_buf.data()};
        const uint64_t lens[2] = {sizeof(rh), tx_buf.size()};
        if (!link.send_frame_iov(M5RaMsgType::PpVerifyResp, ptrs, lens, 2, &rerr)) break;
        continue;
      }

      if (mt == M5RaMsgType::PpCommitReq) {
        if (hdr.payload_bytes < sizeof(M5PpCommitReqHdr)) break;
        M5PpCommitReqHdr chdr{};
        if (!link.recv_payload(&chdr, sizeof(chdr), &rerr)) break;
        if (hdr.payload_bytes != sizeof(chdr) + chdr.payload_bytes) break;
        if (rx_buf.size() < chdr.payload_bytes) rx_buf.resize(chdr.payload_bytes);
        if (chdr.payload_bytes > 0 && !link.recv_payload(rx_buf.data(), chdr.payload_bytes, &rerr)) break;

        M5PpCommitRespHdr rh{};
        std::string derr;
        try {
          if (!cached_engine) fail("m5-pp-worker: PpCommitReq before PpAssign");
          if (chdr.n_commits < 0 || chdr.n_commits > 1024) fail("m5-pp-worker: invalid n_commits={}", chdr.n_commits);
          size_t off = 0;
          std::vector<ChainCommitIn> commits(static_cast<size_t>(chdr.n_commits));
          for (int i = 0; i < chdr.n_commits; ++i) {
            M5PpCommitItemWire w{};
            if (!read_pod(rx_buf.data(), chdr.payload_bytes, off, &w)) {
              fail("m5-pp-worker: truncated PpCommitItemWire");
            }
            if (w.n_tokens < 0 || w.n_tokens > 256) fail("m5-pp-worker: invalid commit n_tokens={}", w.n_tokens);
            auto& cm = commits[static_cast<size_t>(i)];
            cm.slot = w.slot;
            cm.n_accept_total = w.n_accept_total;
            cm.bonus_token = w.bonus_token;
            cm.tokens.resize(static_cast<size_t>(w.n_tokens));
            if (w.n_tokens > 0 && !read_bytes(rx_buf.data(), chdr.payload_bytes, off, cm.tokens.data(),
                                              static_cast<size_t>(w.n_tokens) * sizeof(int32_t))) {
              fail("m5-pp-worker: truncated commit tokens");
            }
          }
          if (cached_is_head) {
            cached_engine->pp_head_commit_chains(commits);
          } else {
            cached_engine->pp_tail_commit_chains(commits);
          }
          rh.status = 0;
        } catch (const std::exception& e) {
          rh.status = -1;
          derr = e.what();
          rh.err_bytes = static_cast<uint32_t>(derr.size());
          std::fprintf(stderr, "[m5-pp-worker] PpCommitReq failed: %s\n", derr.c_str());
          std::fflush(stderr);
        }
        const void* ptrs[2] = {&rh, derr.data()};
        const uint64_t lens[2] = {sizeof(rh), derr.size()};
        if (!link.send_frame_iov(M5RaMsgType::PpCommitResp, ptrs, lens, derr.empty() ? 1 : 2, &rerr)) break;
        continue;
      }

      if (mt == M5RaMsgType::PpFetchLogitsReq) {
        if (hdr.payload_bytes != sizeof(M5PpFetchLogitsReq)) break;
        M5PpFetchLogitsReq req{};
        if (!link.recv_payload(&req, sizeof(req), &rerr)) break;
        M5PpFetchLogitsResp rh{};
        std::string derr;
        tx_logits_flat.clear();
        try {
          if (!cached_engine) fail("m5-pp-worker: PpFetchLogitsReq before PpAssign");
          if (cached_engine->fetch_last_lm_logits_row(req.row_idx, tx_logits_flat)) {
            rh.status = 0;
            rh.n_vocab = static_cast<int32_t>(tx_logits_flat.size());
          } else {
            rh.status = -1;
            derr = "fallback logits row unavailable on remote tail";
            rh.err_bytes = static_cast<uint32_t>(derr.size());
          }
        } catch (const std::exception& e) {
          rh.status = -1;
          derr = e.what();
          rh.err_bytes = static_cast<uint32_t>(derr.size());
        }
        if (rh.status == 0) {
          const void* ptrs[2] = {&rh, tx_logits_flat.data()};
          const uint64_t lens[2] = {sizeof(rh), tx_logits_flat.size() * sizeof(float)};
          if (!link.send_frame_iov(M5RaMsgType::PpFetchLogitsResp, ptrs, lens, 2, &rerr)) break;
        } else {
          const void* ptrs[2] = {&rh, derr.data()};
          const uint64_t lens[2] = {sizeof(rh), derr.size()};
          if (!link.send_frame_iov(M5RaMsgType::PpFetchLogitsResp, ptrs, lens, derr.empty() ? 1 : 2, &rerr)) break;
        }
        continue;
      }

      if (mt == M5RaMsgType::PpHeadPrefillWave) {
        if (hdr.payload_bytes < sizeof(M5PpHeadPrefillWaveHdr)) break;
        M5PpHeadPrefillWaveHdr wh{};
        if (!link.recv_payload(&wh, sizeof(wh), &rerr)) break;
        const uint64_t tok_b = static_cast<uint64_t>(std::max(0, wh.n_tokens)) * sizeof(int32_t);
        if (hdr.payload_bytes != sizeof(wh) + tok_b) break;
        std::vector<int32_t> toks(static_cast<size_t>(std::max(0, wh.n_tokens)));
        if (tok_b > 0 && !link.recv_payload(toks.data(), tok_b, &rerr)) break;

        bool link_broken = false;
        try {
          if (!cached_engine || !cached_is_head) fail("m5-pp-worker: PpHeadPrefillWave requires head assignment");
          auto on_mb = [&](int mb_idx, int cb, const void* s_ptr, uint64_t s_bytes, bool is_f16,
                           const std::vector<float>& st_ms, std::string* cb_err) -> bool {
            M5PpHeadStreamsRespHdr rh{};
            rh.status = 0;
            rh.mb_idx = mb_idx;
            rh.R = cb;
            rh.flags = is_f16 ? kM5PpFlagFp16 : 0u;
            rh.streams_bytes = static_cast<uint32_t>(s_bytes);
            rh.n_stage_ms = std::min<int>(static_cast<int>(st_ms.size()), kM5PpMaxStages);
            for (int i = 0; i < rh.n_stage_ms; ++i) rh.stage_ms[i] = st_ms[static_cast<size_t>(i)];
            const void* ptrs[2] = {&rh, s_ptr};
            const uint64_t lens[2] = {sizeof(rh), s_bytes};
            ++sess_mbs;
            return link.send_frame_iov(M5RaMsgType::PpHeadPrefillResp, ptrs, lens, s_bytes > 0 ? 2 : 1, cb_err);
          };
          cached_engine->pp_head_prefill_wave(wh.slot, wh.pos0, toks.data(), wh.n_tokens, wh.mb_rows, on_mb);
        } catch (const std::exception& e) {
          M5PpHeadStreamsRespHdr rh{};
          rh.status = -1;
          std::string derr = e.what();
          rh.err_bytes = static_cast<uint32_t>(derr.size());
          std::fprintf(stderr, "[m5-pp-worker] PpHeadPrefillWave failed: %s\n", derr.c_str());
          std::fflush(stderr);
          const void* ptrs[2] = {&rh, derr.data()};
          const uint64_t lens[2] = {sizeof(rh), derr.size()};
          if (!link.send_frame_iov(M5RaMsgType::PpHeadPrefillResp, ptrs, lens, derr.empty() ? 1 : 2, &rerr)) {
            link_broken = true;
          }
        }
        if (link_broken) break;
        continue;
      }

      if (mt == M5RaMsgType::PpHeadDecodeReq) {
        if (hdr.payload_bytes < sizeof(M5PpHeadDecodeReqHdr)) break;
        M5PpHeadDecodeReqHdr dh{};
        if (!link.recv_payload(&dh, sizeof(dh), &rerr)) break;
        const uint64_t vec_b = static_cast<uint64_t>(std::max(0, dh.R)) * sizeof(int32_t);
        if (dh.R <= 0 || hdr.payload_bytes != sizeof(dh) + 3ULL * vec_b) break;
        std::vector<int32_t> sls(static_cast<size_t>(dh.R));
        std::vector<int32_t> pids(static_cast<size_t>(dh.R));
        std::vector<int32_t> toks(static_cast<size_t>(dh.R));
        if (!link.recv_payload(sls.data(), vec_b, &rerr)) break;
        if (!link.recv_payload(pids.data(), vec_b, &rerr)) break;
        if (!link.recv_payload(toks.data(), vec_b, &rerr)) break;

        M5PpHeadStreamsRespHdr rh{};
        std::string derr;
        tx_buf.clear();
        bool out_f16 = true;
        try {
          if (!cached_engine || !cached_is_head) fail("m5-pp-worker: PpHeadDecodeReq requires head assignment");
          cached_engine->pp_head_decode_batch(sls, pids, toks, tx_buf, out_f16);
          ++sess_decodes;
          rh.status = 0;
          rh.R = dh.R;
          rh.flags = out_f16 ? kM5PpFlagFp16 : 0u;
          rh.streams_bytes = static_cast<uint32_t>(tx_buf.size());
        } catch (const std::exception& e) {
          rh.status = -1;
          derr = e.what();
          rh.err_bytes = static_cast<uint32_t>(derr.size());
          std::fprintf(stderr, "[m5-pp-worker] PpHeadDecodeReq failed: %s\n", derr.c_str());
          std::fflush(stderr);
        }
        if (rh.status == 0) {
          const void* ptrs[2] = {&rh, tx_buf.data()};
          const uint64_t lens[2] = {sizeof(rh), tx_buf.size()};
          if (!link.send_frame_iov(M5RaMsgType::PpHeadDecodeResp, ptrs, lens, 2, &rerr)) break;
        } else {
          const void* ptrs[2] = {&rh, derr.data()};
          const uint64_t lens[2] = {sizeof(rh), derr.size()};
          if (!link.send_frame_iov(M5RaMsgType::PpHeadDecodeResp, ptrs, lens, derr.empty() ? 1 : 2, &rerr)) break;
        }
        continue;
      }

      if (mt == M5RaMsgType::PpHeadVerifyReq) {
        if (hdr.payload_bytes < sizeof(M5PpHeadVerifyReqHdr)) break;
        M5PpHeadVerifyReqHdr vh{};
        if (!link.recv_payload(&vh, sizeof(vh), &rerr)) break;
        if (hdr.payload_bytes != sizeof(vh) + vh.payload_bytes) break;
        if (rx_buf.size() < vh.payload_bytes) rx_buf.resize(vh.payload_bytes);
        if (vh.payload_bytes > 0 && !link.recv_payload(rx_buf.data(), vh.payload_bytes, &rerr)) break;

        M5PpHeadStreamsRespHdr rh{};
        std::string derr;
        tx_buf.clear();
        bool out_f16 = true;
        try {
          if (!cached_engine || !cached_is_head) fail("m5-pp-worker: PpHeadVerifyReq requires head assignment");
          if (vh.R <= 0 || vh.n_chains <= 0 || vh.n_prev_commits < 0 || vh.n_prev_commits > 1024) {
            fail("m5-pp-worker: invalid PpHeadVerifyReq R={} n_ch={} n_pc={}", vh.R, vh.n_chains, vh.n_prev_commits);
          }
          size_t off = 0;
          if (vh.n_prev_commits > 0) {
            std::vector<ChainCommitIn> prev_c(static_cast<size_t>(vh.n_prev_commits));
            for (int i = 0; i < vh.n_prev_commits; ++i) {
              M5PpHeadCommitPair cp{};
              if (!read_pod(rx_buf.data(), vh.payload_bytes, off, &cp)) {
                fail("m5-pp-worker: truncated PpHeadCommitPair");
              }
              prev_c[static_cast<size_t>(i)].slot = cp.slot;
              prev_c[static_cast<size_t>(i)].n_accept_total = cp.n_accept_total;
            }
            cached_engine->pp_head_commit_chains(prev_c);
          }
          std::vector<int32_t> ch_slots(static_cast<size_t>(vh.n_chains));
          std::vector<int32_t> ch_offs(static_cast<size_t>(vh.n_chains));
          std::vector<int32_t> ch_lens(static_cast<size_t>(vh.n_chains));
          std::vector<int32_t> toks(static_cast<size_t>(vh.R));
          std::vector<int32_t> pids(static_cast<size_t>(vh.R));
          if (!read_bytes(rx_buf.data(), vh.payload_bytes, off, ch_slots.data(), ch_slots.size() * sizeof(int32_t)) ||
              !read_bytes(rx_buf.data(), vh.payload_bytes, off, ch_offs.data(), ch_offs.size() * sizeof(int32_t)) ||
              !read_bytes(rx_buf.data(), vh.payload_bytes, off, ch_lens.data(), ch_lens.size() * sizeof(int32_t)) ||
              !read_bytes(rx_buf.data(), vh.payload_bytes, off, toks.data(), toks.size() * sizeof(int32_t)) ||
              !read_bytes(rx_buf.data(), vh.payload_bytes, off, pids.data(), pids.size() * sizeof(int32_t))) {
            fail("m5-pp-worker: truncated PpHeadVerifyReq arrays");
          }
          cached_engine->pp_head_verify_chains(toks, pids, ch_slots, ch_offs, ch_lens, tx_buf, out_f16);
          ++sess_decodes;
          rh.status = 0;
          rh.R = vh.R;
          rh.flags = out_f16 ? kM5PpFlagFp16 : 0u;
          rh.streams_bytes = static_cast<uint32_t>(tx_buf.size());
        } catch (const std::exception& e) {
          rh.status = -1;
          derr = e.what();
          rh.err_bytes = static_cast<uint32_t>(derr.size());
          std::fprintf(stderr, "[m5-pp-worker] PpHeadVerifyReq failed: %s\n", derr.c_str());
          std::fflush(stderr);
        }
        if (rh.status == 0) {
          const void* ptrs[2] = {&rh, tx_buf.data()};
          const uint64_t lens[2] = {sizeof(rh), tx_buf.size()};
          if (!link.send_frame_iov(M5RaMsgType::PpHeadVerifyResp, ptrs, lens, 2, &rerr)) break;
        } else {
          const void* ptrs[2] = {&rh, derr.data()};
          const uint64_t lens[2] = {sizeof(rh), derr.size()};
          if (!link.send_frame_iov(M5RaMsgType::PpHeadVerifyResp, ptrs, lens, derr.empty() ? 1 : 2, &rerr)) break;
        }
        continue;
      }

      std::fprintf(stderr, "[m5-pp-worker] Unknown message type %u; closing client session\n", hdr.type);
      std::fflush(stderr);
      break;
    }

    // Cleanup any unclosed slots on client disconnect so cached engine stays clean for next client
    if (cached_engine && !sess_open_slots.empty()) {
      for (int sl : sess_open_slots) {
        try { cached_engine->pp_tail_close_slot(sl); } catch (...) {}
      }
      sess_open_slots.clear();
    }
    link.close_client();
    if (cfg.once) exit_worker = true;
  }

  cached_engine.reset();
  link.close();
  return true;
}

}  // namespace vx::mistral5::vtq_mod
