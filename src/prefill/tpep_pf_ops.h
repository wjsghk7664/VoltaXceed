#pragma once
// Separate fast-compiling CUDA TU declarations for 4x V100 NVLink TP+EP S4 prefill:
// - Q8S (16B-aligned Split-Q8_0) Volta TC GEMM for Patch 15e HC down/up
// - TP-4 GDN WY 32-row chunked TC recurrence (<4, 12, 2560>)
// - TP-4 QSA Tensor-Core G=6 attention (opt-in/tunable)
// - EP-filtered MoE routing plan + dynamic-row silu_mul / prep_x
// - NVLink P2P AllReduce + fused HC inject / MoE combine + vocab-sharded logits gather
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>

#include "core/kv_mode.h"
#include "exec/window.h"
#include "kern/kcommon.cuh"
#include "kern/pf_gemm.cuh"
#include "kern/pf_ops.cuh"
#include "prefill/pf_hyper_f16s_wire.h"

namespace vx::gpu {

static constexpr int kPfTpMaxWorld = 8;
static constexpr int kPfTpFlagStride64 = 16;  // 128 B cache-line separated uint64_t flags

struct PfTpEpView {
  int rank = 0;
  int world = 1;
  int host_mode = 0;  // 0 = direct NVLink P2P, 1 = mapped pinned host fallback
  int H = 0;
  int HC = 0;
  int ar_cap_rows = 0;
  int tp_head_off = 0;
  int tp_head_nrows = 0;
  int vocab_full = 0;
  float* peer_ybuf[kPfTpMaxWorld][2];   // [rank][slot]: [ar_cap_rows * H] floats
  float* peer_rbuf[kPfTpMaxWorld][2];   // [rank][slot]: [ar_cap_rows * (H / world)] floats (RS-AG & SP route pack)
  float* peer_hyper[kPfTpMaxWorld];     // [rank]: [C * HC * H] floats (SP end-of-pass hyper AllGather)
  uint64_t* peer_flag[kPfTpMaxWorld];   // [rank]: [4][world][kPfTpFlagStride64] uint64_t
  unsigned long long* local_timeout = nullptr;  // [1] sticky timeout indicator
  volatile uint32_t* abort_flag = nullptr;      // zero-copy mapped pinned host abort flag (nonzero = fast-abort peer barriers)
  float* term_logits = nullptr;         // terminal rank: [logit_rows * vocab_full]
  uint64_t* term_logits_flag = nullptr; // terminal rank: [2][world][kPfTpFlagStride64]
  // Copy-Engine DMA + 4-rank parallel host AVX2/F16C staging (host_mode != 0)
  void (*host_barrier_fn)(void*) = nullptr;
  void* host_barrier_ctx = nullptr;
  float* local_ybuf[2] = {nullptr, nullptr};     // rank's own VRAM ybuf_ar[0..1]
  float* local_rbuf[2] = {nullptr, nullptr};     // rank's own VRAM rbuf_ar[0..1]
  float* host_red_buf[2] = {nullptr, nullptr};   // shared pinned host [ar_cap_rows * H]
  int32_t* host_meta_ch[2] = {nullptr, nullptr}; // shared pinned host [ar_cap_rows * k_cap]
  float* host_meta_wt[2] = {nullptr, nullptr};   // shared pinned host [ar_cap_rows * k_cap]
  float* host_meta_sg[2] = {nullptr, nullptr};   // shared pinned host [ar_cap_rows]
};

__host__ __device__ __forceinline__ void pf_tpep_sp_range(int rank, int world, int n, int& r_lo, int& n_loc) {
  const int base = n / world, rem = n % world;
  r_lo = rank * base + (rank < rem ? rank : rem);
  n_loc = base + (rank < rem ? 1 : 0);
}

void pf_tpep_init_kernel_attrs(int optin_smem);
bool pf_tpep_sp_enabled();
bool pf_tpep_fp16_wire_enabled(bool hilo);
bool pf_tpep_host_int8_wire_enabled(int H, bool hilo, bool repro_or_exact);

void pf_pack_hyper_f16s(const float* src, void* dst, int rows, int hch, cudaStream_t s);
void pf_unpack_hyper_f16s(const void* src, float* dst, int rows, int hch, cudaStream_t s);
bool pf_tpep_cublas_api_ok();
bool pf_tpep_cublas_fmt_supported(uint32_t type);
bool pf_tpep_can_skip_prep_dense(int dev, bool hilo, int n_tok, int K, size_t max_w_elems,
                                 bool all_supported, cudaStream_t s);
bool pf_tpep_can_skip_f32_act(int dev, int n_tok, int K, size_t max_w_elems, cudaStream_t s);
void pf_tpep_rebind_normed_f16(int dev, const float* normed, int HCH, int n_tok, cudaStream_t s);
void pf_tpep_cublas_set_active(int dev, bool active);
void pf_tpep_cublas_invalidate_x(int dev);
void pf_tpep_cublas_clear_wcache(int dev, cudaStream_t dying_stream = nullptr);
void pf_tpep_clear_moe_ntiles(int dev);
bool pf_tpep_is_t64_ntiles(const int32_t* n_tiles);
void pf_tpep_prof_set_dev(int dev);
void pf_tpep_shared_device_enter(int dev);
void pf_tpep_shared_device_leave(int dev);
void pf_tpep_live_prefiller_enter(int dev);
void pf_tpep_live_prefiller_leave(int dev);
bool pf_tpep_device_shared(int dev);

// Patch 15e 16B-aligned Split-Q8_0 (Q8S) Volta TC GEMM (bit-identical to pf_gemm_kernel<T_Q8_0>)
void pf_launch_hc_q8s(const kern::PfGemmArgs& a, bool is_up, dim3 grid, cudaStream_t s);
// FP16-output cuBLAS fast path for hc.up (writes __half[n * HCH] directly = half write BW + FP16 TC epilogue)
bool pf_hc_up_q8s_f16_out(int dev, const kern::PfGemmArgs& a, __half* y_f16, cudaStream_t s);
// FP16-output cuBLAS fast path for SP attention output projection (w.out / w.o -> FP16 NVLink wire directly)
bool pf_dense_gemm_f16_out(int dev, uint32_t type, bool dense_q8s, const kern::PfGemmArgs& a, __half* y_f16,
                           cudaStream_t s);

// Fused exact-FP32-weight x cached-FP16-x_hi pair (e.g. GDN alpha + beta reading x_hi once).
bool pf_tpep_f32_pair_f16x(int dev, const uint8_t* w1, int64_t rb1, const uint8_t* w2, int64_t rb2,
                           const float* raw_x, int64_t raw_ldx, int n_tok, int M, int K,
                           float* y1, int64_t ldy1, float* y2, int64_t ldy2, cudaStream_t s);

// TP-4 / 1x / PP Volta GDN 2-stage column-decoupled parallel WY recurrence (m8n8k4, CH=64 & CH=32) + fused state backup
bool pf_try_launch_gdn_volta_wy2(int dev, int cc_major, int cc_minor, int ng, cudaStream_t s,
                                 const kern::PfGroup* groups, const int32_t* host_group_n, int max_group_rows,
                                 const exec::RequestSlot* slots, kern::Pools p, int gl,
                                 const float* conv_out, const float* a_in, const float* b_in,
                                 const float* A, const float* dt_bias, kern::Dims d, float* o_out,
                                 int gch_min, unsigned* flag,
                                 void* ext0 = nullptr, size_t ext0_bytes = 0,
                                 void* ext1 = nullptr, size_t ext1_bytes = 0,
                                 float* gdn_state_bak = nullptr, bool allow_ch64 = true);
void pf_launch_gdn_gch_tpep(bool use_gch6, dim3 grid, cudaStream_t s,
                            const kern::PfGroup* groups, const exec::RequestSlot* slots, kern::Pools p, int gl,
                            const float* conv_out, const float* a_in, const float* b_in,
                            const float* A, const float* dt_bias, kern::Dims d, float* o_out,
                            int gch_min, unsigned* flag);

// Volta multi-query-row GQA causal FlashAttention-2 for dense-causal prefixes (pos < 2048, skips QSA select)
bool pf_try_launch_fa2_dense_volta(int dev, int cc_major, int cc_minor, int n_rows, cudaStream_t s,
                                   const exec::Row* rows, const exec::RequestSlot* slots,
                                   kern::Pools p, int ql, const float* q, const float* qg,
                                   kern::Dims d, float* att, bool hilo);

// Wave 2 (Pillar 5A): Block-coherent multi-row (Br=16) lossless sparse QSA FlashAttention-2 for pos >= 2048
bool pf_try_launch_fa2_sparse_volta(int dev, int cc_major, int cc_minor, int n_rows, cudaStream_t s,
                                    const exec::Row* rows, const exec::RequestSlot* slots,
                                    kern::Pools p, int ql, const float* q, const float* qg,
                                    const int32_t* sel, const int32_t* n_sel, int sel_stride,
                                    kern::Dims d, float* att, bool hilo);

// Compact Volta QSA Tensor Core attention for G in {4, 6, 8, 12} (hd = 256)
bool pf_tpep_qsa_attn_tc_g12_supported(vx::KvMode kv_mode, int cc_major, int optin_smem);
void pf_launch_qsa_attn_tc_g12(dim3 grid, cudaStream_t s, const exec::WindowHeader* hdr, const exec::Row* rows,
                               const exec::RequestSlot* slots, kern::Pools p, int ql, const float* q, const float* qg,
                               const int32_t* sel, const int32_t* n_sel, int sel_stride, kern::Dims d, float* att,
                               bool hilo = true);
bool pf_tpep_qsa_attn_tc_g8_supported(vx::KvMode kv_mode, int cc_major, int optin_smem);
void pf_launch_qsa_attn_tc_g8(dim3 grid, cudaStream_t s, const exec::WindowHeader* hdr, const exec::Row* rows,
                              const exec::RequestSlot* slots, kern::Pools p, int ql, const float* q, const float* qg,
                              const int32_t* sel, const int32_t* n_sel, int sel_stride, kern::Dims d, float* att,
                              bool hilo = true);
bool pf_tpep_qsa_attn_tc_g6_supported(vx::KvMode kv_mode, int cc_major, int optin_smem);
void pf_launch_qsa_attn_tc_g6(dim3 grid, cudaStream_t s, const exec::WindowHeader* hdr, const exec::Row* rows,
                              const exec::RequestSlot* slots, kern::Pools p, int ql, const float* q, const float* qg,
                              const int32_t* sel, const int32_t* n_sel, int sel_stride, kern::Dims d, float* att,
                              bool hilo = true);
bool pf_tpep_qsa_attn_tc_g4_supported(vx::KvMode kv_mode, int cc_major, int optin_smem);
void pf_launch_qsa_attn_tc_g4(dim3 grid, cudaStream_t s, const exec::WindowHeader* hdr, const exec::Row* rows,
                              const exec::RequestSlot* slots, kern::Pools p, int ql, const float* q, const float* qg,
                              const int32_t* sel, const int32_t* n_sel, int sel_stride, kern::Dims d, float* att,
                              bool hilo = true);

// EP-filtered MoE hist + plan + scatter for local slice [ep_lo, ep_hi)
void pf_tpep_moe_plan(const int32_t* chosen, int cells, int ep_lo, int ep_hi, const uint64_t* eptr,
                      int32_t* cnt, int32_t* off, int32_t* fill, kern::PfTile* tiles, int32_t* n_tiles,
                      unsigned long long* route, unsigned int* flags, int32_t* order, cudaStream_t s,
                      bool allow_t64 = true, int pad_align = 8);

// Fused gate_exps + up_exps + silu_mul writing directly to hbuf (implemented in engine_pf_gemm.cu)
bool pf_tpep_launch_moe_gu_silu(uint32_t type, const kern::PfGemmArgs& a, int64_t slab_gu, float* hbuf,
                                dim3 grid, cudaStream_t s);

// Volta/sm_70+ cuBLAS Batched FP16 Tensor Core Routed MoE prefill fast path (FITQ, VTQ, and canonical GGML):
// Dequantizes active experts once (canonical GGML, FITQ-SP, or VTQ-QP), runs 4-stream LPT cublasGemmBatchedEx
// for stacked [gate;up] & down, and combines directly with zero 64-bit atomics (single-GPU & TP-EP).
// Borrows idle activation scratch from PfWorkspace so zero duplicate activation VRAM is allocated.
struct PfFitqCublasExtWs {
  __half* x_and_y_f16 = nullptr;  // borrowed PG.h (>= npos * H __halfs)
  size_t x_and_y_cap = 0;
  __half* gu_f16 = nullptr;       // borrowed gbuf+ubuf (>= npos * 2 * ff __halfs)
  size_t gu_cap = 0;
  __half* h_f16 = nullptr;        // borrowed PB.h (>= npos * ff __halfs)
  size_t h_cap = 0;
  int32_t* inv_pos = nullptr;     // borrowed PG.sum (>= cells int32_ts)
  size_t inv_cap = 0;
};

struct PfTpEpPrewarmParams {
  int dev = 0;
  int cc_major = 0;
  cudaStream_t stream = nullptr;
  bool allow_cublas = true;
  bool hilo = false;
  size_t max_w_elems = 0;
  size_t max_small_w_elems = 0;
  size_t max_x_elems = 0;
  bool fitq_moe_possible = false;
  int moe_n_local = 0;
  int moe_H = 0;
  int moe_ff = 0;
  int moe_npos = 0;
  int moe_cells = 0;
  PfFitqCublasExtWs fitq_ext_ws{};
  int max_tiles = 0;
  bool allow_wcache_prealloc = true;
  size_t est_wcache_bytes = 0;
};

void pf_tpep_cublas_prewarm(const PfTpEpPrewarmParams& params);

bool pf_fitq_cublas_moe_available(int dev, int cc_major, uint32_t t_gu, uint32_t t_down,
                                  int n_f, int n_local, int H, int ff, int k_keep, int npos,
                                  const PfFitqCublasExtWs* ext_ws = nullptr, cudaStream_t s = nullptr,
                                  bool lane_from_canon = false);
bool pf_fitq_cublas_moe_run(int dev, uint32_t t_gu, uint32_t t_down,
                            const float* raw_x, int64_t raw_ldx,
                            const int32_t* fill_cnt, const int32_t* off, const int32_t* order,
                            const int32_t* n_tiles,
                            const uint64_t* eptr, int ep_lo, int64_t slab_gu, int64_t gu_row, int64_t down_row,
                            int n_f, int n_local, int H, int ff, int k_keep, int npos,
                            unsigned int* d_flags, cudaStream_t s,
                            bool fitq_sp_gu = false, bool fitq_sp_dn = false,
                            const PfFitqCublasExtWs* ext_ws = nullptr,
                            int pad_align = 8,
                            const std::atomic<bool>* abort_flag = nullptr,
                            bool lane_from_canon = false);
void pf_fitq_cublas_combine(int dev, const exec::WindowHeader* hdr, int n_f, int k_keep,
                            const float* wts, const float* sg, const float* shared,
                            const float* inj, kern::Dims d, float* hyper, cudaStream_t s);
void pf_fitq_cublas_combine_hc_norm(int dev, const exec::WindowHeader* hdr, int n_f, int k_keep,
                                    const float* wts, const float* sg, const float* shared,
                                    const float* inj, const float* next_nw, kern::Dims d,
                                    float* hyper, float* normed, bool want_xhi, bool normed_as_f16,
                                    cudaStream_t s);
void pf_fitq_cublas_to_yfx(int dev, int n_f, int k_keep, const float* wts, int H,
                           unsigned long long* yfx, cudaStream_t s);

// Vectorized float4/FP16 prefill glue kernels + zero-copy cuBLAS x_hi cache (--opt-in pf_hi)
void pf_hc_norm_f16_fused(int dev, const exec::WindowHeader* hdr, const float* hyper, const float* w,
                          kern::Dims d, int n, float* normed, bool want_xhi, cudaStream_t s,
                          bool normed_as_f16 = false);
void pf_inject_hc_norm_f16_fused(int dev, const exec::WindowHeader* hdr, const float* y, const float* inj,
                                 const float* w, kern::Dims d, int n, float* hyper, float* normed,
                                 bool want_xhi, cudaStream_t s, bool normed_as_f16 = false);
void pf_hc_mix_f16_fused(int dev, const exec::WindowHeader* hdr, const float* mw, const float* normed,
                         kern::Dims d, int n, float* mixed, bool want_xhi, cudaStream_t s,
                         bool io_f16 = false);
void pf_gdn_out_norm_f16_fused(int dev, const exec::WindowHeader* hdr, const float* o, const float* z,
                               const float* w, kern::Dims d, int n, float* ob2, bool want_xhi, cudaStream_t s,
                               bool skip_f32 = false);
void pf_silu_mul_f16_fused(int dev, const exec::WindowHeader* hdr, const float* g, const float* u,
                           int fs, int n, float* hs, bool want_xhi, cudaStream_t s,
                           bool skip_f32 = false);
void pf_inject_v4_fused(const exec::WindowHeader* hdr, const float* y, const float* inj,
                        kern::Dims d, int n, float* hyper, cudaStream_t s);

// Dynamic-row SiLU*mul (supports in-place h == g) and dynamic-row prep_x gated on n_tiles[1]
void pf_tpep_silu_mul_dyn(const float* g, const float* u, int ff, float* h, int max_npos,
                          const int32_t* n_tiles, const int32_t* order, cudaStream_t s);
void pf_tpep_prep_x_dyn(const float* x, int K, int max_npos, const int32_t* n_tiles, const int32_t* order,
                        __half* xh, __half* xl, float* xs, float* xsum, cudaStream_t s);

// Sequence-Parallel HC mix + NVLink/Host-PCIe AllGather / ReduceScatter+Inject / End-of-pass Hyper AllGather
void pf_tpep_hc_mix_sp(const float* mw, const float* normed, kern::Dims d, int n_loc,
                       float* wire_out, float* fp32_loc_out, bool hilo, cudaStream_t s,
                       bool host_int8 = false, bool io_f16 = false);
void pf_tpep_ag_mixed(const PfTpEpView& view, int slot, uint64_t seq, int n, float* mixed,
                      bool hilo, cudaStream_t s, bool repro_or_exact = false);
void pf_tpep_ag_ffn(const PfTpEpView& view, int slot, uint64_t seq, int n, int k_keep, float* mixed,
                    int32_t* chosen, float* wts, float* sg, bool hilo, cudaStream_t s,
                    bool repro_or_exact = false);
void pf_tpep_rs_inject(const PfTpEpView& view, int slot, uint64_t seq, int n, const float* inj_loc,
                       float* hy, bool hilo, cudaStream_t s, bool repro_or_exact = false);
void pf_tpep_moe_combine_rs_inject(const PfTpEpView& view, int slot, uint64_t seq, int n,
                                   unsigned long long* yfx, const float* sg, const float* shared,
                                   int sh_sharded, const float* inj_loc, float* hy, bool hilo, cudaStream_t s,
                                   bool repro_or_exact = false);
void pf_tpep_fitq_cublas_combine_rs_inject(int dev, const PfTpEpView& view, int slot, uint64_t seq, int n, int k_keep,
                                           const float* wts, const float* sg, const float* shared,
                                           int sh_sharded, const float* inj_loc, float* hy, bool hilo, cudaStream_t s,
                                           bool repro_or_exact = false);
void pf_tpep_pack_ybuf(const float* src, float* dst, int H, int n, bool fp16_wire, cudaStream_t s,
                       bool int8_wire = false);
void pf_tpep_allgather_hyper(const PfTpEpView& view, uint64_t seq0, int r0, int n, float* hyper_base,
                             cudaStream_t s, bool hilo = true);

// Non-SP NVLink P2P AllReduce + fused HC inject (fallback for tiny n < 16 or term_dead)
void pf_tpep_allreduce_inject(const PfTpEpView& view, int slot, uint64_t seq, int n,
                              const float* inj, float* hyper, cudaStream_t s);
void pf_tpep_moe_combine_allreduce_inject(const PfTpEpView& view, int slot, uint64_t seq, int n,
                                          unsigned long long* yfx, const float* sg, const float* shared,
                                          int sh_sharded, const float* inj, float* hyper, cudaStream_t s);
void pf_tpep_fitq_cublas_combine_allreduce_inject(int dev, const PfTpEpView& view, int slot, uint64_t seq, int n,
                                                  int k_keep, const float* wts, const float* sg, const float* shared,
                                                  int sh_sharded, const float* inj, float* hyper, cudaStream_t s);

// Vocab-sharded head logits gather to terminal rank (rank == world - 1)
void pf_tpep_gather_logits(const PfTpEpView& view, int lslot, uint64_t seq, int n,
                           float* logits_local, cudaStream_t s);

}  // namespace vx::gpu
