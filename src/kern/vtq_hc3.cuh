#pragma once
#include "kern/vtq_common.cuh"

namespace vx::kern::vtq_k {

// ============================================================================================================
// 3. HC3 Volta Native Routed-Expert Kernels:
//    - Activation prep: vtq_hc3_quant_x_kernel / vtq_hc3_swiglu_entries_kernel / vtq_hc3_hbuf_entries_kernel
//    - Pre-Swizzled Quadpair (QP) Kernels (GRP_NC_MAX = 8!):
//        * nc == 1: 8-row simultaneous coalesced dp4a + 2 xor-shuffles (ZERO 0x6000 unpack overhead!)
//        * nc >= 2: Volta HMMA mma.sync.aligned.m8n8k4 (125 TFLOPS, 8 rows x up to 8 tokens in 1 weight pass!)
// ============================================================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
// Native Turing sm_75+ 261 TOPS IMMA.8816 helper for vtq_hc3:
// Converts decoded u8[0..255] mw[8] (in qp-lane order) -> signed s8 (mw ^ 0x80808080) and executes
// 8 native mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 instructions against X[g, 0..127] (int8)!
// Outputs accumulated dot into (acc0 = [g, 2*t], acc1 = [g, 2*t+1]), ZERO quadpair reduce!
__device__ __forceinline__ void vtq_hc3_imma8816_block(
    const uint32_t (&mw)[8], float d_row_j,
    const int32_t* x_q_row, float xsc_g,
    int lane, float& acc0, float& acc1) {
  const int g = lane >> 2;
  const int t = lane & 3;
  const int src_d = (g & 3) + 16 * (g >> 2);
  const float d_g = 0.5f * __shfl_sync(0xFFFFFFFFu, d_row_j, src_d);
  const float sx0 = __shfl_sync(0xFFFFFFFFu, xsc_g, (2 * t) * 4);
  const float sx1 = __shfl_sync(0xFFFFFFFFu, xsc_g, (2 * t + 1) * 4);

  int32_t c0 = 0, c1 = 0;
#pragma unroll
  for (int q_src = 0; q_src < 4; ++q_src) {
    const int src_w = src_d + 4 * q_src;
    const uint32_t m0 = __shfl_sync(0xFFFFFFFFu, mw[0], src_w);
    const uint32_t m1 = __shfl_sync(0xFFFFFFFFu, mw[1], src_w);
    const uint32_t m2 = __shfl_sync(0xFFFFFFFFu, mw[2], src_w);
    const uint32_t m3 = __shfl_sync(0xFFFFFFFFu, mw[3], src_w);
    const uint32_t a0 = ((t == 0) ? m0 : (t == 1) ? m1 : (t == 2) ? m2 : m3) ^ 0x80808080u;
    const uint32_t b0 = x_q_row ? static_cast<uint32_t>(__ldg(x_q_row + q_src * 8 + t)) : 0u;
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(c0), "+r"(c1) : "r"(a0), "r"(b0));

    const uint32_t m4 = __shfl_sync(0xFFFFFFFFu, mw[4], src_w);
    const uint32_t m5 = __shfl_sync(0xFFFFFFFFu, mw[5], src_w);
    const uint32_t m6 = __shfl_sync(0xFFFFFFFFu, mw[6], src_w);
    const uint32_t m7 = __shfl_sync(0xFFFFFFFFu, mw[7], src_w);
    const uint32_t a1 = ((t == 0) ? m4 : (t == 1) ? m5 : (t == 2) ? m6 : m7) ^ 0x80808080u;
    const uint32_t b1 = x_q_row ? static_cast<uint32_t>(__ldg(x_q_row + q_src * 8 + 4 + t)) : 0u;
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(c0), "+r"(c1) : "r"(a1), "r"(b1));
  }
  acc0 = fmaf(d_g * sx0, static_cast<float>(c0), acc0);
  acc1 = fmaf(d_g * sx1, static_cast<float>(c1), acc1);
}

__device__ __forceinline__ void vtq_hc3_imma8816_block_smem(
    const uint32_t (&mw)[8], float d_row_j,
    const int32_t* x_q_sm, float xsc_g,
    int lane, float& acc0, float& acc1) {
  const int g = lane >> 2;
  const int t = lane & 3;
  const int src_d = (g & 3) + 16 * (g >> 2);
  const float d_g = 0.5f * __shfl_sync(0xFFFFFFFFu, d_row_j, src_d);
  const float sx0 = __shfl_sync(0xFFFFFFFFu, xsc_g, (2 * t) * 4);
  const float sx1 = __shfl_sync(0xFFFFFFFFu, xsc_g, (2 * t + 1) * 4);

  int32_t c0 = 0, c1 = 0;
#pragma unroll
  for (int q_src = 0; q_src < 4; ++q_src) {
    const int src_w = src_d + 4 * q_src;
    const uint32_t m0 = __shfl_sync(0xFFFFFFFFu, mw[0], src_w);
    const uint32_t m1 = __shfl_sync(0xFFFFFFFFu, mw[1], src_w);
    const uint32_t m2 = __shfl_sync(0xFFFFFFFFu, mw[2], src_w);
    const uint32_t m3 = __shfl_sync(0xFFFFFFFFu, mw[3], src_w);
    const uint32_t a0 = ((t == 0) ? m0 : (t == 1) ? m1 : (t == 2) ? m2 : m3) ^ 0x80808080u;
    const uint32_t b0 = x_q_sm ? static_cast<uint32_t>(x_q_sm[q_src * 8 + t]) : 0u;
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(c0), "+r"(c1) : "r"(a0), "r"(b0));

    const uint32_t m4 = __shfl_sync(0xFFFFFFFFu, mw[4], src_w);
    const uint32_t m5 = __shfl_sync(0xFFFFFFFFu, mw[5], src_w);
    const uint32_t m6 = __shfl_sync(0xFFFFFFFFu, mw[6], src_w);
    const uint32_t m7 = __shfl_sync(0xFFFFFFFFu, mw[7], src_w);
    const uint32_t a1 = ((t == 0) ? m4 : (t == 1) ? m5 : (t == 2) ? m6 : m7) ^ 0x80808080u;
    const uint32_t b1 = x_q_sm ? static_cast<uint32_t>(x_q_sm[q_src * 8 + 4 + t]) : 0u;
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(c0), "+r"(c1) : "r"(a1), "r"(b1));
  }
  acc0 = fmaf(d_g * sx0, static_cast<float>(c0), acc0);
  acc1 = fmaf(d_g * sx1, static_cast<float>(c1), acc1);
}
#endif

[[maybe_unused]] static __global__ void __launch_bounds__(256)
vtq_hc3_quant_x_kernel(const exec::WindowHeader* hdr, const float* x, int H, int max_rows, VtqAct128* dst) {
  const int n_rows = min(hdr->n_rows, max_rows);
  const int nb = H >> 7;
  const int idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (idx >= n_rows * nb) return;
  const int r = idx / nb;
  const int b = idx - r * nb;
  const int lane = threadIdx.x & 31;
  const float4 xv = __ldg(reinterpret_cast<const float4*>(
      x + static_cast<int64_t>(r) * H + static_cast<int64_t>(b) * 128 + lane * 4));
  quant_vtq_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, dst + idx);
}

[[maybe_unused]] static __global__ void __launch_bounds__(256)
vtq_hc3_swiglu_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                              const int* __restrict__ grp_start, const int* __restrict__ n_groups_ptr,
                              int n_ff, VtqAct128* __restrict__ hq) {
  const int ng = *n_groups_ptr;
  if (ng <= 0) return;
  const int total_entries = grp_start[ng];
  const int nb = n_ff >> 7;
  const int idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (idx >= total_entries * nb) return;
  const int e = idx / nb;
  const int b = idx - e * nb;
  const int lane = threadIdx.x & 31;
  const int off = b * 128 + lane * 4;
  const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + static_cast<int64_t>(e) * n_ff + off));
  const float4 uv = __ldg(reinterpret_cast<const float4*>(up + static_cast<int64_t>(e) * n_ff + off));
  quant_vtq_act128_in_reg(silu_f(gv.x) * uv.x, silu_f(gv.y) * uv.y, silu_f(gv.z) * uv.z, silu_f(gv.w) * uv.w, lane,
                          hq + idx);
}

[[maybe_unused]] static __global__ void __launch_bounds__(256)
vtq_hc3_hbuf_entries_kernel(const float* __restrict__ hbuf, const int* __restrict__ grp_start,
                            const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                            int n_ff, VtqAct128* __restrict__ hq) {
  const int ng = *n_groups_ptr;
  if (ng <= 0) return;
  const int total_entries = grp_start[ng];
  const int e = static_cast<int>(blockIdx.x);
  if (e >= total_entries) return;
  const int nb = n_ff >> 7;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int cell = ent_dst[e];
  const float* hr = hbuf + static_cast<int64_t>(cell) * n_ff;
  VtqAct128* dst = hq + static_cast<int64_t>(e) * nb;
  for (int b = warp; b < nb; b += 8) {
    const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + b * 128 + lane * 4));
    quant_vtq_act128_in_reg(hv.x, hv.y, hv.z, hv.w, lane, dst + b);
  }
}

// Dedicated Low-Row (rows <= 2, Raw R=1..2) Split-K=4 + Fused Gate&Up (2x Act Reuse) Kernel (STACK:0, LDC:0):
template <int VTYPE>
__global__ void __launch_bounds__(256, 3)
vtq_hc3_gulop_sk4_r1_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                            const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
                            const VtqAct128* __restrict__ xq, int64_t up_off,
                            int n_ff, int n_embd, float* __restrict__ gate_out, float* __restrict__ up_out) {
  constexpr int TB = quant::vtq::Traits<VTYPE>::kTileBytes;
  __shared__ quant::vtq::VtqSmemLut<VTYPE> sm_lut;
  __shared__ float sm_red_g[2][2][3][8];
  __shared__ float sm_red_u[2][2][3][8];

  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;

  const int tid = threadIdx.x;
  quant::vtq::init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int q = quant::vtq::lane_quadpair(lane), j = quant::vtq::lane_row(lane);
  const int rg = warp >> 2, sk = warp & 3;
  const int nb = n_embd >> 7;
  const int64_t tile_row_b = static_cast<int64_t>(nb) * TB;
  const int m_tiles_one = n_ff >> 3;
  const int sk4_gu_tiles = (m_tiles_one + 1) >> 1;  // 2 teams/CTA -> 32 CTAs/expert (80-96 CTAs at R=1 = 100% 80-SM 1-wave!)
  const int stride = static_cast<int>(gridDim.x);
  int first_ct = static_cast<int>(blockIdx.x);

  for (int g = 0; g < n_groups; ++g) {
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    for (int ec = e0; ec < e1; ec += 2) {
      const int nc = min(2, e1 - ec);
      const VtqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;
      const VtqAct128* xq1 = (nc == 2) ? (xq + static_cast<int64_t>(ent_tok[ec + 1]) * nb) : nullptr;
      for (int ct = first_ct; ct < sk4_gu_tiles; ct += stride) {
        const int mt_loc = ct * 2 + rg;
        const bool valid = mt_loc < m_tiles_one;
        const int mt_c = valid ? mt_loc : (m_tiles_one - 1);
        const uint8_t* tg = base + static_cast<int64_t>(mt_c) * tile_row_b;
        const uint8_t* tu = tg + up_off;

        float g0 = 0.f, u0 = 0.f, g1 = 0.f, u1 = 0.f;
        for (int b = sk; b < nb; b += 4) {
          const VtqAct128* ax0 = xq0 + b;
          const int4 x00 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]) + 0);
          const int4 x01 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]) + 1);
          const int32_t sq0 = static_cast<int32_t>(__ldg(&ax0->sum_q[q])) << 7;
          const float sc0 = 0.5f * __ldg(&ax0->scale);

          int4 x10 = make_int4(0, 0, 0, 0), x11 = make_int4(0, 0, 0, 0);
          int32_t sq1 = 0;
          float sc1 = 0.f;
          if (nc == 2) {
            const VtqAct128* ax1 = xq1 + b;
            x10 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]) + 0);
            x11 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]) + 1);
            sq1 = static_cast<int32_t>(__ldg(&ax1->sum_q[q])) << 7;
            sc1 = 0.5f * __ldg(&ax1->scale);
          }

          // Gate super-tile:
          {
            float dg;
            uint32_t mw[8];
            quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tg + static_cast<int64_t>(b) * TB, lane, sm_lut, dg, mw);
            int32_t is0 = dp4a_u8s8(mw[0], x00.x, 0);
            is0 = dp4a_u8s8(mw[1], x00.y, is0); is0 = dp4a_u8s8(mw[2], x00.z, is0); is0 = dp4a_u8s8(mw[3], x00.w, is0);
            is0 = dp4a_u8s8(mw[4], x01.x, is0); is0 = dp4a_u8s8(mw[5], x01.y, is0); is0 = dp4a_u8s8(mw[6], x01.z, is0);
            is0 = dp4a_u8s8(mw[7], x01.w, is0);
            int32_t df0 = is0 - sq0;
            df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 4);
            df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 8);
            if (q == 0) g0 += static_cast<float>(df0) * (dg * sc0);
            if (nc == 2) {
              int32_t is1 = dp4a_u8s8(mw[0], x10.x, 0);
              is1 = dp4a_u8s8(mw[1], x10.y, is1); is1 = dp4a_u8s8(mw[2], x10.z, is1); is1 = dp4a_u8s8(mw[3], x10.w, is1);
              is1 = dp4a_u8s8(mw[4], x11.x, is1); is1 = dp4a_u8s8(mw[5], x11.y, is1); is1 = dp4a_u8s8(mw[6], x11.z, is1);
              is1 = dp4a_u8s8(mw[7], x11.w, is1);
              int32_t df1 = is1 - sq1;
              df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 4);
              df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 8);
              if (q == 0) g1 += static_cast<float>(df1) * (dg * sc1);
            }
          }
          // Up super-tile (reusing x00, x01, x10, x11 in registers!):
          {
            float du;
            uint32_t mw[8];
            quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tu + static_cast<int64_t>(b) * TB, lane, sm_lut, du, mw);
            int32_t is0 = dp4a_u8s8(mw[0], x00.x, 0);
            is0 = dp4a_u8s8(mw[1], x00.y, is0); is0 = dp4a_u8s8(mw[2], x00.z, is0); is0 = dp4a_u8s8(mw[3], x00.w, is0);
            is0 = dp4a_u8s8(mw[4], x01.x, is0); is0 = dp4a_u8s8(mw[5], x01.y, is0); is0 = dp4a_u8s8(mw[6], x01.z, is0);
            is0 = dp4a_u8s8(mw[7], x01.w, is0);
            int32_t df0 = is0 - sq0;
            df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 4);
            df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 8);
            if (q == 0) u0 += static_cast<float>(df0) * (du * sc0);
            if (nc == 2) {
              int32_t is1 = dp4a_u8s8(mw[0], x10.x, 0);
              is1 = dp4a_u8s8(mw[1], x10.y, is1); is1 = dp4a_u8s8(mw[2], x10.z, is1); is1 = dp4a_u8s8(mw[3], x10.w, is1);
              is1 = dp4a_u8s8(mw[4], x11.x, is1); is1 = dp4a_u8s8(mw[5], x11.y, is1); is1 = dp4a_u8s8(mw[6], x11.z, is1);
              is1 = dp4a_u8s8(mw[7], x11.w, is1);
              int32_t df1 = is1 - sq1;
              df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 4);
              df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 8);
              if (q == 0) u1 += static_cast<float>(df1) * (du * sc1);
            }
          }
        }
        if (sk > 0 && q == 0) {
          sm_red_g[rg][0][sk - 1][j] = g0;
          sm_red_u[rg][0][sk - 1][j] = u0;
          if (nc == 2) {
            sm_red_g[rg][1][sk - 1][j] = g1;
            sm_red_u[rg][1][sk - 1][j] = u1;
          }
        }
        __syncthreads();
        if (sk == 0 && valid && q == 0) {
          gate_out[static_cast<int64_t>(ec) * n_ff + mt_loc * 8 + j] =
              ((g0 + sm_red_g[rg][0][0][j]) + sm_red_g[rg][0][1][j]) + sm_red_g[rg][0][2][j];
          up_out[static_cast<int64_t>(ec) * n_ff + mt_loc * 8 + j] =
              ((u0 + sm_red_u[rg][0][0][j]) + sm_red_u[rg][0][1][j]) + sm_red_u[rg][0][2][j];
          if (nc == 2) {
            gate_out[static_cast<int64_t>(ec + 1) * n_ff + mt_loc * 8 + j] =
                ((g1 + sm_red_g[rg][1][0][j]) + sm_red_g[rg][1][1][j]) + sm_red_g[rg][1][2][j];
            up_out[static_cast<int64_t>(ec + 1) * n_ff + mt_loc * 8 + j] =
                ((u1 + sm_red_u[rg][1][0][j]) + sm_red_u[rg][1][1][j]) + sm_red_u[rg][1][2][j];
          }
        }
        __syncthreads();
      }
      first_ct -= sk4_gu_tiles;
      while (first_ct < 0) first_ct += stride;
    }
  }
}

// Grouped Gate+Up Pre-Swizzled Quadpair Kernel for rows >= 3 (100% Barrier-Free Inner Loop, STACK:0, LDC:0):
template <int VTYPE>
__global__ void __launch_bounds__(256, 3)
vtq_hc3_gulop_qp_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                        const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
                        const VtqAct128* __restrict__ xq, int64_t up_off,
                        int n_ff, int n_embd, float* __restrict__ gate_out, float* __restrict__ up_out) {
  constexpr int TB = quant::vtq::Traits<VTYPE>::kTileBytes;
  constexpr int kGrpNcMax = 8;

  __shared__ quant::vtq::VtqSmemLut<VTYPE> sm_lut;

  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;

  const int tid = threadIdx.x;
  quant::vtq::init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = quant::vtq::lane_quadpair(lane);
  const int j = quant::vtq::lane_row(lane);

  const int nb = n_embd >> 7;
  const int64_t tile_row_b = static_cast<int64_t>(nb) * TB;
  const int m_tiles_one = n_ff >> 3;
  const int total_m_tiles = 2 * m_tiles_one;
  const int stride = static_cast<int>(gridDim.x);

  int first_ct = static_cast<int>(blockIdx.x);
  const int cta_tiles = (total_m_tiles + 7) >> 3;  // 8 warps x 8 rows = 64 rows/CTA (barrier-free!)
  const int gu_tiles = (m_tiles_one + 7) >> 3;     // 8 warps x (8 gate + 8 up rows) = 2x activation reuse!

  for (int g = 0; g < n_groups; ++g) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);

    for (int ec = e0; ec < e1; ec += kGrpNcMax) {
      const int nc = min(kGrpNcMax, e1 - ec);

      if (nc <= 2) {
        // Barrier-free 8-warp Fused Gate&Up (2x Act Reuse + 2-token Weight Reuse dp4a, 0 __syncthreads!):
        const VtqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;
        const VtqAct128* xq1 = (nc == 2) ? (xq + static_cast<int64_t>(ent_tok[ec + 1]) * nb) : nullptr;
        for (int ct = first_ct; ct < gu_tiles; ct += stride) {
          const int mt_loc = ct * 8 + warp;
          const bool valid = mt_loc < m_tiles_one;
          const int mt_c = valid ? mt_loc : (m_tiles_one - 1);
          const uint8_t* tg = base + static_cast<int64_t>(mt_c) * tile_row_b;
          const uint8_t* tu = tg + up_off;

          float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
          for (int b = 0; b < nb; ++b) {
            const VtqAct128* ax0 = xq0 + b;
            const int4 x00 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]) + 0);
            const int4 x01 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]) + 1);
            const int32_t sq0 = static_cast<int32_t>(__ldg(&ax0->sum_q[q])) << 7;
            const float sc0 = 0.5f * __ldg(&ax0->scale);

            int4 x10 = make_int4(0, 0, 0, 0), x11 = make_int4(0, 0, 0, 0);
            int32_t sq1 = 0;
            float sc1 = 0.f;
            if (nc == 2) {
              const VtqAct128* ax1 = xq1 + b;
              x10 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]) + 0);
              x11 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]) + 1);
              sq1 = static_cast<int32_t>(__ldg(&ax1->sum_q[q])) << 7;
              sc1 = 0.5f * __ldg(&ax1->scale);
            }

            {
              float dg;
              uint32_t mw[8];
              quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tg + static_cast<int64_t>(b) * TB, lane, sm_lut, dg, mw);
              int32_t is0 = dp4a_u8s8(mw[0], x00.x, 0);
              is0 = dp4a_u8s8(mw[1], x00.y, is0); is0 = dp4a_u8s8(mw[2], x00.z, is0); is0 = dp4a_u8s8(mw[3], x00.w, is0);
              is0 = dp4a_u8s8(mw[4], x01.x, is0); is0 = dp4a_u8s8(mw[5], x01.y, is0); is0 = dp4a_u8s8(mw[6], x01.z, is0);
              is0 = dp4a_u8s8(mw[7], x01.w, is0);
              int32_t df0 = is0 - sq0;
              df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 4);
              df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 8);
              if (q == 0) g0 += static_cast<float>(df0) * (dg * sc0);
              if (nc == 2) {
                int32_t is1 = dp4a_u8s8(mw[0], x10.x, 0);
                is1 = dp4a_u8s8(mw[1], x10.y, is1); is1 = dp4a_u8s8(mw[2], x10.z, is1); is1 = dp4a_u8s8(mw[3], x10.w, is1);
                is1 = dp4a_u8s8(mw[4], x11.x, is1); is1 = dp4a_u8s8(mw[5], x11.y, is1); is1 = dp4a_u8s8(mw[6], x11.z, is1);
                is1 = dp4a_u8s8(mw[7], x11.w, is1);
                int32_t df1 = is1 - sq1;
                df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 4);
                df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 8);
                if (q == 0) g1 += static_cast<float>(df1) * (dg * sc1);
              }
            }
            {
              float du;
              uint32_t mw[8];
              quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tu + static_cast<int64_t>(b) * TB, lane, sm_lut, du, mw);
              int32_t is0 = dp4a_u8s8(mw[0], x00.x, 0);
              is0 = dp4a_u8s8(mw[1], x00.y, is0); is0 = dp4a_u8s8(mw[2], x00.z, is0); is0 = dp4a_u8s8(mw[3], x00.w, is0);
              is0 = dp4a_u8s8(mw[4], x01.x, is0); is0 = dp4a_u8s8(mw[5], x01.y, is0); is0 = dp4a_u8s8(mw[6], x01.z, is0);
              is0 = dp4a_u8s8(mw[7], x01.w, is0);
              int32_t df0 = is0 - sq0;
              df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 4);
              df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 8);
              if (q == 0) u0 += static_cast<float>(df0) * (du * sc0);
              if (nc == 2) {
                int32_t is1 = dp4a_u8s8(mw[0], x10.x, 0);
                is1 = dp4a_u8s8(mw[1], x10.y, is1); is1 = dp4a_u8s8(mw[2], x10.z, is1); is1 = dp4a_u8s8(mw[3], x10.w, is1);
                is1 = dp4a_u8s8(mw[4], x11.x, is1); is1 = dp4a_u8s8(mw[5], x11.y, is1); is1 = dp4a_u8s8(mw[6], x11.z, is1);
                is1 = dp4a_u8s8(mw[7], x11.w, is1);
                int32_t df1 = is1 - sq1;
                df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 4);
                df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 8);
                if (q == 0) u1 += static_cast<float>(df1) * (du * sc1);
              }
            }
          }
          if (valid && q == 0) {
            gate_out[static_cast<int64_t>(ec) * n_ff + mt_loc * 8 + j] = g0;
            up_out[static_cast<int64_t>(ec) * n_ff + mt_loc * 8 + j] = u0;
            if (nc == 2) {
              gate_out[static_cast<int64_t>(ec + 1) * n_ff + mt_loc * 8 + j] = g1;
              up_out[static_cast<int64_t>(ec + 1) * n_ff + mt_loc * 8 + j] = u1;
            }
          }
        }
        first_ct -= gu_tiles;
        while (first_ct < 0) first_ct += stride;
      } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        const int g = lane >> 2;
        const int t = lane & 3;
        const int tok_g = (g < nc) ? ent_tok[ec + g] : -1;
        for (int ct = first_ct; ct < cta_tiles; ct += stride) {
          const int mt = ct * 8 + warp;
          const bool valid = mt < total_m_tiles;
          const int mt_c = valid ? mt : (total_m_tiles - 1);
          const bool is_up = mt_c >= m_tiles_one;
          const int mt_loc = is_up ? (mt_c - m_tiles_one) : mt_c;
          const uint8_t* tbase = base + (is_up ? up_off : 0) + static_cast<int64_t>(mt_loc) * tile_row_b;

          float acc0 = 0.0f, acc1 = 0.0f;
          for (int b = 0; b < nb; ++b) {
            float d_row_j;
            uint32_t mw[8];
            quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tbase + static_cast<int64_t>(b) * TB, lane, sm_lut, d_row_j, mw);
            const VtqAct128* ax = (tok_g >= 0) ? (xq + static_cast<int64_t>(tok_g) * nb + b) : nullptr;
            const int32_t* x_q_row = ax ? &ax->qs[0][0] : nullptr;
            const float xsc_g = ax ? __ldg(&ax->scale) : 0.0f;
            vtq_hc3_imma8816_block(mw, d_row_j, x_q_row, xsc_g, lane, acc0, acc1);
          }
          if (valid) {
            float* dst = (is_up ? up_out : gate_out) + mt_loc * 8 + g;
            const int c0 = 2 * t;
            if (c0 + 0 < nc) dst[static_cast<int64_t>(ec + c0 + 0) * n_ff] = acc0;
            if (c0 + 1 < nc) dst[static_cast<int64_t>(ec + c0 + 1) * n_ff] = acc1;
          }
        }
#else
        // nc in 3..8: Volta HMMA mma.sync.aligned.m8n8k4 Tensor Core path (8 rows x up to 8 tokens in 1 pass!)
        const int tok_j = (j < nc) ? ent_tok[ec + j] : -1;
        for (int ct = first_ct; ct < cta_tiles; ct += stride) {
          const int mt = ct * 8 + warp;
          const bool valid = mt < total_m_tiles;
          const int mt_c = valid ? mt : (total_m_tiles - 1);
          const bool is_up = mt_c >= m_tiles_one;
          const int mt_loc = is_up ? (mt_c - m_tiles_one) : mt_c;
          const uint8_t* tbase = base + (is_up ? up_off : 0) + static_cast<int64_t>(mt_loc) * tile_row_b;

          float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          for (int b = 0; b < nb; ++b) {
            float d_row_j;
            uint32_t mw[8];
            quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tbase + static_cast<int64_t>(b) * TB, lane, sm_lut, d_row_j, mw);
            float sub_d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const VtqAct128* ax = (tok_j >= 0) ? (xq + static_cast<int64_t>(tok_j) * nb + b) : nullptr;
            {
              const int4 x0 = ax ? __ldg(reinterpret_cast<const int4*>(ax->qs[q]) + 0) : make_int4(0, 0, 0, 0);
              const int32_t xw0[4] = {x0.x, x0.y, x0.z, x0.w};
#pragma unroll
              for (int w = 0; w < 4; ++w) {
                uint32_t a0, a1, b0, b1;
                quant::vtq::bytes4_to_half2x2_0x6000(mw[w], a0, a1);
                s8x4_to_half2x2(xw0[w], b0, b1);
                vtq_mma_m8n8k4(sub_d, a0, a1, b0, b1);
              }
            }
            {
              const int4 x1 = ax ? __ldg(reinterpret_cast<const int4*>(ax->qs[q]) + 1) : make_int4(0, 0, 0, 0);
              const int32_t xw1[4] = {x1.x, x1.y, x1.z, x1.w};
#pragma unroll
              for (int w = 0; w < 4; ++w) {
                uint32_t a0, a1, b0, b1;
                quant::vtq::bytes4_to_half2x2_0x6000(mw[4 + w], a0, a1);
                s8x4_to_half2x2(xw1[w], b0, b1);
                vtq_mma_m8n8k4(sub_d, a0, a1, b0, b1);
              }
            }
            const int rDa_l = (lane & 1) + 4 * (lane >> 4);
            const float fa = __shfl_sync(0xFFFFFFFFu, d_row_j, 4 * q + (rDa_l & 3) + 16 * (rDa_l >> 2));
            const float fb = __shfl_sync(0xFFFFFFFFu, d_row_j, 4 * q + ((rDa_l + 2) & 3) + 16 * ((rDa_l + 2) >> 2));
            const float xsc_j = ax ? __ldg(&ax->scale) : 0.0f;
            const int cBase = 4 * q + (lane & 2);
            const float xsc0 = __shfl_sync(0xFFFFFFFFu, xsc_j, cBase + 0);
            const float xsc1 = __shfl_sync(0xFFFFFFFFu, xsc_j, cBase + 1);
            const float xsc2 = __shfl_sync(0xFFFFFFFFu, xsc_j, cBase + 16);
            const float xsc3 = __shfl_sync(0xFFFFFFFFu, xsc_j, cBase + 17);
            acc[0] = fmaf(fa * xsc0, sub_d[0], acc[0]);
            acc[1] = fmaf(fa * xsc1, sub_d[1], acc[1]);
            acc[2] = fmaf(fb * xsc0, sub_d[2], acc[2]);
            acc[3] = fmaf(fb * xsc1, sub_d[3], acc[3]);
            acc[4] = fmaf(fa * xsc2, sub_d[4], acc[4]);
            acc[5] = fmaf(fa * xsc3, sub_d[5], acc[5]);
            acc[6] = fmaf(fb * xsc2, sub_d[6], acc[6]);
            acc[7] = fmaf(fb * xsc3, sub_d[7], acc[7]);
          }

#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 4);
            acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 8);
          }
          if (valid && q == 0) {
            const int rDa = (lane & 1) + 4 * (lane >> 4);
            const int rDb = rDa + 2;
            float* dst = (is_up ? up_out : gate_out) + mt_loc * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int cD = (lane & 2) + (i & 1) + 4 * (i >> 2);
              const int rD = (i & 2) ? rDb : rDa;
              if (cD < nc) {
                dst[static_cast<int64_t>(ec + cD) * n_ff + rD] = acc[i];
              }
            }
          }
        }
#endif
        first_ct -= cta_tiles;
        while (first_ct < 0) first_ct += stride;
      }
    }
  }
}

// ============================================================================================================
// Wave 2 (Pillar 5C): Small-M (M = 1..16) Fused Gate + Up + SwiGLU -> VtqAct128 with SM-Scaled Split-K (SK in {1, 2, 4})
//   - Eliminates intermediate sc.gate / sc.up HBM traffic (when SK == 1) and ALL 40x vtq_hc3_swiglu_entries_kernel
//     launches per decode pass across both 1x and 2x/3x/4x EP topologies!
//   - Each CTA owns one exact 128-channel VtqAct128 block (16 Quadpair M=8 tiles = 2 tiles/warp across 8 warps)
//     for a chunk of nc <= 8 entries, computes Gate & Up in 1 activation load pass (nc <= 2: dp4a; nc in 3..8:
//     Volta HMMA.884), and invokes quant_vtq_act128_in_reg directly into hq[(ec + t) * nb_ff + b_ff].
//   - When SK in {2, 4}, splits K=nb across blockIdx.y = 0..SK-1 with last-CTA self-resetting sk_done merge
//     in fixed ascending order (100% CUDA-Graph safe, 0 ptxas spills, <= 96 regs!).
// ============================================================================================================
template <int VTYPE, int SK>
__global__ void __launch_bounds__(256, 2)
vtq_hc3_gulop_fused_hq_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                              const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
                              const VtqAct128* __restrict__ xq, int64_t up_off,
                              int n_ff, int n_embd, VtqAct128* __restrict__ hq,
                              float* __restrict__ sk_buf, uint32_t* __restrict__ sk_done, int sk_max_cells) {
  static_assert(SK == 1 || SK == 2 || SK == 4, "vtq_hc3_gulop_fused_hq_kernel supports SK in {1, 2, 4}");
  constexpr int TB = quant::vtq::Traits<VTYPE>::kTileBytes;
  constexpr int kGrpNcMax = 8;

  __shared__ quant::vtq::VtqSmemLut<VTYPE> sm_lut;
  __shared__ float sm_h[kGrpNcMax][128];  // 4,096 B: fused silu(g)*u staging for 128-channel VtqAct128
  __shared__ int sm_last;

  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  quant::vtq::init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = quant::vtq::lane_quadpair(lane);
  const int j = quant::vtq::lane_row(lane);

  const int nb = n_embd >> 7;
  const int nb_ff = n_ff >> 7;
  const int64_t tile_row_b = static_cast<int64_t>(nb) * TB;
  const int sp = (SK == 1) ? 0 : static_cast<int>(blockIdx.y);
  const int stride = static_cast<int>(gridDim.x);
  int first_bf = static_cast<int>(blockIdx.x);

  for (int g = 0; g < n_groups; ++g) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);

    for (int ec = e0; ec < e1; ec += kGrpNcMax) {
      const int nc = min(kGrpNcMax, e1 - ec);

      for (int b_ff = first_bf; b_ff < nb_ff; b_ff += stride) {
        const int mt_base = b_ff * 16;  // 16 Quadpair tiles = 128 output channels

        if (nc <= 2) {
          const VtqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;
          const VtqAct128* xq1 = (nc == 2) ? (xq + static_cast<int64_t>(ent_tok[ec + 1]) * nb) : nullptr;
#pragma unroll 1
          for (int s = 0; s < 2; ++s) {
            const int mt_loc = mt_base + s * 8 + warp;
            const int ch_local = (s * 8 + warp) * 8 + j;
            const uint8_t* tg = base + static_cast<int64_t>(mt_loc) * tile_row_b;
            const uint8_t* tu = tg + up_off;

            float g0 = 0.f, u0 = 0.f, g1 = 0.f, u1 = 0.f;
            for (int b = sp; b < nb; b += SK) {
              const VtqAct128* ax0 = xq0 + b;
              const int4 x00 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]) + 0);
              const int4 x01 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]) + 1);
              const int32_t sq0 = static_cast<int32_t>(__ldg(&ax0->sum_q[q])) << 7;
              const float sc0 = 0.5f * __ldg(&ax0->scale);

              int4 x10 = make_int4(0, 0, 0, 0), x11 = make_int4(0, 0, 0, 0);
              int32_t sq1 = 0;
              float sc1 = 0.f;
              if (nc == 2) {
                const VtqAct128* ax1 = xq1 + b;
                x10 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]) + 0);
                x11 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]) + 1);
                sq1 = static_cast<int32_t>(__ldg(&ax1->sum_q[q])) << 7;
                sc1 = 0.5f * __ldg(&ax1->scale);
              }
              {
                float dg;
                uint32_t mw[8];
                quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tg + static_cast<int64_t>(b) * TB, lane, sm_lut, dg, mw);
                int32_t is0 = dp4a_u8s8(mw[0], x00.x, 0);
                is0 = dp4a_u8s8(mw[1], x00.y, is0); is0 = dp4a_u8s8(mw[2], x00.z, is0); is0 = dp4a_u8s8(mw[3], x00.w, is0);
                is0 = dp4a_u8s8(mw[4], x01.x, is0); is0 = dp4a_u8s8(mw[5], x01.y, is0); is0 = dp4a_u8s8(mw[6], x01.z, is0);
                is0 = dp4a_u8s8(mw[7], x01.w, is0);
                int32_t df0 = is0 - sq0;
                df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 4);
                df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 8);
                if (q == 0) g0 += static_cast<float>(df0) * (dg * sc0);
                if (nc == 2) {
                  int32_t is1 = dp4a_u8s8(mw[0], x10.x, 0);
                  is1 = dp4a_u8s8(mw[1], x10.y, is1); is1 = dp4a_u8s8(mw[2], x10.z, is1); is1 = dp4a_u8s8(mw[3], x10.w, is1);
                  is1 = dp4a_u8s8(mw[4], x11.x, is1); is1 = dp4a_u8s8(mw[5], x11.y, is1); is1 = dp4a_u8s8(mw[6], x11.z, is1);
                  is1 = dp4a_u8s8(mw[7], x11.w, is1);
                  int32_t df1 = is1 - sq1;
                  df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 4);
                  df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 8);
                  if (q == 0) g1 += static_cast<float>(df1) * (dg * sc1);
                }
              }
              {
                float du;
                uint32_t mw[8];
                quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tu + static_cast<int64_t>(b) * TB, lane, sm_lut, du, mw);
                int32_t is0 = dp4a_u8s8(mw[0], x00.x, 0);
                is0 = dp4a_u8s8(mw[1], x00.y, is0); is0 = dp4a_u8s8(mw[2], x00.z, is0); is0 = dp4a_u8s8(mw[3], x00.w, is0);
                is0 = dp4a_u8s8(mw[4], x01.x, is0); is0 = dp4a_u8s8(mw[5], x01.y, is0); is0 = dp4a_u8s8(mw[6], x01.z, is0);
                is0 = dp4a_u8s8(mw[7], x01.w, is0);
                int32_t df0 = is0 - sq0;
                df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 4);
                df0 += __shfl_xor_sync(0xFFFFFFFFu, df0, 8);
                if (q == 0) u0 += static_cast<float>(df0) * (du * sc0);
                if (nc == 2) {
                  int32_t is1 = dp4a_u8s8(mw[0], x10.x, 0);
                  is1 = dp4a_u8s8(mw[1], x10.y, is1); is1 = dp4a_u8s8(mw[2], x10.z, is1); is1 = dp4a_u8s8(mw[3], x10.w, is1);
                  is1 = dp4a_u8s8(mw[4], x11.x, is1); is1 = dp4a_u8s8(mw[5], x11.y, is1); is1 = dp4a_u8s8(mw[6], x11.z, is1);
                  is1 = dp4a_u8s8(mw[7], x11.w, is1);
                  int32_t df1 = is1 - sq1;
                  df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 4);
                  df1 += __shfl_xor_sync(0xFFFFFFFFu, df1, 8);
                  if (q == 0) u1 += static_cast<float>(df1) * (du * sc1);
                }
              }
            }
            if (q == 0) {
              if constexpr (SK == 1) {
                sm_h[0][ch_local] = silu_f(g0) * u0;
                if (nc == 2) sm_h[1][ch_local] = silu_f(g1) * u1;
              } else {
                const int64_t sp_base = static_cast<int64_t>(sp) * 2 * sk_max_cells * n_ff;
                sk_buf[sp_base + static_cast<int64_t>(ec) * n_ff + b_ff * 128 + ch_local] = g0;
                sk_buf[sp_base + static_cast<int64_t>(sk_max_cells + ec) * n_ff + b_ff * 128 + ch_local] = u0;
                if (nc == 2) {
                  sk_buf[sp_base + static_cast<int64_t>(ec + 1) * n_ff + b_ff * 128 + ch_local] = g1;
                  sk_buf[sp_base + static_cast<int64_t>(sk_max_cells + ec + 1) * n_ff + b_ff * 128 + ch_local] = u1;
                }
              }
            }
          }
        } else {
          #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
          const int g = lane >> 2;
          const int t = lane & 3;
          const int tok_g = (g < nc) ? ent_tok[ec + g] : -1;
#pragma unroll 1
          for (int s = 0; s < 2; ++s) {
            const int mt_loc = mt_base + s * 8 + warp;
            const int ch_local = (s * 8 + warp) * 8 + g;
            const uint8_t* tg = base + static_cast<int64_t>(mt_loc) * tile_row_b;
            const uint8_t* tu = tg + up_off;

            float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
            for (int b = sp; b < nb; b += SK) {
              const VtqAct128* ax = (tok_g >= 0) ? (xq + static_cast<int64_t>(tok_g) * nb + b) : nullptr;
              const int32_t* x_q_row = ax ? &ax->qs[0][0] : nullptr;
              const float xsc_g = ax ? __ldg(&ax->scale) : 0.0f;
              {
                float dg; uint32_t mw[8];
                quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tg + static_cast<int64_t>(b) * TB, lane, sm_lut, dg, mw);
                vtq_hc3_imma8816_block(mw, dg, x_q_row, xsc_g, lane, g0, g1);
              }
              {
                float du; uint32_t mw[8];
                quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tu + static_cast<int64_t>(b) * TB, lane, sm_lut, du, mw);
                vtq_hc3_imma8816_block(mw, du, x_q_row, xsc_g, lane, u0, u1);
              }
            }
            const int64_t sp_base = static_cast<int64_t>(sp) * 2 * sk_max_cells * n_ff;
            const int c0 = 2 * t;
            if (c0 + 0 < nc) {
              if constexpr (SK == 1) {
                sm_h[c0 + 0][ch_local] = silu_f(g0) * u0;
              } else {
                sk_buf[sp_base + static_cast<int64_t>(ec + c0 + 0) * n_ff + b_ff * 128 + ch_local] = g0;
                sk_buf[sp_base + static_cast<int64_t>(sk_max_cells + ec + c0 + 0) * n_ff + b_ff * 128 + ch_local] = u0;
              }
            }
            if (c0 + 1 < nc) {
              if constexpr (SK == 1) {
                sm_h[c0 + 1][ch_local] = silu_f(g1) * u1;
              } else {
                sk_buf[sp_base + static_cast<int64_t>(ec + c0 + 1) * n_ff + b_ff * 128 + ch_local] = g1;
                sk_buf[sp_base + static_cast<int64_t>(sk_max_cells + ec + c0 + 1) * n_ff + b_ff * 128 + ch_local] = u1;
              }
            }
          }
#else
// nc in 3..8: Volta HMMA.884 Gate + Up in 1 activation load pass
          const int tok_j = (j < nc) ? ent_tok[ec + j] : -1;
          const int rDa = (lane & 1) + 4 * (lane >> 4);
          const int rDb = rDa + 2;
          const int src_fa = 4 * q + (rDa & 3) + 16 * (rDa >> 2);
          const int src_fb = 4 * q + (rDb & 3) + 16 * (rDb >> 2);
          const int cBase = 4 * q + (lane & 2);
#pragma unroll 1
          for (int s = 0; s < 2; ++s) {
            const int mt_loc = mt_base + s * 8 + warp;
            const int ch_base = (s * 8 + warp) * 8;
            const uint8_t* tg = base + static_cast<int64_t>(mt_loc) * tile_row_b;
            const uint8_t* tu = tg + up_off;

            float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int b = sp; b < nb; b += SK) {
              const VtqAct128* ax = (tok_j >= 0) ? (xq + static_cast<int64_t>(tok_j) * nb + b) : nullptr;
              const int4 x0 = ax ? __ldg(reinterpret_cast<const int4*>(ax->qs[q]) + 0) : make_int4(0, 0, 0, 0);
              const int4 x1 = ax ? __ldg(reinterpret_cast<const int4*>(ax->qs[q]) + 1) : make_int4(0, 0, 0, 0);
              const int32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
              const float xsc_j = ax ? __ldg(&ax->scale) : 0.f;
              const float xsc0 = __shfl_sync(0xFFFFFFFFu, xsc_j, cBase + 0);
              const float xsc1 = __shfl_sync(0xFFFFFFFFu, xsc_j, cBase + 1);
              const float xsc2 = __shfl_sync(0xFFFFFFFFu, xsc_j, cBase + 16);
              const float xsc3 = __shfl_sync(0xFFFFFFFFu, xsc_j, cBase + 17);

              // Gate tile
              {
                float dg;
                uint32_t mw[8];
                quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tg + static_cast<int64_t>(b) * TB, lane, sm_lut, dg, mw);
                float sub_d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int w_i = 0; w_i < 8; ++w_i) {
                  uint32_t a0, a1, b0, b1;
                  quant::vtq::bytes4_to_half2x2_0x6000(mw[w_i], a0, a1);
                  s8x4_to_half2x2(xw[w_i], b0, b1);
                  vtq_mma_m8n8k4(sub_d, a0, a1, b0, b1);
                }
                const float fa = __shfl_sync(0xFFFFFFFFu, dg, src_fa);
                const float fb = __shfl_sync(0xFFFFFFFFu, dg, src_fb);
                acc_g[0] = fmaf(fa * xsc0, sub_d[0], acc_g[0]); acc_g[1] = fmaf(fa * xsc1, sub_d[1], acc_g[1]);
                acc_g[2] = fmaf(fb * xsc0, sub_d[2], acc_g[2]); acc_g[3] = fmaf(fb * xsc1, sub_d[3], acc_g[3]);
                acc_g[4] = fmaf(fa * xsc2, sub_d[4], acc_g[4]); acc_g[5] = fmaf(fa * xsc3, sub_d[5], acc_g[5]);
                acc_g[6] = fmaf(fb * xsc2, sub_d[6], acc_g[6]); acc_g[7] = fmaf(fb * xsc3, sub_d[7], acc_g[7]);
              }
              // Up tile (reusing xw[] & xsc0..3 in registers!)
              {
                float du;
                uint32_t mw[8];
                quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tu + static_cast<int64_t>(b) * TB, lane, sm_lut, du, mw);
                float sub_d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int w_i = 0; w_i < 8; ++w_i) {
                  uint32_t a0, a1, b0, b1;
                  quant::vtq::bytes4_to_half2x2_0x6000(mw[w_i], a0, a1);
                  s8x4_to_half2x2(xw[w_i], b0, b1);
                  vtq_mma_m8n8k4(sub_d, a0, a1, b0, b1);
                }
                const float fa = __shfl_sync(0xFFFFFFFFu, du, src_fa);
                const float fb = __shfl_sync(0xFFFFFFFFu, du, src_fb);
                acc_u[0] = fmaf(fa * xsc0, sub_d[0], acc_u[0]); acc_u[1] = fmaf(fa * xsc1, sub_d[1], acc_u[1]);
                acc_u[2] = fmaf(fb * xsc0, sub_d[2], acc_u[2]); acc_u[3] = fmaf(fb * xsc1, sub_d[3], acc_u[3]);
                acc_u[4] = fmaf(fa * xsc2, sub_d[4], acc_u[4]); acc_u[5] = fmaf(fa * xsc3, sub_d[5], acc_u[5]);
                acc_u[6] = fmaf(fb * xsc2, sub_d[6], acc_u[6]); acc_u[7] = fmaf(fb * xsc3, sub_d[7], acc_u[7]);
              }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              acc_g[i] += __shfl_xor_sync(0xFFFFFFFFu, acc_g[i], 4);
              acc_g[i] += __shfl_xor_sync(0xFFFFFFFFu, acc_g[i], 8);
              acc_u[i] += __shfl_xor_sync(0xFFFFFFFFu, acc_u[i], 4);
              acc_u[i] += __shfl_xor_sync(0xFFFFFFFFu, acc_u[i], 8);
            }
            if (q == 0) {
              const int64_t sp_base = static_cast<int64_t>(sp) * 2 * sk_max_cells * n_ff;
#pragma unroll
              for (int i = 0; i < 8; ++i) {
                const int cD = (lane & 2) + (i & 1) + 4 * (i >> 2);
                const int rD = (i & 2) ? rDb : rDa;
                if (cD < nc) {
                  const int ch_local = ch_base + rD;
                  if constexpr (SK == 1) {
                    sm_h[cD][ch_local] = silu_f(acc_g[i]) * acc_u[i];
                  } else {
                    sk_buf[sp_base + static_cast<int64_t>(ec + cD) * n_ff + b_ff * 128 + ch_local] = acc_g[i];
                    sk_buf[sp_base + static_cast<int64_t>(sk_max_cells + ec + cD) * n_ff + b_ff * 128 + ch_local] = acc_u[i];
                  }
                }
              }
            }
          }
        }

        bool do_quant = true;
        if constexpr (SK > 1) {
          __threadfence();
          __syncthreads();
          const int done_idx = ec * nb_ff + b_ff;
          if (tid == 0) {
            const uint32_t prev = atomicAdd(&sk_done[done_idx], 1u);
            sm_last = (prev + 1u == static_cast<uint32_t>(SK)) ? 1 : 0;
            if (sm_last) sk_done[done_idx] = 0u;  // self-reset for CUDA Graph replay
          }
          __syncthreads();
          do_quant = (sm_last != 0);
          if (do_quant) {
            // Fixed ascending Split-K merge + SwiGLU directly into sm_h[t][128]
            for (int t = 0; t < nc; ++t) {
              if (tid < 128) {
                float gs = 0.f, us = 0.f;
#pragma unroll
                for (int s_i = 0; s_i < SK; ++s_i) {
                  const int64_t sp_base = static_cast<int64_t>(s_i) * 2 * sk_max_cells * n_ff;
                  gs += __ldcg(&sk_buf[sp_base + static_cast<int64_t>(ec + t) * n_ff + b_ff * 128 + tid]);
                  us += __ldcg(&sk_buf[sp_base + static_cast<int64_t>(sk_max_cells + ec + t) * n_ff + b_ff * 128 + tid]);
                }
                sm_h[t][tid] = silu_f(gs) * us;
              }
            }
          }
        }
        __syncthreads();

        // Fused VtqAct128 quantization: warps 0..nc-1 quantize 128 channels each in parallel!
        if (do_quant && warp < nc) {
          const float4 hv = *reinterpret_cast<const float4*>(sm_h[warp] + lane * 4);
          quant_vtq_act128_in_reg(hv.x, hv.y, hv.z, hv.w, lane,
                                  hq + static_cast<int64_t>(ec + warp) * nb_ff + b_ff);
        }
        __syncthreads();
      }
      first_bf -= nb_ff;
      while (first_bf < 0) first_bf += stride;
    }
  }
}

// 1-Wave Dedicated Grouped Expert Down QP Kernel for n_ff == 512 (nb == 4, Qwen4):
// 4 warps/CTA = 32 output rows/CTA -> 64 CTAs for H=2048 (<= 80 SMs = 100% 1-Wave, 0 tail!),
// SMEM-cached VtqAct128 (8 * 4 * 144 B = 4.5 KB SMEM -> 4 CTAs/SM), GRP_NC_MAX = 8 Volta HMMA!
template <int VTYPE>
__global__ void __launch_bounds__(128, 4)
vtq_hc3_exp_down_nb4_qp_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                               const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                               const VtqAct128* __restrict__ hq, int64_t down_off,
                               int n_embd, float* __restrict__ dbuf,
                               const int* __restrict__ ent_tok_opt = nullptr, const float* __restrict__ wts_opt = nullptr,
                               float* __restrict__ ybuf_accum_opt = nullptr) {
  constexpr int TB = quant::vtq::Traits<VTYPE>::kTileBytes;
  constexpr int kGrpNcMax = 8;

  __shared__ quant::vtq::VtqSmemLut<VTYPE> sm_lut;
  __shared__ VtqAct128 sm_hq[kGrpNcMax][4];

  const int ng = *n_groups_ptr;
  if (ng <= 0) return;

  const int tid = threadIdx.x;
  quant::vtq::init_vtq_smem_lut<VTYPE>(sm_lut, tid, 128);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = quant::vtq::lane_quadpair(lane);
  const int j = quant::vtq::lane_row(lane);
  const int rDa = (lane & 1) + 4 * (lane >> 4);
  const int rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2);
  const int srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  const int mt = static_cast<int>(blockIdx.x) * 4 + warp;  // 32 rows/CTA
  const int total_m_tiles = n_embd >> 3;
  const bool valid = mt < total_m_tiles;
  const int mt_c = valid ? mt : (total_m_tiles - 1);
  const int64_t tile_row_b = 4 * static_cast<int64_t>(TB);

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* tbase = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off + static_cast<int64_t>(mt_c) * tile_row_b;

    for (int ec = e0; ec < e1; ec += kGrpNcMax) {
      const int nc = min(kGrpNcMax, e1 - ec);
      const int nwords = nc * (4 * 36);
      const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(hq + static_cast<int64_t>(ec) * 4);
      uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(&sm_hq[0][0]);
      for (int wi = tid; wi < nwords; wi += 128) dst_u32[wi] = __ldg(src_u32 + wi);
      __syncthreads();

      if (valid) {
        if (nc <= 2) {
          float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            float d_row_j;
            uint32_t mw[8];
            quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tbase + b * TB, lane, sm_lut, d_row_j, mw);
            {
              const int4 x0 = *reinterpret_cast<const int4*>(&sm_hq[0][b].qs[q][0]);
              const int4 x1 = *reinterpret_cast<const int4*>(&sm_hq[0][b].qs[q][4]);
              int32_t isum = dp4a_u8s8(mw[0], x0.x, 0);
              isum = dp4a_u8s8(mw[1], x0.y, isum);
              isum = dp4a_u8s8(mw[2], x0.z, isum);
              isum = dp4a_u8s8(mw[3], x0.w, isum);
              isum = dp4a_u8s8(mw[4], x1.x, isum);
              isum = dp4a_u8s8(mw[5], x1.y, isum);
              isum = dp4a_u8s8(mw[6], x1.z, isum);
              isum = dp4a_u8s8(mw[7], x1.w, isum);
              int32_t diff = isum - (static_cast<int32_t>(sm_hq[0][b].sum_q[q]) << 7);
              diff += __shfl_xor_sync(0xFFFFFFFFu, diff, 4);
              diff += __shfl_xor_sync(0xFFFFFFFFu, diff, 8);
              if (q == 0) acc0 += static_cast<float>(diff) * (0.5f * d_row_j * sm_hq[0][b].scale);
            }
            if (nc == 2) {
              const int4 x0 = *reinterpret_cast<const int4*>(&sm_hq[1][b].qs[q][0]);
              const int4 x1 = *reinterpret_cast<const int4*>(&sm_hq[1][b].qs[q][4]);
              int32_t isum = dp4a_u8s8(mw[0], x0.x, 0);
              isum = dp4a_u8s8(mw[1], x0.y, isum);
              isum = dp4a_u8s8(mw[2], x0.z, isum);
              isum = dp4a_u8s8(mw[3], x0.w, isum);
              isum = dp4a_u8s8(mw[4], x1.x, isum);
              isum = dp4a_u8s8(mw[5], x1.y, isum);
              isum = dp4a_u8s8(mw[6], x1.z, isum);
              isum = dp4a_u8s8(mw[7], x1.w, isum);
              int32_t diff = isum - (static_cast<int32_t>(sm_hq[1][b].sum_q[q]) << 7);
              diff += __shfl_xor_sync(0xFFFFFFFFu, diff, 4);
              diff += __shfl_xor_sync(0xFFFFFFFFu, diff, 8);
              if (q == 0) acc1 += static_cast<float>(diff) * (0.5f * d_row_j * sm_hq[1][b].scale);
            }
          }
          if (q == 0) {
            if (ybuf_accum_opt) {
              const int c0 = ent_dst[ec];
              atomicAdd(ybuf_accum_opt + static_cast<int64_t>(ent_tok_opt[ec]) * n_embd + mt * 8 + j, __ldg(wts_opt + c0) * acc0);
              if (nc == 2) {
                const int c1 = ent_dst[ec + 1];
                atomicAdd(ybuf_accum_opt + static_cast<int64_t>(ent_tok_opt[ec + 1]) * n_embd + mt * 8 + j, __ldg(wts_opt + c1) * acc1);
              }
            } else {
              dbuf[static_cast<int64_t>(ent_dst[ec]) * n_embd + mt * 8 + j] = acc0;
              if (nc == 2) dbuf[static_cast<int64_t>(ent_dst[ec + 1]) * n_embd + mt * 8 + j] = acc1;
            }
          }
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
          (void)srcA; (void)srcB; (void)rDa; (void)rDb;
          const int g = lane >> 2;
          const int t = lane & 3;
          float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
          for (int b = 0; b < 4; ++b) {
            float d_row_j;
            uint32_t mw[8];
            quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tbase + b * TB, lane, sm_lut, d_row_j, mw);
            const int32_t* x_q_sm = (g < nc) ? &sm_hq[g][b].qs[0][0] : nullptr;
            const float hsc_g = (g < nc) ? sm_hq[g][b].scale : 0.0f;
            vtq_hc3_imma8816_block_smem(mw, d_row_j, x_q_sm, hsc_g, lane, acc0, acc1);
          }
          const int c0 = 2 * t;
          if (c0 + 0 < nc) {
            if (ybuf_accum_opt) {
              const int cell = ent_dst[ec + c0 + 0];
              atomicAdd(ybuf_accum_opt + static_cast<int64_t>(ent_tok_opt[ec + c0 + 0]) * n_embd + mt * 8 + g,
                        __ldg(wts_opt + cell) * acc0);
            } else {
              dbuf[static_cast<int64_t>(ent_dst[ec + c0 + 0]) * n_embd + mt * 8 + g] = acc0;
            }
          }
          if (c0 + 1 < nc) {
            if (ybuf_accum_opt) {
              const int cell = ent_dst[ec + c0 + 1];
              atomicAdd(ybuf_accum_opt + static_cast<int64_t>(ent_tok_opt[ec + c0 + 1]) * n_embd + mt * 8 + g,
                        __ldg(wts_opt + cell) * acc1);
            } else {
              dbuf[static_cast<int64_t>(ent_dst[ec + c0 + 1]) * n_embd + mt * 8 + g] = acc1;
            }
          }
#else
          float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
          for (int b = 0; b < 4; ++b) {
            float d_row_j;
            uint32_t mw[8];
            quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, true>(tbase + b * TB, lane, sm_lut, d_row_j, mw);
            const float fa = __shfl_sync(0xFFFFFFFFu, d_row_j, srcA);
            const float fb = __shfl_sync(0xFFFFFFFFu, d_row_j, srcB);

            int4 x0 = make_int4(0, 0, 0, 0), x1 = make_int4(0, 0, 0, 0);
            float hsc_j = 0.0f;
            if (j < nc) {
              x0 = *reinterpret_cast<const int4*>(&sm_hq[j][b].qs[q][0]);
              x1 = *reinterpret_cast<const int4*>(&sm_hq[j][b].qs[q][4]);
              hsc_j = sm_hq[j][b].scale;
            }
            float sub_d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const int32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int w = 0; w < 8; ++w) {
              uint32_t a0, a1, b0, b1;
              quant::vtq::bytes4_to_half2x2_0x6000(mw[w], a0, a1);
              s8x4_to_half2x2(xw[w], b0, b1);
              vtq_mma_m8n8k4(sub_d, a0, a1, b0, b1);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int cD = (lane & 2) + (i & 1) + 4 * (i >> 2);
              const int srcC = 4 * q + (cD & 3) + 16 * (cD >> 2);
              const float hsc = __shfl_sync(0xFFFFFFFFu, hsc_j, srcC);
              acc[i] = fmaf(((i & 2) ? fb : fa) * hsc, sub_d[i], acc[i]);
            }
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 4);
            acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 8);
          }
          if (q == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int cD = (lane & 2) + (i & 1) + 4 * (i >> 2);
              const int rD = (i & 2) ? rDb : rDa;
              if (cD < nc) {
                if (ybuf_accum_opt) {
                  const int cell = ent_dst[ec + cD];
                  atomicAdd(ybuf_accum_opt + static_cast<int64_t>(ent_tok_opt[ec + cD]) * n_embd + mt * 8 + rD,
                            __ldg(wts_opt + cell) * acc[i]);
                } else {
                  dbuf[static_cast<int64_t>(ent_dst[ec + cD]) * n_embd + mt * 8 + rD] = acc[i];
                }
              }
            }
          }
#endif
#endif
        }
      }
      __syncthreads();
    }
  }
}

// General nb Grouped Expert Down QP Kernel (any n_ff % 128 == 0, ZERO SMEM, GRP_NC_MAX = 8 Volta HMMA):
template <int VTYPE>
__global__ void __launch_bounds__(128, 4)
vtq_hc3_exp_down_qp_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                           const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                           const VtqAct128* __restrict__ hq, int64_t down_off,
                           int n_ff, int n_embd, float* __restrict__ dbuf,
                           const int* __restrict__ ent_tok_opt = nullptr, const float* __restrict__ wts_opt = nullptr,
                           float* __restrict__ ybuf_accum_opt = nullptr) {
  constexpr int TB = quant::vtq::Traits<VTYPE>::kTileBytes;
  constexpr int kGrpNcMax = 8;

  const int ng = *n_groups_ptr;
  if (ng <= 0) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q = quant::vtq::lane_quadpair(lane);
  const int j = quant::vtq::lane_row(lane);
  const int rDa = (lane & 1) + 4 * (lane >> 4);
  const int rDb = rDa + 2;
  const int srcA = 4 * q + (rDa & 3) + 16 * (rDa >> 2);
  const int srcB = 4 * q + (rDb & 3) + 16 * (rDb >> 2);

  const int nb = n_ff >> 7;
  const int mt = static_cast<int>(blockIdx.x) * 4 + warp;
  const int total_m_tiles = n_embd >> 3;
  const bool valid = mt < total_m_tiles;
  const int mt_c = valid ? mt : (total_m_tiles - 1);
  const int64_t tile_row_b = static_cast<int64_t>(nb) * TB;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const uint8_t* tbase = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off + static_cast<int64_t>(mt_c) * tile_row_b;

    for (int ec = e0; ec < e1; ec += kGrpNcMax) {
      const int nc = min(kGrpNcMax, e1 - ec);
      if (!valid) continue;
      if (nc == 1) {
        const VtqAct128* hq0 = hq + static_cast<int64_t>(ec) * nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
          float d_row_j;
          uint32_t mw[8];
          quant::vtq::vtq_load_decode_lane_qp<VTYPE, true>(tbase + static_cast<int64_t>(b) * TB, lane, d_row_j, mw);
          const VtqAct128* ah = hq0 + b;
          const int4 x0 = __ldg(reinterpret_cast<const int4*>(ah->qs[q]) + 0);
          const int4 x1 = __ldg(reinterpret_cast<const int4*>(ah->qs[q]) + 1);
          int32_t isum = dp4a_u8s8(mw[0], x0.x, 0);
          isum = dp4a_u8s8(mw[1], x0.y, isum);
          isum = dp4a_u8s8(mw[2], x0.z, isum);
          isum = dp4a_u8s8(mw[3], x0.w, isum);
          isum = dp4a_u8s8(mw[4], x1.x, isum);
          isum = dp4a_u8s8(mw[5], x1.y, isum);
          isum = dp4a_u8s8(mw[6], x1.z, isum);
          isum = dp4a_u8s8(mw[7], x1.w, isum);
          int32_t diff = isum - (static_cast<int32_t>(__ldg(&ah->sum_q[q])) << 7);
          diff += __shfl_xor_sync(0xFFFFFFFFu, diff, 4);
          diff += __shfl_xor_sync(0xFFFFFFFFu, diff, 8);
          if (q == 0) acc += static_cast<float>(diff) * (0.5f * d_row_j * __ldg(&ah->scale));
        }
        if (q == 0) {
          if (ybuf_accum_opt) {
            const int cell = ent_dst[ec];
            atomicAdd(ybuf_accum_opt + static_cast<int64_t>(ent_tok_opt[ec]) * n_embd + mt * 8 + j,
                      __ldg(wts_opt + cell) * acc);
          } else {
            dbuf[static_cast<int64_t>(ent_dst[ec]) * n_embd + mt * 8 + j] = acc;
          }
        }
      } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        (void)srcA; (void)srcB; (void)rDa; (void)rDb;
        const int g = lane >> 2;
        const int t = lane & 3;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = 0; b < nb; ++b) {
          float d_row_j;
          uint32_t mw[8];
          quant::vtq::vtq_load_decode_lane_qp<VTYPE, true>(tbase + static_cast<int64_t>(b) * TB, lane, d_row_j, mw);
          const VtqAct128* ah = (g < nc) ? (hq + static_cast<int64_t>(ec + g) * nb + b) : nullptr;
          const int32_t* x_q_row = ah ? &ah->qs[0][0] : nullptr;
          const float hsc_g = ah ? __ldg(&ah->scale) : 0.0f;
          vtq_hc3_imma8816_block(mw, d_row_j, x_q_row, hsc_g, lane, acc0, acc1);
        }
        const int c0 = 2 * t;
        if (c0 + 0 < nc) {
          if (ybuf_accum_opt) {
            const int cell = ent_dst[ec + c0 + 0];
            atomicAdd(ybuf_accum_opt + static_cast<int64_t>(ent_tok_opt[ec + c0 + 0]) * n_embd + mt * 8 + g,
                      __ldg(wts_opt + cell) * acc0);
          } else {
            dbuf[static_cast<int64_t>(ent_dst[ec + c0 + 0]) * n_embd + mt * 8 + g] = acc0;
          }
        }
        if (c0 + 1 < nc) {
          if (ybuf_accum_opt) {
            const int cell = ent_dst[ec + c0 + 1];
            atomicAdd(ybuf_accum_opt + static_cast<int64_t>(ent_tok_opt[ec + c0 + 1]) * n_embd + mt * 8 + g,
                      __ldg(wts_opt + cell) * acc1);
          } else {
            dbuf[static_cast<int64_t>(ent_dst[ec + c0 + 1]) * n_embd + mt * 8 + g] = acc1;
          }
        }
#else
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; ++b) {
          float d_row_j;
          uint32_t mw[8];
          quant::vtq::vtq_load_decode_lane_qp<VTYPE, true>(tbase + static_cast<int64_t>(b) * TB, lane, d_row_j, mw);
          const float fa = __shfl_sync(0xFFFFFFFFu, d_row_j, srcA);
          const float fb = __shfl_sync(0xFFFFFFFFu, d_row_j, srcB);
          int4 x0 = make_int4(0, 0, 0, 0), x1 = make_int4(0, 0, 0, 0);
          float hsc_j = 0.0f;
          if (j < nc) {
            const VtqAct128* ah = hq + static_cast<int64_t>(ec + j) * nb + b;
            x0 = __ldg(reinterpret_cast<const int4*>(ah->qs[q]) + 0);
            x1 = __ldg(reinterpret_cast<const int4*>(ah->qs[q]) + 1);
            hsc_j = __ldg(&ah->scale);
          }
          float sub_d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          const int32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
          for (int w = 0; w < 8; ++w) {
            uint32_t a0, a1, b0, b1;
            quant::vtq::bytes4_to_half2x2_0x6000(mw[w], a0, a1);
            s8x4_to_half2x2(xw[w], b0, b1);
            vtq_mma_m8n8k4(sub_d, a0, a1, b0, b1);
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int cD = (lane & 2) + (i & 1) + 4 * (i >> 2);
            const int srcC = 4 * q + (cD & 3) + 16 * (cD >> 2);
            const float hsc = __shfl_sync(0xFFFFFFFFu, hsc_j, srcC);
            acc[i] = fmaf(((i & 2) ? fb : fa) * hsc, sub_d[i], acc[i]);
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 4);
          acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 8);
        }
        if (q == 0) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int cD = (lane & 2) + (i & 1) + 4 * (i >> 2);
            const int rD = (i & 2) ? rDb : rDa;
            if (cD < nc) {
              if (ybuf_accum_opt) {
                const int cell = ent_dst[ec + cD];
                atomicAdd(ybuf_accum_opt + static_cast<int64_t>(ent_tok_opt[ec + cD]) * n_embd + mt * 8 + rD,
                          __ldg(wts_opt + cell) * acc[i]);
              } else {
                dbuf[static_cast<int64_t>(ent_dst[ec + cD]) * n_embd + mt * 8 + rD] = acc[i];
              }
            }
          }
        }
#endif
      }
    }
  }
}

// Canonical (non-QP) HC3 fallback kernels (used when fitq_sp/qp is explicitly disabled via --disable fitq_sp):
template <int VTYPE>
__global__ void __launch_bounds__(256, 3)
vtq_hc3_gulop_canon_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                           const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
                           const VtqAct128* __restrict__ xq, int64_t up_off, int64_t gu_row,
                           int n_ff, int n_embd, float* __restrict__ gate_out, float* __restrict__ up_out) {
  constexpr int BB = quant::vtq::Traits<VTYPE>::kBlockBytes;
  __shared__ uint8_t sm_w[8][4 * BB + 16];

  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int bi = lane >> 2, q_sl = lane & 3;
  const int nb = n_embd >> 7;
  const int total_rows = 2 * n_ff;
  const int row_tiles = (total_rows + 7) >> 3;
  const int stride = static_cast<int>(gridDim.x);
  int first_rt = static_cast<int>(blockIdx.x);

  for (int g = 0; g < n_groups; ++g) {
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    for (int ec = e0; ec < e1; ++ec) {
      const VtqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;
      for (int rt = first_rt; rt < row_tiles; rt += stride) {
        const int row = rt * 8 + warp;
        const bool valid = row < total_rows;
        const int rc = valid ? row : (total_rows - 1);
        const bool is_up = rc >= n_ff;
        const int j = is_up ? (rc - n_ff) : rc;
        const uint8_t* w_ptr = base + (is_up ? up_off : 0) + static_cast<int64_t>(j) * gu_row;
        float acc0 = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          const int nbytes = rem * BB;
          for (int i = lane * 2; i < nbytes; i += 64)
            *reinterpret_cast<uint16_t*>(sm_w[warp] + i) = __ldg(reinterpret_cast<const uint16_t*>(w_ptr + static_cast<int64_t>(b0) * BB + i));
          __syncwarp();
          float v = 0.0f;
          if (bi < rem) {
            const uint8_t* blk = sm_w[warp] + bi * BB;
            const float sc = quant::vtq::f16_to_f32(quant::vtq::rd_u16_le(blk));
            uint32_t mw[8];
            quant::vtq::decode_slice_canonical<VTYPE>(blk + 2, q_sl, mw);
            const VtqAct128* ax = xq0 + (b0 + bi);
            const int4 x0 = __ldg(reinterpret_cast<const int4*>(ax->qs[q_sl]) + 0);
            const int4 x1 = __ldg(reinterpret_cast<const int4*>(ax->qs[q_sl]) + 1);
            int32_t isum = dp4a_u8s8(mw[0], x0.x, 0);
            isum = dp4a_u8s8(mw[1], x0.y, isum);
            isum = dp4a_u8s8(mw[2], x0.z, isum);
            isum = dp4a_u8s8(mw[3], x0.w, isum);
            isum = dp4a_u8s8(mw[4], x1.x, isum);
            isum = dp4a_u8s8(mw[5], x1.y, isum);
            isum = dp4a_u8s8(mw[6], x1.z, isum);
            isum = dp4a_u8s8(mw[7], x1.w, isum);
            const int32_t diff = isum - (static_cast<int32_t>(__ldg(&ax->sum_q[q_sl])) << 7);
            v = static_cast<float>(diff) * (0.5f * sc * __ldg(&ax->scale));
          }
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
          acc0 += v;
          __syncwarp();
        }
        if (valid && lane == 0) (is_up ? up_out : gate_out)[static_cast<int64_t>(ec) * n_ff + j] = acc0;
      }
      first_rt -= row_tiles;
      while (first_rt < 0) first_rt += stride;
    }
  }
}

template <int VTYPE>
__global__ void __launch_bounds__(256, 3)
vtq_hc3_exp_down_canon_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                              const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                              const VtqAct128* __restrict__ hq, int64_t down_off, int64_t d_row,
                              int n_ff, int n_embd, float* __restrict__ dbuf) {
  constexpr int BB = quant::vtq::Traits<VTYPE>::kBlockBytes;
  __shared__ uint8_t sm_w[8][4 * BB + 16];

  const int ng = *n_groups_ptr;
  if (ng <= 0) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int bi = lane >> 2, q_sl = lane & 3;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < n_embd;
  const int oc = valid ? o : (n_embd - 1);
  const int nb = n_ff >> 7;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const uint8_t* wrow = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off + static_cast<int64_t>(oc) * d_row;
    for (int ec = e0; ec < e1; ++ec) {
      const VtqAct128* hq0 = hq + static_cast<int64_t>(ec) * nb;
      float acc0 = 0.0f;
      for (int b0 = 0; b0 < nb; b0 += 4) {
        const int rem = min(4, nb - b0);
        const int nbytes = rem * BB;
        for (int i = lane * 2; i < nbytes; i += 64)
          *reinterpret_cast<uint16_t*>(sm_w[warp] + i) = __ldg(reinterpret_cast<const uint16_t*>(wrow + static_cast<int64_t>(b0) * BB + i));
        __syncwarp();
        float v = 0.0f;
        if (bi < rem) {
          const uint8_t* blk = sm_w[warp] + bi * BB;
          const float sc = quant::vtq::f16_to_f32(quant::vtq::rd_u16_le(blk));
          uint32_t mw[8];
          quant::vtq::decode_slice_canonical<VTYPE>(blk + 2, q_sl, mw);
          const VtqAct128* ah = hq0 + (b0 + bi);
          const int4 x0 = __ldg(reinterpret_cast<const int4*>(ah->qs[q_sl]) + 0);
          const int4 x1 = __ldg(reinterpret_cast<const int4*>(ah->qs[q_sl]) + 1);
          int32_t isum = dp4a_u8s8(mw[0], x0.x, 0);
          isum = dp4a_u8s8(mw[1], x0.y, isum);
          isum = dp4a_u8s8(mw[2], x0.z, isum);
          isum = dp4a_u8s8(mw[3], x0.w, isum);
          isum = dp4a_u8s8(mw[4], x1.x, isum);
          isum = dp4a_u8s8(mw[5], x1.y, isum);
          isum = dp4a_u8s8(mw[6], x1.z, isum);
          isum = dp4a_u8s8(mw[7], x1.w, isum);
          const int32_t diff = isum - (static_cast<int32_t>(__ldg(&ah->sum_q[q_sl])) << 7);
          v = static_cast<float>(diff) * (0.5f * sc * __ldg(&ah->scale));
        }
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        acc0 += v;
        __syncwarp();
      }
      if (valid && lane == 0) dbuf[static_cast<int64_t>(ent_dst[ec]) * n_embd + o] = acc0;
    }
  }
}

}  // namespace vx::kern::vtq_k
