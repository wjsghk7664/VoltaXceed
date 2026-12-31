#pragma once
#include "kern/vtq_common.cuh"
#include "kern/ops.cuh"

namespace vx::kern::vtq_k {

// ============================================================================================================
// 2. Dense2 Exact Rotated FP32 Routed-Expert Kernels (Canonical & Pre-Swizzled Quadpair QP layouts)
// ============================================================================================================

template <int VTYPE>
__global__ void __launch_bounds__(256, 3)
vtq_expert_gate_up2_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab_bytes,
                           const float* x, Dims d, float* hbuf) {
  constexpr int BB = quant::vtq::Traits<VTYPE>::kBlockBytes;
  __shared__ quant::vtq::VtqSmemLut<VTYPE> sm_lut;
  __shared__ float sm_x[4][128];
  __shared__ uint8_t sm_w[8][4 * BB + 16];

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  quant::vtq::init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();
  const int bi = lane >> 2, q_sl = lane & 3;
  const int j = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = j < d.ff;
  const int jc = valid ? j : (d.ff - 1);

  const int64_t row_bytes = slab_bytes / d.ff;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
  const uint8_t* wr[2] = {base + static_cast<int64_t>(jc) * row_bytes,
                          base + slab_bytes + static_cast<int64_t>(jc) * row_bytes};
  const float* xr = x + static_cast<int64_t>(r) * d.H;
  const int nb = d.H >> 7;

  float acc[2] = {0.0f, 0.0f};
  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    if (warp < rem) {
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + static_cast<int64_t>(b0 + warp) * 128 + lane * 4));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_x[warp])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int nbytes = rem * BB;
      const uint8_t* gsrc = wr[m] + static_cast<int64_t>(b0) * BB;
      for (int i = lane * 2; i < nbytes; i += 64)
        *reinterpret_cast<uint16_t*>(sm_w[warp] + i) = __ldg(reinterpret_cast<const uint16_t*>(gsrc + i));
      __syncwarp();

      float p = 0.0f;
      if (bi < rem) {
        const uint8_t* blk = sm_w[warp] + bi * BB;
        const float sc = quant::vtq::f16_to_f32(quant::vtq::rd_u16_le(blk));
        uint32_t mw[8];
        quant::vtq::decode_slice_canonical_smem<VTYPE>(blk + 2, q_sl, lane, sm_lut, mw);
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const int col = (st < 2) ? (16 * q_sl + 8 * st) : (64 + 16 * q_sl + 8 * (st - 2));
          float flo[4], fhi[4];
          quant::vtq::bytes4_to_f32x4(mw[2 * st], flo);
          quant::vtq::bytes4_to_f32x4(mw[2 * st + 1], fhi);
          const float4 x0 = *reinterpret_cast<const float4*>(&sm_x[bi][col]);
          const float4 x1 = *reinterpret_cast<const float4*>(&sm_x[bi][col + 4]);
          p = fmaf(flo[0], x0.x, p); p = fmaf(flo[1], x0.y, p); p = fmaf(flo[2], x0.z, p); p = fmaf(flo[3], x0.w, p);
          p = fmaf(fhi[0], x1.x, p); p = fmaf(fhi[1], x1.y, p); p = fmaf(fhi[2], x1.z, p); p = fmaf(fhi[3], x1.w, p);
        }
        p *= sc;
      }
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
      acc[m] += p;
      __syncwarp();
    }
    __syncthreads();
  }
  if (valid && lane == 0) hbuf[static_cast<int64_t>(cell) * d.ff + j] = silu_f(acc[0]) * acc[1];
}

template <int VTYPE>
__global__ void __launch_bounds__(256, 3)
vtq_expert_down2_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab,
                        int64_t down_row, const float* h, Dims d, float* out) {
  constexpr int BB = quant::vtq::Traits<VTYPE>::kBlockBytes;
  __shared__ quant::vtq::VtqSmemLut<VTYPE> sm_lut;
  __shared__ float sm_h[4][128];
  __shared__ uint8_t sm_w[8][4 * BB + 16];

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  quant::vtq::init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();
  const int bi = lane >> 2, q_sl = lane & 3;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < d.H;
  const int oc = valid ? o : (d.H - 1);

  const uint8_t* wrow = reinterpret_cast<const uint8_t*>(cell_ptr[cell]) + 2 * gu_slab + static_cast<int64_t>(oc) * down_row;
  const float* hr = h + static_cast<int64_t>(cell) * d.ff;
  const int nb = d.ff >> 7;

  float acc = 0.0f;
  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    if (warp < rem) {
      const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + static_cast<int64_t>(b0 + warp) * 128 + lane * 4));
      float v0 = hv.x, v1 = hv.y, v2 = hv.z, v3 = hv.w;
      quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_h[warp])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    const int nbytes = rem * BB;
    const uint8_t* gsrc = wrow + static_cast<int64_t>(b0) * BB;
    for (int i = lane * 2; i < nbytes; i += 64)
      *reinterpret_cast<uint16_t*>(sm_w[warp] + i) = __ldg(reinterpret_cast<const uint16_t*>(gsrc + i));
    __syncwarp();

    float p = 0.0f;
    if (bi < rem) {
      const uint8_t* blk = sm_w[warp] + bi * BB;
      const float sc = quant::vtq::f16_to_f32(quant::vtq::rd_u16_le(blk));
      uint32_t mw[8];
      quant::vtq::decode_slice_canonical_smem<VTYPE>(blk + 2, q_sl, lane, sm_lut, mw);
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const int col = (st < 2) ? (16 * q_sl + 8 * st) : (64 + 16 * q_sl + 8 * (st - 2));
        float flo[4], fhi[4];
        quant::vtq::bytes4_to_f32x4(mw[2 * st], flo);
        quant::vtq::bytes4_to_f32x4(mw[2 * st + 1], fhi);
        const float4 x0 = *reinterpret_cast<const float4*>(&sm_h[bi][col]);
        const float4 x1 = *reinterpret_cast<const float4*>(&sm_h[bi][col + 4]);
        p = fmaf(flo[0], x0.x, p); p = fmaf(flo[1], x0.y, p); p = fmaf(flo[2], x0.z, p); p = fmaf(flo[3], x0.w, p);
        p = fmaf(fhi[0], x1.x, p); p = fmaf(fhi[1], x1.y, p); p = fmaf(fhi[2], x1.z, p); p = fmaf(fhi[3], x1.w, p);
      }
      p *= sc;
    }
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
    acc += p;
    __syncthreads();
  }
  if (valid && lane == 0) out[static_cast<int64_t>(cell) * d.H + o] = acc;
}

// Pre-Swizzled Quadpair (QP) Exact FP32 Routed-Expert Kernels (1 warp = 8 rows simultaneously, 0 weight SMEM!)
template <int VTYPE>
__global__ void __launch_bounds__(128, 4)
vtq_expert_gate_up2_qp_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab_bytes,
                              const float* x, Dims d, float* hbuf) {
  constexpr int TB = quant::vtq::Traits<VTYPE>::kTileBytes;
  __shared__ float sm_x[128];
  __shared__ quant::vtq::VtqSmemCb sm_cb;

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  quant::vtq::init_vtq_smem_cb(sm_cb, tid);
  quant::vtq::VtqWarpCb<VTYPE> cb;
  cb.init(lane, &sm_cb);
  const int q = quant::vtq::lane_quadpair(lane);
  const int j = quant::vtq::lane_row(lane);
  const int mt = static_cast<int>(blockIdx.x) * 4 + warp;  // 4 warps x 8 rows = 32 rows/CTA
  const int row_out = mt * 8 + j;
  const bool valid_tile = (mt * 8 + 7) < d.ff;
  const int mt_c = (mt * 8 < d.ff) ? mt : 0;

  const int nb = d.H >> 7;
  const int64_t tile_row_b = static_cast<int64_t>(nb) * TB;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
  const uint8_t* tr[2] = {base + static_cast<int64_t>(mt_c) * tile_row_b,
                          base + slab_bytes + static_cast<int64_t>(mt_c) * tile_row_b};
  const float* xr = x + static_cast<int64_t>(r) * d.H;

  float acc[2] = {0.0f, 0.0f};
  for (int b = 0; b < nb; ++b) {
    if (warp == 0) {
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + static_cast<int64_t>(b) * 128 + lane * 4));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_x)[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    if (valid_tile) {
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        float sc;
        uint32_t mw[8];
        quant::vtq::vtq_load_decode_lane_qp<VTYPE, true>(tr[m] + static_cast<int64_t>(b) * TB, lane, cb, sc, mw);
        float p = 0.0f;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
          float flo[4], fhi[4];
          quant::vtq::bytes4_to_f32x4(mw[2 * st], flo);
          quant::vtq::bytes4_to_f32x4(mw[2 * st + 1], fhi);
          const float4 x0 = *reinterpret_cast<const float4*>(&sm_x[col]);
          const float4 x1 = *reinterpret_cast<const float4*>(&sm_x[col + 4]);
          p = fmaf(flo[0], x0.x, p); p = fmaf(flo[1], x0.y, p); p = fmaf(flo[2], x0.z, p); p = fmaf(flo[3], x0.w, p);
          p = fmaf(fhi[0], x1.x, p); p = fmaf(fhi[1], x1.y, p); p = fmaf(fhi[2], x1.z, p); p = fmaf(fhi[3], x1.w, p);
        }
        p *= sc;
        p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
        p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
        acc[m] += p;
      }
    }
    __syncthreads();
  }
  if (valid_tile && q == 0 && row_out < d.ff) {
    hbuf[static_cast<int64_t>(cell) * d.ff + row_out] = silu_f(acc[0]) * acc[1];
  }
}

template <int VTYPE>
__global__ void __launch_bounds__(128, 4)
vtq_expert_down2_qp_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab,
                           const float* h, Dims d, float* out) {
  constexpr int TB = quant::vtq::Traits<VTYPE>::kTileBytes;
  __shared__ float sm_h[128];
  __shared__ quant::vtq::VtqSmemCb sm_cb;

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  quant::vtq::init_vtq_smem_cb(sm_cb, tid);
  quant::vtq::VtqWarpCb<VTYPE> cb;
  cb.init(lane, &sm_cb);
  const int q = quant::vtq::lane_quadpair(lane);
  const int j = quant::vtq::lane_row(lane);
  const int mt = static_cast<int>(blockIdx.x) * 4 + warp;
  const int row_out = mt * 8 + j;
  const bool valid_tile = (mt * 8 + 7) < d.H;
  const int mt_c = (mt * 8 < d.H) ? mt : 0;

  const int nb = d.ff >> 7;
  const int64_t tile_row_b = static_cast<int64_t>(nb) * TB;
  const uint8_t* trow = reinterpret_cast<const uint8_t*>(cell_ptr[cell]) + 2 * gu_slab + static_cast<int64_t>(mt_c) * tile_row_b;
  const float* hr = h + static_cast<int64_t>(cell) * d.ff;

  float acc = 0.0f;
  for (int b = 0; b < nb; ++b) {
    if (warp == 0) {
      const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + static_cast<int64_t>(b) * 128 + lane * 4));
      float v0 = hv.x, v1 = hv.y, v2 = hv.z, v3 = hv.w;
      quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_h)[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    if (valid_tile) {
      float sc;
      uint32_t mw[8];
      quant::vtq::vtq_load_decode_lane_qp<VTYPE, true>(trow + static_cast<int64_t>(b) * TB, lane, cb, sc, mw);
      float p = 0.0f;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
        float flo[4], fhi[4];
        quant::vtq::bytes4_to_f32x4(mw[2 * st], flo);
        quant::vtq::bytes4_to_f32x4(mw[2 * st + 1], fhi);
        const float4 x0 = *reinterpret_cast<const float4*>(&sm_h[col]);
        const float4 x1 = *reinterpret_cast<const float4*>(&sm_h[col + 4]);
        p = fmaf(flo[0], x0.x, p); p = fmaf(flo[1], x0.y, p); p = fmaf(flo[2], x0.z, p); p = fmaf(flo[3], x0.w, p);
        p = fmaf(fhi[0], x1.x, p); p = fmaf(fhi[1], x1.y, p); p = fmaf(fhi[2], x1.z, p); p = fmaf(fhi[3], x1.w, p);
      }
      p *= sc;
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
      acc += p;
    }
    __syncthreads();
  }
  if (valid_tile && q == 0 && row_out < d.H) {
    out[static_cast<int64_t>(cell) * d.H + row_out] = acc;
  }
}


}  // namespace vx::kern::vtq_k
