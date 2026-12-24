#pragma once
// H=2048 only. The down projection has already deposited all 16 partial
// sums in the per-stream workspace. This launch replaces its cross-CTA
// counter and prepares the packed up-projection input at the same time.
template<int NP>
__global__ void __launch_bounds__(256, 4) vtq_hc_reduce_pack_kernel(
    const WindowHeader* hdr, int row_off, int rc, int slot, float* __restrict__ t320_off) {
  constexpr int M = 256, rows = 4 * NP;
  const int t = int(blockIdx.x), r = int(threadIdx.x);
  const int lane = r & 31, warp = r >> 5;
  const int n = hdr ? max(0, min(rc, hdr->n_rows - row_off)) : rc;
  float f = 0.f;
  if (t < n) {
    const float* ws = g_q8s_ws[slot] + t * M + r;
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) sum += __ldg(ws + k * rows * M);
    const float z = sum * 0.25f;
    f = __fdividef(z, 1.f + __expf(-z));
    t320_off[t * M + r] = f;
  }
  __shared__ float maxima[8], inv;
  float m = warp_max_pos_f32(fabsf(f));
  if (!lane) maxima[warp] = m;
  __syncthreads();
  if (!warp) {
    m = warp_max_pos_f32(lane < 8 ? maxima[lane] : 0.f);
    if (!lane) {
      int e = m > 0.f && isfinite(m) ? int(__float_as_uint(m) >> 23) - 126 : 0;
      e = max(-110, min(120, e));
      g_q8s_t320_scl[slot][t] = __uint_as_float(unsigned(127 + e - 14) << 23);
      inv = __uint_as_float(unsigned(127 + 14 - e) << 23);
    }
  }
  __syncthreads();
  const float y = f * inv;
  const __half hi = __float2half_rn(y);
  const __half lo = __float2half_rn(y - __half2float(hi));
  const int idx = (r >> 3) * (8 * NP * 8) + ((t >> 2) * 8 + (t & 3)) * 8 + (r & 7);
  __half* dst = g_q8s_t320_pack[slot];
  dst[idx] = hi;
  dst[idx + 32] = lo;
}

inline bool vtq_hc_reduce_on(int np) {
  static const int flag = [] {
    const char* s = std::getenv("VX_VTQ_HC_REDUCE");
    return (s && *s) ? std::atoi(s) : 4;
  }();
  return (flag & np) != 0;
}

template<int NP>
inline void vtq_hc_reduce_launch(const WindowHeader* hdr, int row_off, int rc, int slot, float eps,
      const uint8_t* wdn, const uint8_t* wup, const uint8_t* winj, int inj_type, int64_t inj_rb,
      const float* hyp, float* t, float* inj, float* mixed, bool ffn, bool clear, bool inject, cudaStream_t st,
      int ss4_row_off = 0) {
  constexpr int W = NP == 1 ? 4 : 8;
  constexpr int sm_down = (8 * NP) * (NP == 4 ? 136 : 520) * sizeof(__half);
  constexpr int sm_up = W * 8 * 4 * NP * sizeof(float);
  const int nblocks = 128 + (inject ? 16 : 0);
  if constexpr (NP == 4) {
    hc_down_q8s_r16_kernel<2048,true><<<nblocks,128,sm_down,st>>>(
        hdr,row_off,rc,slot,eps,wdn,winj,inj_type,inj_rb,hyp,t,inj,ffn,clear,ss4_row_off);
  } else {
    hc_down_q8s_tc_kernel<NP,16,2048,true><<<nblocks,128,sm_down,st>>>(
        hdr,row_off,rc,slot,eps,wdn,winj,inj_type,inj_rb,hyp,t,inj,ffn,clear,ss4_row_off);
  }
  vtq_hc_reduce_pack_kernel<NP><<<4*NP,256,0,st>>>(hdr,row_off,rc,slot,t);
  hc_up_q8s_tc_kernel<NP,W,true,2048><<<2048/(2*W),32*W,sm_up,st>>>(
      hdr,row_off,rc,slot,eps,wup,t,hyp,mixed,ffn,ss4_row_off);
}

// =================================================================================================
// Multi-Tile (R = 17..512, H = 2048) Single-Weight-Read SMEM-Cached Q8S HC Kernels
// - HI_ONLY=false: 0-ULP 22-bit hi+lo fixed-point split (exact / reproducible / R < 17 fallback)
// - HI_ONLY=true : 1-pass 8-tokens-per-MMA FP16 HMMA (4.19 MB @ R=256 -> 100% V100 6 MB L2 resident, 2x HMMA!)
// =================================================================================================
inline constexpr int kQ8sMtSlots = 2;
inline constexpr int kQ8sMtMaxRows = vx::multi::kSs4MaxRows;
static_assert(kQ8sMtMaxRows == 512, "kQ8sMtMaxRows must match kSs4MaxRows");
inline constexpr int kQ8sMtMaxTiles = kQ8sMtMaxRows / 16;  // 32
__device__ float g_q8s_ws_mt[kQ8sMtSlots][kQ8sMtMaxTiles * 16 * 16 * 256];
__device__ float g_q8s_ws_inj_mt[kQ8sMtSlots][kQ8sMtMaxTiles * 16 * 16 * 4];
__device__ __align__(16) __half g_q8s_t320_pack_mt[kQ8sMtSlots][kQ8sMtMaxTiles * 8192];
__device__ float g_q8s_t320_scl_mt[kQ8sMtSlots][kQ8sMtMaxRows];
__device__ __align__(16) __half g_q8s_xpack_mt[kQ8sMtSlots][kQ8sMtMaxTiles * 16 * 4 * 32 * 128];
__device__ float g_q8s_xscl_mt[kQ8sMtSlots][kQ8sMtMaxTiles * 16 * 16];

inline int& vtq_hc_mt_test_override_ref() {
  static int ov = -1;
  return ov;
}

inline bool vtq_hc_mt_on() {
  const int ov = vtq_hc_mt_test_override_ref();
  if (ov >= 0) return ov != 0;
  static const bool on = [] {
    const char* s = std::getenv("VX_VTQ_HC_MT");
    return (!s || !*s) ? true : (std::atoi(s) != 0);
  }();
  return on;
}

inline bool vtq_hc_mt_hi_on() {
  static const bool on = [] {
    const char* s = std::getenv("VX_HC_MT_HI");
    return (!s || !*s) ? true : (std::atoi(s) != 0);
  }();
  return on;
}

template <bool HI_ONLY>
__global__ void __launch_bounds__(128, 4) vtq_hc_quant_x_mt_kernel(
    const WindowHeader* hdr, int R, int slot, int slot_mt, float eps,
    const float* __restrict__ hyp4s, bool use_ffn_ss4, bool clear_ffn_ss4) {
  constexpr int H_DIM = 2048, K = 8192, C_BLKS = 8, WARPS = 4, SB_PER_S = 2;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int s = static_cast<int>(blockIdx.x);
  const int tile_t = static_cast<int>(blockIdx.y);
  if (clear_ffn_ss4 && !use_ffn_ss4 && s == 0 && tile_t == 0 && tid < 4 * C_BLKS) {
    g_q8s_ss4_ffn[slot][tid] = 0.f;
  }
  const int n_tot = hdr ? max(0, min(R, hdr->n_rows)) : R;
  const int row_off = tile_t * 16;
  const int n = min(16, n_tot - row_off);
  if (n <= 0) return;

  __shared__ float red[WARPS][16], inv[16], rv_st[16];
  const int sb0 = s * SB_PER_S, stream = sb0 / C_BLKS, k0 = sb0 * 256;
  const float* ss4_base = use_ffn_ss4 ? g_q8s_ss4_ffn[slot] : g_q8s_ss4[slot];
  const float* ss4_buf = ss4_base + static_cast<size_t>(row_off) * 4 * C_BLKS;
  const float* xs0 = hyp4s + static_cast<size_t>(row_off) * K + k0;

  if (tid < 16) {
    float tot = 0.f;
    if (tid < n) {
#pragma unroll
      for (int c = 0; c < C_BLKS; ++c) tot += ss4_buf[(tid * 4 + stream) * C_BLKS + c];
    }
    rv_st[tid] = (tid < n) ? rsqrtf(tot / static_cast<float>(H_DIM) + eps) : 0.f;
  }
  {
    float am[16] = {};
#pragma unroll
    for (int t = 0; t < 16; ++t) if (t < n) {
      const float4 v = __ldcs(reinterpret_cast<const float4*>(xs0 + static_cast<size_t>(t) * K) + tid);
      am[t] = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    }
#pragma unroll
    for (int t = 0; t < 16; ++t) { am[t] = warp_max_pos_f32(am[t]); if (lane == 0) red[warp][t] = am[t]; }
  }
  __syncthreads();
  if (tid < 16) {
    float m = fmaxf(fmaxf(red[0][tid], red[1][tid]), fmaxf(red[2][tid], red[3][tid]));
    int e = 0;
    if (m > 0.f && isfinite(m)) frexpf(m, &e);
    e = max(min(e, 120), -110);
    g_q8s_xscl_mt[slot_mt][(tile_t * 16 + s) * 16 + tid] = ldexpf(1.f, e - 14) * rv_st[tid];
    inv[tid] = ldexpf(1.f, 14 - e);
  }
  __syncthreads();

  constexpr size_t kChunkElems = HI_ONLY ? (16 * 128) : (32 * 128);
#pragma unroll
  for (int chunk = 0; chunk < 4; ++chunk) {
    const int k4_off = chunk * 32;
    __half* dst = g_q8s_xpack_mt[slot_mt] + (((static_cast<size_t>(tile_t) * 16 + s) * 4 + chunk) * kChunkElems);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int t = warp * 4 + j;
      const float4 v = (t < n) ? __ldcs(reinterpret_cast<const float4*>(xs0 + static_cast<size_t>(t) * K) + k4_off + lane)
                               : make_float4(0.f, 0.f, 0.f, 0.f);
      const float iv = inv[t], y0 = v.x * iv, y1 = v.y * iv, y2 = v.z * iv, y3 = v.w * iv;
      const __half2 h0 = __floats2half2_rn(y0, y1), h1 = __floats2half2_rn(y2, y3);
      uint2 uh;
      uh.x = *reinterpret_cast<const uint32_t*>(&h0);
      uh.y = *reinterpret_cast<const uint32_t*>(&h1);
      if constexpr (HI_ONLY) {
        *reinterpret_cast<uint2*>(dst + t * 128 + 4 * lane) = uh;
      } else {
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        const __half2 l0 = __floats2half2_rn(y0 - f0.x, y1 - f0.y), l1 = __floats2half2_rn(y2 - f1.x, y3 - f1.y);
        uint2 ul;
        ul.x = *reinterpret_cast<const uint32_t*>(&l0);
        ul.y = *reinterpret_cast<const uint32_t*>(&l1);
        *reinterpret_cast<uint2*>(dst + (8 * warp + j) * 128 + 4 * lane) = uh;
        *reinterpret_cast<uint2*>(dst + (8 * warp + 4 + j) * 128 + 4 * lane) = ul;
      }
    }
  }
}

template <bool HI_ONLY>
__global__ void __launch_bounds__(128, 3) hc_down_q8s_mt_kernel(
    const WindowHeader* hdr, int R, int slot, int slot_mt, float eps,
    const uint8_t* __restrict__ wdn_q8s, const uint8_t* __restrict__ winj, int inj_type, int64_t inj_rb,
    const float* __restrict__ hyp4s, bool use_ffn_ss4, bool clear_ffn_ss4) {
  constexpr int H_DIM = 2048, WARPS = 4, M_TILE = 32;
  constexpr int M = 256, K = 8192, C_BLKS = 8, NSB_DOWN = 32;
  constexpr int SB_BYTES = 272, DOWN_ROW_B = NSB_DOWN * SB_BYTES;
  constexpr int S_TPL = 16, main_blks = (M / M_TILE) * S_TPL;  // 128
  constexpr int S_INJ = 16, S_INJ_PER_ST = 4, KR_INJ = K / S_INJ;  // 512
  constexpr int SB_PER_S = 2;

  (void)clear_ffn_ss4;
  __shared__ __align__(16) uint8_t w_sm[32 * SB_PER_S * SB_BYTES];  // 17,408 B
  __shared__ float red[WARPS][16], rv_st[16];

  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int n_tot = hdr ? max(0, min(R, hdr->n_rows)) : R;
  const int act_tiles = (n_tot + 15) >> 4;
  if (act_tiles <= 0) return;

  const float* ss4_base = use_ffn_ss4 ? g_q8s_ss4_ffn[slot] : g_q8s_ss4[slot];

  if (static_cast<int>(blockIdx.x) >= main_blks) {
    const int si = static_cast<int>(blockIdx.x) - main_blks;
    const int st = si / S_INJ_PER_ST, c4_base = si * (KR_INJ / 4);
    float4* winj_sm = reinterpret_cast<float4*>(w_sm);
    for (int idx = tid; idx < 4 * (KR_INJ / 4); idx += 128) {
      const int ir = idx >> 7, off = idx & 127;
      const uint8_t* wr = winj + static_cast<int64_t>(ir) * inj_rb;
      winj_sm[idx] = load_inj_w4(wr, inj_type, c4_base + off);
    }
    __syncthreads();

    const int irow = warp;
    for (int tile_t = 0; tile_t < act_tiles; ++tile_t) {
      const int row_off = tile_t * 16;
      const int n = min(16, n_tot - row_off);
      if constexpr (HI_ONLY) {
        const float* xscl = g_q8s_xscl_mt[slot_mt] + (tile_t * 16 + si) * 16;
        float acc[16] = {};
#pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
          const float4 wv = winj_sm[irow * (KR_INJ / 4) + chunk * 32 + lane];
          const __half* xp = g_q8s_xpack_mt[slot_mt] +
                             (((static_cast<size_t>(tile_t) * 16 + si) * 4 + chunk) * (16 * 128)) + 4 * lane;
#pragma unroll
          for (int t = 0; t < 16; ++t) if (t < n) {
            const uint2 uh = __ldg(reinterpret_cast<const uint2*>(xp + t * 128));
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&uh.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&uh.y));
            acc[t] = fmaf(wv.x, f0.x, fmaf(wv.y, f0.y, fmaf(wv.z, f1.x, fmaf(wv.w, f1.y, acc[t]))));
          }
        }
#pragma unroll
        for (int t = 0; t < 16; ++t) {
          float v = acc[t];
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
          if (lane == 0) red[irow][t] = v;
        }
        __syncthreads();
        if (tid < 4 * n) {
          const int t = tid >> 2, r = tid & 3;
          g_q8s_ws_inj_mt[slot_mt][(tile_t * S_INJ + si) * 64 + t * 4 + r] = red[r][t] * __ldg(xscl + t);
        }
        if (tile_t + 1 < act_tiles) __syncthreads();
      } else {
        const float* ss4_buf = ss4_base + static_cast<size_t>(row_off) * 4 * C_BLKS;
        const float* hyp_tile = hyp4s + static_cast<size_t>(row_off) * K;
        if (tid < 16) {
          float tot = 0.f;
          if (tid < n) {
#pragma unroll
            for (int c = 0; c < C_BLKS; ++c) tot += ss4_buf[(tid * 4 + st) * C_BLKS + c];
          }
          rv_st[tid] = (tid < n) ? rsqrtf(tot / static_cast<float>(H_DIM) + eps) : 0.f;
        }
        __syncthreads();
        float acc[16] = {};
        for (int off = lane; off < KR_INJ / 4; off += 32) {
          const float4 wv = winj_sm[irow * (KR_INJ / 4) + off];
          const int c4 = c4_base + off;
#pragma unroll
          for (int t = 0; t < 16; ++t) if (t < n) {
            const float4 hv = __ldg(reinterpret_cast<const float4*>(hyp_tile + static_cast<size_t>(t) * K) + c4);
            acc[t] = fmaf(wv.x, hv.x, fmaf(wv.y, hv.y, fmaf(wv.z, hv.z, fmaf(wv.w, hv.w, acc[t]))));
          }
        }
#pragma unroll
        for (int t = 0; t < 16; ++t) {
          float v = acc[t];
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
          if (lane == 0) red[irow][t] = v;
        }
        __syncthreads();
        if (tid < 4 * n) {
          const int t = tid >> 2, r = tid & 3;
          g_q8s_ws_inj_mt[slot_mt][(tile_t * S_INJ + si) * 64 + t * 4 + r] = red[r][t] * rv_st[t];
        }
        if (tile_t + 1 < act_tiles) __syncthreads();
      }
    }
    return;
  }

  const int s = static_cast<int>(blockIdx.x) % S_TPL;
  const int tile = static_cast<int>(blockIdx.x) / S_TPL;
  const int sb0 = s * SB_PER_S;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4, rr = t4 + 4 * h;
  const int src0 = 4 * qp + (lane & 1) + 16 * h, src1 = src0 + 2;

  for (int idx4 = tid; idx4 < 32 * 34; idx4 += 128) {
    const int mr = idx4 / 34, c16 = idx4 % 34;
    const uint8_t* g_src = wdn_q8s + static_cast<int64_t>(tile * M_TILE + mr) * DOWN_ROW_B +
                           static_cast<int64_t>(sb0) * SB_BYTES + c16 * 16;
    *reinterpret_cast<uint4*>(w_sm + idx4 * 16) = wld(reinterpret_cast<const uint4*>(g_src));
  }
  __syncthreads();

  const int row0 = tile * M_TILE + warp * 8;
  const uint8_t* wrow = w_sm + (warp * 8 + rr) * (SB_PER_S * SB_BYTES);
  const uint4 d8_0 = *reinterpret_cast<const uint4*>(wrow + 256);
  const uint4 d8_1 = *reinterpret_cast<const uint4*>(wrow + SB_BYTES + 256);

  constexpr int kPMax = HI_ONLY ? 2 : 4;
  constexpr size_t kChunkElems = HI_ONLY ? (16 * 128) : (32 * 128);

  for (int tile_t = 0; tile_t < act_tiles; ++tile_t) {
    const int row_off = tile_t * 16;
    const int n = min(16, n_tot - row_off);
    float acc[kPMax][8] = {};
#pragma unroll
    for (int isb = 0; isb < SB_PER_S; ++isb) {
      const uint8_t* sb_ptr = wrow + isb * SB_BYTES;
      const uint4 d8 = (isb == 0) ? d8_0 : d8_1;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int chunk = isb * 2 + hf;
        const __half* xl = g_q8s_xpack_mt[slot_mt] +
                           (((static_cast<size_t>(tile_t) * 16 + s) * 4 + chunk) * kChunkElems) +
                           rr * 128 + 8 * qp;
        const uint8_t* hptr = sb_ptr + hf * 128;
        uint2 q_cur = reinterpret_cast<const uint2*>(hptr)[qp];
#pragma unroll
        for (int lb = 0; lb < 4; ++lb) {
          uint2 q_nxt;
          if (lb + 1 < 4) q_nxt = reinterpret_cast<const uint2*>(hptr + (lb + 1) * 32)[qp];
          const int b = hf * 4 + lb;
          const uint32_t pair = (b < 2) ? d8.x : (b < 4 ? d8.y : (b < 6 ? d8.z : d8.w));
          const float d = f16f((b & 1) ? (pair >> 16) : (pair & 0xffffu));
          const float s0 = __shfl_sync(0xffffffffu, d, src0), s1 = __shfl_sync(0xffffffffu, d, src1);
          const uint32_t q0 = q_cur.x ^ 0x80808080u, q1 = q_cur.y ^ 0x80808080u;
          const uint32_t a0 = tc2_code2(q0, 0x4140u, 0x64806480u), a1 = tc2_code2(q0, 0x4342u, 0x64806480u);
          const uint32_t a2 = tc2_code2(q1, 0x4140u, 0x64806480u), a3 = tc2_code2(q1, 0x4342u, 0x64806480u);
          Tc2A8 A;
          tc2_prep_a8(A, a0, a1, a2, a3);
          const int col = lb * 32;
#pragma unroll
          for (int p = 0; p < kPMax; ++p) {
            const uint4 bb = __ldg(reinterpret_cast<const uint4*>(xl + (8 * p) * 128 + col));
            Tc2Acc ca;
            tc2_mma_zero(ca);
            tc2_mma2_acc(ca, A, bb.x, bb.y, bb.z, bb.w);
            float cs[8];
            tc2_mma_unpack(cs, ca);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[p][i] = fmaf(cs[i], (i & 2) ? s1 : s0, acc[p][i]);
          }
          q_cur = q_nxt;
        }
      }
    }

    float* ws = g_q8s_ws_mt[slot_mt] + static_cast<size_t>(tile_t) * (S_TPL * 16 * M);
    const float* tscl_base = g_q8s_xscl_mt[slot_mt] + (tile_t * 16 + s) * 16;
#pragma unroll
    for (int p = 0; p < kPMax; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
        acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
      }
      if (qp == 0) {
        if constexpr (HI_ONLY) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int r = row0 + (lane & 1) + (i & 2) + 4 * h;
            const int t = 8 * p + (i & 4) + (lane & 2) + (i & 1);
            if (t < n) ws[(static_cast<int64_t>(s) * 16 + t) * M + r] = __fmul_rn(acc[p][i], __ldg(tscl_base + t));
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) if (!(i & 4)) {
            const int r = row0 + (lane & 1) + (i & 2) + 4 * h, t = 4 * p + (lane & 2) + (i & 1);
            if (t < n) ws[(static_cast<int64_t>(s) * 16 + t) * M + r] = __fmul_rn(acc[p][i] + acc[p][i + 4], __ldg(tscl_base + t));
          }
        }
      }
    }
  }
}

template <bool HI_ONLY>
__global__ void __launch_bounds__(256, 4) vtq_hc_reduce_pack_mt_kernel(
    const WindowHeader* hdr, int R, int slot_mt, float* __restrict__ t320, int ldt,
    float* __restrict__ inj, bool has_inject) {
  constexpr int M = 256, NP = 4;
  const int row_idx = static_cast<int>(blockIdx.x), r = static_cast<int>(threadIdx.x);
  const int tile_t = row_idx >> 4, t = row_idx & 15;
  const int lane = r & 31, warp = r >> 5;
  const int n_tot = hdr ? max(0, min(R, hdr->n_rows)) : R;
  const int act_tiles = (n_tot + 15) >> 4;
  if (tile_t >= act_tiles) return;

  float f = 0.f;
  if (row_idx < n_tot) {
    const float* ws = g_q8s_ws_mt[slot_mt] + static_cast<size_t>(tile_t) * (16 * 16 * M) + t * M + r;
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) sum += __ldg(ws + k * 16 * M);
    const float z = sum * 0.25f;
    f = __fdividef(z, 1.f + __expf(-z));
    t320[static_cast<size_t>(row_idx) * static_cast<size_t>(ldt) + r] = f;
    if (has_inject && inj && r < 4) {
      const float* wsi = g_q8s_ws_inj_mt[slot_mt] + static_cast<size_t>(tile_t) * (16 * 64) + t * 4 + r;
      float tot_i = 0.f;
#pragma unroll
      for (int k = 0; k < 16; ++k) tot_i += __ldg(wsi + k * 64);
      const float zi = tot_i * 0.25f;
      inj[static_cast<size_t>(row_idx) * 4 + r] = __fdividef(2.f, 1.f + __expf(-zi));
    }
  }
  __shared__ float maxima[8], inv;
  float m = warp_max_pos_f32(fabsf(f));
  if (!lane) maxima[warp] = m;
  __syncthreads();
  if (!warp) {
    m = warp_max_pos_f32(lane < 8 ? maxima[lane] : 0.f);
    if (!lane) {
      int e = m > 0.f && isfinite(m) ? int(__float_as_uint(m) >> 23) - 126 : 0;
      e = max(-110, min(120, e));
      g_q8s_t320_scl_mt[slot_mt][row_idx] = __uint_as_float(unsigned(127 + e - 14) << 23);
      inv = __uint_as_float(unsigned(127 + 14 - e) << 23);
    }
  }
  __syncthreads();
  const float y = f * inv;
  const __half hi = __float2half_rn(y);
  if constexpr (HI_ONLY) {
    const int idx = (r >> 3) * (16 * 8) + t * 8 + (r & 7);
    __half* dst = g_q8s_t320_pack_mt[slot_mt] + static_cast<size_t>(tile_t) * 4096;
    dst[idx] = hi;
  } else {
    const __half lo = __float2half_rn(y - __half2float(hi));
    const int idx = (r >> 3) * (8 * NP * 8) + ((t >> 2) * 8 + (t & 3)) * 8 + (r & 7);
    __half* dst = g_q8s_t320_pack_mt[slot_mt] + static_cast<size_t>(tile_t) * 8192;
    dst[idx] = hi;
    dst[idx + 32] = lo;
  }
}

template <bool HI_ONLY>
__global__ void __launch_bounds__(256, 2) hc_up_q8s_mt_kernel(
    const WindowHeader* hdr, int R, int slot, int slot_mt, float eps,
    const uint8_t* __restrict__ wup_q8s, const float* __restrict__ hyp4s, float* __restrict__ mixed,
    bool use_ffn_ss4) {
  constexpr int NP = 4, WARPS = 8, THREADS = 256, H = 2048, K = 256;
  constexpr int C_BLKS = 8, NB = 8, ROW_B = 272, NT = 2;

  __shared__ __align__(16) uint8_t w_sm[4 * 16 * ROW_B];  // 17,408 B
  __shared__ float mw_sm[WARPS * 8 * (4 * NP)];           // 4,096 B
  __shared__ float rv_sh[4 * NP][4];                      // 256 B

  const int n_tot = hdr ? max(0, min(R, hdr->n_rows)) : R;
  const int act_tiles = (n_tot + 15) >> 4;
  if (act_tiles <= 0) return;

  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int qp = (lane & 15) >> 2, t4 = lane & 3, h = lane >> 4, rr = t4 + 4 * h;
  const int src0 = 4 * qp + (lane & 1) + 16 * h, src1 = src0 + 2;
  const int ws_id = warp & 3, sub_t = warp >> 2;

  for (int idx4 = tid; idx4 < 4 * 272; idx4 += THREADS) {
    const int s_st = idx4 / 272, rem4 = idx4 % 272;
    const uint8_t* g_src = wup_q8s +
                           static_cast<int64_t>(s_st * H + static_cast<int>(blockIdx.x) * 16) * ROW_B +
                           rem4 * 16;
    *reinterpret_cast<uint4*>(w_sm + idx4 * 16) = wld(reinterpret_cast<const uint4*>(g_src));
  }
  __syncthreads();

  const uint8_t* wrow = w_sm + (ws_id * 16 + sub_t * 8 + rr) * ROW_B;
  const uint4 d8 = *reinterpret_cast<const uint4*>(wrow + K);
  const float* ss4_base = use_ffn_ss4 ? g_q8s_ss4_ffn[slot] : g_q8s_ss4[slot];

  for (int tile_t = 0; tile_t < act_tiles; ++tile_t) {
    const int row_off = tile_t * 16;
    const int n = min(16, n_tot - row_off);
    const float* ss4_buf = ss4_base + static_cast<size_t>(row_off) * 4 * C_BLKS;

    if (tid < 16 * NP) {
      const int t = tid >> 2, st = tid & 3;
      float tot = 0.f;
      if (t < n) {
#pragma unroll
        for (int c = 0; c < C_BLKS; ++c) tot += ss4_buf[(t * 4 + st) * C_BLKS + c];
      }
      rv_sh[t][st] = (t < n) ? (rsqrtf(tot / static_cast<float>(H) + eps) * 0.25f) : 0.f;
    }
    __syncthreads();

    const float* tscl = g_q8s_t320_scl_mt[slot_mt] + row_off;
    if constexpr (HI_ONLY) {
      const __half* tpack = g_q8s_t320_pack_mt[slot_mt] + static_cast<size_t>(tile_t) * 4096 +
                            static_cast<size_t>(qp) * (16 * 8) + rr * 8;
      float acc2[2][8] = {};
      uint2 q_cur = reinterpret_cast<const uint2*>(wrow)[qp];
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        uint2 q_nxt;
        if (b + 1 < NB) q_nxt = reinterpret_cast<const uint2*>(wrow + (b + 1) * 32)[qp];
        const uint32_t pair = (b < 2) ? d8.x : (b < 4 ? d8.y : (b < 6 ? d8.z : d8.w));
        const float d = f16f((b & 1) ? (pair >> 16) : (pair & 0xffffu));
        const float s0 = __shfl_sync(0xffffffffu, d, src0), s1 = __shfl_sync(0xffffffffu, d, src1);
        const uint32_t q0 = q_cur.x ^ 0x80808080u, q1 = q_cur.y ^ 0x80808080u;
        const uint32_t a0 = tc2_code2(q0, 0x4140u, 0x64806480u), a1 = tc2_code2(q0, 0x4342u, 0x64806480u);
        const uint32_t a2 = tc2_code2(q1, 0x4140u, 0x64806480u), a3 = tc2_code2(q1, 0x4342u, 0x64806480u);
        Tc2A8 A;
        tc2_prep_a8(A, a0, a1, a2, a3);
        const __half* xg = tpack + static_cast<size_t>(b) * (4 * 16 * 8);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const uint4 bb = __ldg(reinterpret_cast<const uint4*>(xg + (8 * p) * 8));
          Tc2Acc ca;
          tc2_mma_zero(ca);
          tc2_mma2_acc(ca, A, bb.x, bb.y, bb.z, bb.w);
          float cs[8];
          tc2_mma_unpack(cs, ca);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc2[p][i] = fmaf(cs[i], (i & 2) ? s1 : s0, acc2[p][i]);
        }
        q_cur = q_nxt;
      }
#pragma unroll
      for (int p = 0; p < 2; ++p) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc2[p][i] += __shfl_xor_sync(0xffffffffu, acc2[p][i], 4);
          acc2[p][i] += __shfl_xor_sync(0xffffffffu, acc2[p][i], 8);
        }
        if (qp == 0) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int r = (lane & 1) + (i & 2) + 4 * h;
            const int t = 8 * p + (i & 4) + (lane & 2) + (i & 1);
            const float sv = __ldg(tscl + t);
            mw_sm[((sub_t * 4 + ws_id) * 8 + r) * (4 * NP) + t] = __fmul_rn(acc2[p][i], sv);
          }
        }
      }
    } else {
      const __half* tpack = g_q8s_t320_pack_mt[slot_mt] + static_cast<size_t>(tile_t) * 8192 +
                            static_cast<size_t>(qp) * (8 * NP * 8) + rr * 8;
#pragma unroll 1
      for (int p_half = 0; p_half < 2; ++p_half) {
        float acc2[2][8] = {};
        uint2 q_cur = reinterpret_cast<const uint2*>(wrow)[qp];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
          uint2 q_nxt;
          if (b + 1 < NB) q_nxt = reinterpret_cast<const uint2*>(wrow + (b + 1) * 32)[qp];
          const uint32_t pair = (b < 2) ? d8.x : (b < 4 ? d8.y : (b < 6 ? d8.z : d8.w));
          const float d = f16f((b & 1) ? (pair >> 16) : (pair & 0xffffu));
          const float s0 = __shfl_sync(0xffffffffu, d, src0), s1 = __shfl_sync(0xffffffffu, d, src1);
          const uint32_t q0 = q_cur.x ^ 0x80808080u, q1 = q_cur.y ^ 0x80808080u;
          const uint32_t a0 = tc2_code2(q0, 0x4140u, 0x64806480u), a1 = tc2_code2(q0, 0x4342u, 0x64806480u);
          const uint32_t a2 = tc2_code2(q1, 0x4140u, 0x64806480u), a3 = tc2_code2(q1, 0x4342u, 0x64806480u);
          Tc2A8 A;
          tc2_prep_a8(A, a0, a1, a2, a3);
          const __half* xg = tpack + static_cast<size_t>(b) * (4 * 8 * NP * 8) + (16 * p_half) * 8;
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            const uint4 bb = __ldg(reinterpret_cast<const uint4*>(xg + (8 * p) * 8));
            Tc2Acc ca;
            tc2_mma_zero(ca);
            tc2_mma2_acc(ca, A, bb.x, bb.y, bb.z, bb.w);
            float cs[8];
            tc2_mma_unpack(cs, ca);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc2[p][i] = fmaf(cs[i], (i & 2) ? s1 : s0, acc2[p][i]);
          }
          q_cur = q_nxt;
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc2[p][i] += __shfl_xor_sync(0xffffffffu, acc2[p][i], 4);
            acc2[p][i] += __shfl_xor_sync(0xffffffffu, acc2[p][i], 8);
          }
          if (qp == 0) {
            const int p_full = 2 * p_half + p;
#pragma unroll
            for (int i = 0; i < 8; ++i) if (!(i & 4)) {
              const int r = (lane & 1) + (i & 2) + 4 * h, t = 4 * p_full + (lane & 2) + (i & 1);
              const float sv = __ldg(tscl + t);
              mw_sm[((sub_t * 4 + ws_id) * 8 + r) * (4 * NP) + t] = __fmul_rn(acc2[p][i] + acc2[p][i + 4], sv);
            }
          }
        }
      }
    }
    __syncthreads();

    const float* hyp_tile = hyp4s + static_cast<size_t>(row_off) * 4 * H;
    float* mixed_tile = mixed + static_cast<size_t>(row_off) * H;
    for (int idx = tid; idx < NT * 8 * n; idx += THREADS) {
      const int t = idx / (NT * 8), rem = idx % (NT * 8), st_i = rem >> 3, r = rem & 7;
      const int gi = (static_cast<int>(blockIdx.x) * NT + st_i) * 8 + r;
      float m = 0.f;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float mw = mw_sm[((st_i * 4 + s) * 8 + r) * (4 * NP) + t];
        m = fmaf(__fdividef(1.f, 1.f + __expf(-mw)) * rv_sh[t][s],
                 __ldcs(hyp_tile + (static_cast<size_t>(t) * 4 + s) * H + gi), m);
      }
      mixed_tile[static_cast<size_t>(t) * H + gi] = m;
    }
    if (tile_t + 1 < act_tiles) __syncthreads();
  }
}

inline void init_hc_q8s_mt_carveout(cudaStream_t st = nullptr) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
  static std::atomic<uint8_t> s_done[64] = {};
  if (s_done[dev].load(std::memory_order_relaxed)) return;
  if (st) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return;
  }
  (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(&hc_down_q8s_mt_kernel<false>),
                             cudaFuncAttributePreferredSharedMemoryCarveout, 75);
  (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(&hc_down_q8s_mt_kernel<true>),
                             cudaFuncAttributePreferredSharedMemoryCarveout, 75);
  (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(&hc_up_q8s_mt_kernel<false>),
                             cudaFuncAttributePreferredSharedMemoryCarveout, 75);
  (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(&hc_up_q8s_mt_kernel<true>),
                             cudaFuncAttributePreferredSharedMemoryCarveout, 75);
  s_done[dev].store(1u, std::memory_order_relaxed);
}

inline void vtq_hc_reduce_mt_launch(
    const WindowHeader* hdr, int R, int slot, float eps,
    const uint8_t* wdn, const uint8_t* wup, const uint8_t* winj, int inj_type, int64_t inj_rb,
    const float* hyp, float* t320, int ldt, float* inj, float* mixed,
    bool ffn, bool clear, bool inject, cudaStream_t st, bool allow_hi_only = false) {
  init_hc_q8s_mt_carveout(st);
  if (slot < 0 || slot >= kQ8sMtSlots) return;
  const int slot_mt = slot;
  const unsigned act_tiles_host = static_cast<unsigned>((R + 15) >> 4);
  const unsigned nblocks = static_cast<unsigned>(128 + (inject ? 16 : 0));
  if (allow_hi_only && vtq_hc_mt_hi_on()) {
    vtq_hc_quant_x_mt_kernel<true><<<dim3(16u, act_tiles_host), 128, 0, st>>>(
        hdr, R, slot, slot_mt, eps, hyp, ffn, clear);
    hc_down_q8s_mt_kernel<true><<<nblocks, 128, 0, st>>>(
        hdr, R, slot, slot_mt, eps, wdn, winj, inj_type, inj_rb, hyp, ffn, false);
    vtq_hc_reduce_pack_mt_kernel<true><<<act_tiles_host * 16u, 256, 0, st>>>(
        hdr, R, slot_mt, t320, ldt, inj, inject);
    hc_up_q8s_mt_kernel<true><<<128u, 256, 0, st>>>(
        hdr, R, slot, slot_mt, eps, wup, hyp, mixed, ffn);
  } else {
    vtq_hc_quant_x_mt_kernel<false><<<dim3(16u, act_tiles_host), 128, 0, st>>>(
        hdr, R, slot, slot_mt, eps, hyp, ffn, clear);
    hc_down_q8s_mt_kernel<false><<<nblocks, 128, 0, st>>>(
        hdr, R, slot, slot_mt, eps, wdn, winj, inj_type, inj_rb, hyp, ffn, false);
    vtq_hc_reduce_pack_mt_kernel<false><<<act_tiles_host * 16u, 256, 0, st>>>(
        hdr, R, slot_mt, t320, ldt, inj, inject);
    hc_up_q8s_mt_kernel<false><<<128u, 256, 0, st>>>(
        hdr, R, slot, slot_mt, eps, wup, hyp, mixed, ffn);
  }
}

