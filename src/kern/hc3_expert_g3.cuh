#pragma once
// hc3_expert_g3.cuh - gate/up for the NL3 formats (ggml types 51 NL3_32, 52 NL3_16, 53 NL3_8; grid-free 3-bit).
// Included from kern/hc3_expert.cuh only (uses hc3's GulAct, gul_first_unit, Layout, GRP_NC, block_q8_1, and dp4a).
// Provenance: VoltaXceed (MIT, VoltaXceed). GPU decode matches the NL3 reference decoder
// bit-for-bit across all L4 test blobs (gate/up <= 1e-5 vs fp64 reference). Built on the hc3
// gulop_kernel (weighted split, 16-lane subwarp per row, 5 items per lane, x staged in smem, one decode per unit shared by the
// unit's entries); only the decode differs.
// Format: value = (f32(d) f32(1 + 2m)) (f32(T[c]) / 127); d fp16 per 256 values,
// m a 4-bit odd multiplier per GR values (GR 32 / 16 / 8), c 3 bits per value, T one fixed int8 table per variant.
// Storage = L4 4-row group lane layout (4-row groups of GB bytes):
//   W  [i][j < 3][t] x 16 B : lane chunk bytes 0..47     T8 3072 + 128 i + 8 t : chunk 48..55     T4 3584 + 64 i + 4 t : 56..59
//   d  3840 + 20 i + 10 h + 2 j (h = t >> 3)
//   m  3920 + NL3_32: 40 i + 5 (4 h + p) + j (lane pair p = (t & 7) >> 1, low nibble = the even lane)
//               NL3_16: 80 i + 5 t + j (low nibble = values 0..15)   NL3_8: 160 i + 10 t + 2 j + b (byte b: values 16 b.. in 8s)
// Lane chunk of item j (row item k = t + 8 {0, 4, 8, 2, 6}[j]): L0 / L1 at 8 j / 8 j + 4 (value v at bits 4 (v & 7) + 2 (v >> 3 & 1)),
// H at 40 + 4 j (value v at bit 4 (v & 7) + (v >> 3)). Decode of 8 values: sel = (L & 0x33333333) | (H & 0x44444444) after the
// shifts, PRMT(t0, t1, sel) and PRMT(t0, t1, sel >> 16) -> two int8 words of gulop's x order (selector bit 3 always 0).
// Integer step: per quarter / half / item dp4a sums x (1 + 2m), exact in int32; acc += (d dx) sumi as gulop; row sum x 1/127.
// Row-sum order: per entry the same item order, s / s16 split and xor tree for every n (1..4) and every R bucket, so an entry's
// gate / up bits do not depend on the window it is in (batch invariant).

#include "kern/nl3_shfl_lut.cuh"

namespace vx::kern::hc3 {
namespace g3 {

__host__ __device__ constexpr uint32_t pk4(int a, int b, int c, int d) {
  return (uint32_t) (uint8_t) a | ((uint32_t) (uint8_t) b << 8) | ((uint32_t) (uint8_t) c << 16) | ((uint32_t) (uint8_t) d << 24);
}
inline constexpr int kT8 = 3072, kT4 = 3584, kDD = 3840, kCC = 3920;
template <int GR> struct Fmt3;
template <> struct Fmt3<32> {
  static constexpr int GB = 4080;
  static constexpr uint32_t t0 = pk4(-108, -68, -38, -12), t1 = pk4(12, 38, 68, 108);
  struct W { int g[8]; int ls; float dw; };
};
template <> struct Fmt3<16> {
  static constexpr int GB = 4240;
  static constexpr uint32_t t0 = pk4(-113, -72, -41, -13), t1 = pk4(13, 41, 72, 113);
  struct W { int g[8]; int ls0, ls1; float dw; };
};
template <> struct Fmt3<8> {
  static constexpr int GB = 4560;
  static constexpr uint32_t t0 = pk4(-115, -75, -43, -14), t1 = pk4(14, 43, 75, 115);
  struct W { int g[8]; int ls[4]; float dw; };
};
template <int GR> __host__ __device__ constexpr int cc_off(int i, int t) {  // the lane's multiplier bytes in its 4-row group
  return GR == 32 ? kCC + i * 40 + (4 * (t >> 3) + ((t & 7) >> 1)) * 5 : GR == 16 ? kCC + i * 80 + 5 * t : kCC + i * 160 + 10 * t;
}
__host__ __device__ constexpr int kbx(int j) { return j == 0 ? 0 : j == 1 ? 4 : j == 2 ? 8 : j == 3 ? 2 : 6; }  // gop_raw5's kbx

__device__ __forceinline__ uint4 ld128(const void* p) {  // evict-first, matching gulop's weight loads
  uint4 v;
  asm("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 ld64(const void* p) {
  uint2 v;
  asm("ld.global.cs.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t ld32(const void* p) {
  uint32_t v;
  asm("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

// one lane's raw words of one row: loaded and decoded per unit, never held across units (no double buffer)
struct Raw { uint4 w[3]; uint2 t8; uint32_t t4, d0, d1, d2, c0, c1, c2; };  // c2: NL3_8 only
template <int GR>
__device__ __forceinline__ void load(const uint8_t* mat, int r, int t, Raw& X) {
  const uint8_t* gb = mat + (size_t) (r >> 2) * Fmt3<GR>::GB;
  const int i = r & 3, h = t >> 3;
#pragma unroll
  for (int j = 0; j < 3; ++j) X.w[j] = ld128(gb + ((i * 3 + j) * 16 + t) * 16);
  X.t8 = ld64(gb + kT8 + i * 128 + 8 * t);
  X.t4 = ld32(gb + kT4 + i * 64 + 4 * t);
  const uint8_t* d4 = gb + kDD + i * 20 + h * 8;  // h 1: its 10 B start 2 B into this word
  X.d0 = ld32(d4), X.d1 = ld32(d4 + 4), X.d2 = ld32(d4 + 8);
  const uint8_t* c4 = gb + (cc_off<GR>(i, t) & ~3);
  X.c0 = ld32(c4), X.c1 = ld32(c4 + 4);
  if constexpr (GR == 8) X.c2 = ld32(c4 + 8);
}
__device__ __forceinline__ void words(uint32_t L0, uint32_t L1, uint32_t H, uint32_t t0, uint32_t t1, int (&g)[8]) {
  const vx::kern::lut::Nl3PrmtLut8 lut{t0, t1};
  lut.decode8(L0, H << 2, g[0], g[1]);      // values 0..7
  lut.decode8(L0 >> 2, H << 1, g[2], g[3]); // 8..15
  lut.decode8(L1, H, g[4], g[5]);           // 16..23
  lut.decode8(L1 >> 2, H >> 1, g[6], g[7]); // 24..31
}
__device__ __forceinline__ uint32_t wc(const uint4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }
template <int GR>
__device__ __forceinline__ typename Fmt3<GR>::W dec(const Raw& X, int t, int j) {
  typename Fmt3<GR>::W r;
  const uint32_t L0 = wc(X.w[j >> 1], 2 * (j & 1)), L1 = wc(X.w[j >> 1], 2 * (j & 1) + 1);
  const uint32_t H = j == 0 ? X.w[2].z : j == 1 ? X.w[2].w : j == 2 ? X.t8.x : j == 3 ? X.t8.y : X.t4;
  words(L0, L1, H, Fmt3<GR>::t0, Fmt3<GR>::t1, r.g);
  const uint32_t dsh = (t >> 3) ? 16u : 0u;
  const uint32_t e = j < 2 ? __funnelshift_r(X.d0, X.d1, dsh) : j < 4 ? __funnelshift_r(X.d1, X.d2, dsh) : X.d2 >> dsh;
  r.dw = __half2float(__ushort_as_half((unsigned short) (e >> (16 * (j & 1)))));
  const uint32_t csh = (uint32_t) (cc_off<GR>(0, t) & 3) * 8;  // the row offset 40 i / 80 i / 160 i keeps the offset & 3
  if constexpr (GR == 8) {  // item j: 2 bytes at window byte (offset & 3) + 2 j
    const uint32_t a = __funnelshift_r(X.c0, X.c1, csh), b = __funnelshift_r(X.c1, X.c2, csh);
    const uint32_t cw = j == 0 ? a : j == 1 ? a >> 16 : j == 2 ? b : j == 3 ? b >> 16 : X.c2 >> csh;
#pragma unroll
    for (int q = 0; q < 4; ++q) r.ls[q] = 1 + 2 * (int) ((cw >> (4 * q)) & 15u);
  } else {
    const uint32_t cb = j < 4 ? (__funnelshift_r(X.c0, X.c1, csh) >> (8 * j)) & 0xFFu : (X.c1 >> csh) & 0xFFu;
    if constexpr (GR == 32) {
      r.ls = 1 + 2 * (int) ((cb >> (4 * (t & 1))) & 15u);
    } else {
      r.ls0 = 1 + 2 * (int) (cb & 15u);
      r.ls1 = 1 + 2 * (int) (cb >> 4);
    }
  }
  return r;
}
__device__ __forceinline__ void imma_16832_s8(int (&d)[4], const int (&a)[4], const int (&b)[2]) {
  d[0] = 0;
  d[1] = 0;
  d[2] = 0;
  d[3] = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  vx::gpu::mma_m16n8k32_s32_s8(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b[0], b[1]);
#else
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int src_a = 4 * g + k;
    const int src_b0 = 4 * (2 * t) + k;
    const int src_b1 = 4 * (2 * t + 1) + k;
    const int a0_k = __shfl_sync(0xffffffffu, a[0], src_a);
    const int a1_k = __shfl_sync(0xffffffffu, a[1], src_a);
    const int a2_k = __shfl_sync(0xffffffffu, a[2], src_a);
    const int a3_k = __shfl_sync(0xffffffffu, a[3], src_a);
    const int b00_k = __shfl_sync(0xffffffffu, b[0], src_b0);
    const int b01_k = __shfl_sync(0xffffffffu, b[1], src_b0);
    const int b10_k = __shfl_sync(0xffffffffu, b[0], src_b1);
    const int b11_k = __shfl_sync(0xffffffffu, b[1], src_b1);
    d[0] = ggml_cuda_dp4a(a0_k, b00_k, ggml_cuda_dp4a(a2_k, b01_k, d[0]));
    d[1] = ggml_cuda_dp4a(a0_k, b10_k, ggml_cuda_dp4a(a2_k, b11_k, d[1]));
    d[2] = ggml_cuda_dp4a(a1_k, b00_k, ggml_cuda_dp4a(a3_k, b01_k, d[2]));
    d[3] = ggml_cuda_dp4a(a1_k, b10_k, ggml_cuda_dp4a(a3_k, b11_k, d[3]));
  }
#endif
}
template <int GR> __device__ __forceinline__ int sumi(const typename Fmt3<GR>::W& r, const int (&x)[8]) {
  if constexpr (GR == 32) {
    int s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) s = ggml_cuda_dp4a(r.g[j], x[j], s);
    return s * r.ls;
  } else if constexpr (GR == 16) {
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) s0 = ggml_cuda_dp4a(r.g[j], x[j], s0);
#pragma unroll
    for (int j = 4; j < 8; ++j) s1 = ggml_cuda_dp4a(r.g[j], x[j], s1);
    return s0 * r.ls0 + s1 * r.ls1;
  } else {
    int s = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) s += ggml_cuda_dp4a(r.g[2 * q + 1], x[2 * q + 1], ggml_cuda_dp4a(r.g[2 * q], x[2 * q], 0)) * r.ls[q];
    return s;
  }
}
// gop_row's per-entry arithmetic, item order and xor tree; the row sum x 1/127 at the end
template <int GR, int NC, int LIMBS>
__device__ __forceinline__ void row(const Raw& X, const uint8_t* xbuf, int t, float (&s)[NC], int n_active = NC) {
  float s16[NC];
#pragma unroll
  for (int c = 0; c < NC; ++c) { s[c] = 0.0f; s16[c] = 0.0f; }
  auto item = [&](int j, int k, float (&acc)[NC]) {
    const typename Fmt3<GR>::W w = dec<GR>(X, t, j);
    auto step_c = [&](int c) {
      int x[8];
      float dlo;
      GulAct::words(xbuf, c, k, x, dlo);
      acc[c] = __fmaf_rn(__fmul_rn(w.dw, dlo), __int2float_rn(sumi<GR>(w, x)), acc[c]);
      if constexpr (LIMBS == 2) {
        GulAct::words(xbuf + GulAct::bytes, c, k, x, dlo);
        acc[c] = __fmaf_rn(__fmul_rn(w.dw, dlo), __int2float_rn(sumi<GR>(w, x)), acc[c]);
      }
    };
    step_c(0);
    if constexpr (NC > 1) if (n_active > 1) {
      step_c(1);
      if constexpr (NC > 2) if (n_active > 2) {
        step_c(2);
        if constexpr (NC > 3) if (n_active > 3) step_c(3);
      }
    }
  };
  item(0, t, s);
  item(1, t + 32, s);
  item(2, t + 64, s);
  item(3, t + 16, s16);
  item(4, t + 48, s16);
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    if (c == 0 || c < n_active) {
      s[c] = __fadd_rn(s[c], s16[c]);
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
      s[c] = __fmul_rn(s[c], 1.0f / 127.0f);
    }
  }
}
}  // namespace g3

// gulop for the NL3 formats: hc3's gulop_kernel (weighted split, evict-first loads) on L4 NL3 rows, no shared grid.
// L.up_off = the NL3 matrix bytes (rows / 4 x GB = the GGUF tensor bytes per expert); gu_row unused.
template <int GR, int LIMBS = 2, bool MULTI_OPT = true>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
__global__ void __launch_bounds__(256, LIMBS == 1 ? 2 : 1)
#else
__global__ void __launch_bounds__(256, 2)
#endif
gulop_g3_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                          const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                          const block_q8_1* __restrict__ xq, const block_q8_1* __restrict__ xq2, Layout L,
                                                          float* __restrict__ gate, float* __restrict__ up, int weighted = 1, int pipe = 0) {
  const int n_ff = L.n_ff, nt = 2 * n_ff / 16;
  __shared__ __align__(16) uint8_t s_x[GulAct::bytes * LIMBS];
  __shared__ int s_u[2];
  const int ng = *n_groups;
  const bool wsplit = weighted && n_groups[1] > ng;  // n_groups[1] = Groups::n_entries
  if (wsplit) {
    if (threadIdx.x == 0) {
      long long W = 0;
      for (int g = 0; g < ng; ++g) W += (long long) nt * (2 + (grp_start[g + 1] - grp_start[g]));
      s_u[0] = gul_first_unit(grp_start, ng, nt, W * blockIdx.x / gridDim.x);
      s_u[1] = gul_first_unit(grp_start, ng, nt, W * (blockIdx.x + 1) / gridDim.x);
    }
    __syncthreads();
  }
  const int subwarp = threadIdx.x >> 4, t = threadIdx.x & 15;
  int sg = -1, se = -1;
  auto load_tile = [&](int g, int tile, g3::Raw& raw) {
    const int row = tile * 16 + subwarp;
    const bool is_up = row >= n_ff;
    const int r = is_up ? row - n_ff : row;
    g3::load<GR>((const uint8_t*) grp_ptr[g] + (is_up ? L.up_off : 0), r, t, raw);
  };
  auto stage_entries = [&](int /*g*/, int e, int e1) {
    const int n = min(GRP_NC, e1 - e);
    __syncthreads();
    GulAct::stage_limbs<LIMBS>(s_x, xq, xq2, ent_tok + e, n);
    __syncthreads();
  };
  auto compute_tile = [&](int /*g*/, int e, int e1, int tile, const g3::Raw& raw) {
    const int row = tile * 16 + subwarp;
    const bool is_up = row >= n_ff;
    const int r = is_up ? row - n_ff : row;
    float* dst = is_up ? up : gate;
    const int n = min(GRP_NC, e1 - e);
    float s4[4];
    g3::row<GR, 4, LIMBS>(raw, s_x, t, s4, n);
    if (t < n) dst[(size_t) (e + t) * n_ff + r] = t == 0 ? s4[0] : t == 1 ? s4[1] : t == 2 ? s4[2] : s4[3];
  };
  const long long total = (long long) ng * nt;
  const int u0 = wsplit ? s_u[0] : (int) (total * blockIdx.x / gridDim.x);
  const int u1 = wsplit ? s_u[1] : (int) (total * (blockIdx.x + 1) / gridDim.x);
  if constexpr (MULTI_OPT) {
    if (pipe) {
      vx::kern::lut::run_pipelined_units<g3::Raw>(u0, u1, nt, grp_start, GRP_NC, load_tile, stage_entries, compute_tile);
      return;
    }
    for (int u = u0; u < u1; ++u) {
      const int g = u / nt, tile = u - g * nt;
      const int e0 = grp_start[g], e1 = grp_start[g + 1];
      g3::Raw raw;
      load_tile(g, tile, raw);
      const int step = (g == sg && se > e0) ? -GRP_NC : GRP_NC;
      for (int e = (step < 0 ? se : e0); step < 0 ? (e >= e0) : (e < e1); e += step) {
        if (g != sg || e != se) {
          stage_entries(g, e, e1);
          sg = g;
          se = e;
        }
        compute_tile(g, e, e1, tile, raw);
      }
    }
  } else {
    for (int u = u0; u < u1; ++u) {
      const int g = u / nt, tile = u - g * nt;
      const int e1 = grp_start[g + 1];
      for (int e = grp_start[g]; e < e1; e += GRP_NC) {
        g3::Raw raw;
        load_tile(g, tile, raw);
        if (g != sg || e != se) {
          stage_entries(g, e, e1);
          sg = g;
          se = e;
        }
        compute_tile(g, e, e1, tile, raw);
      }
    }
  }
}

// 16 x 8 x 32 INT8 Tensor Core tile kernel (sm_80+ mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32, dp4a fallback on < 800):
// A_w is 16 x 8 int32 words (16 rows x 32 int8), B_w is 8 x 8 int32 words (8 cols x 32 int8), D_out is 16 x 8 int32.
[[maybe_unused]] static __global__ void __launch_bounds__(32)
gulop_g3_imma16832_kernel(const int32_t* __restrict__ A_w, const int32_t* __restrict__ B_w, int32_t* __restrict__ D_out) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  int a[4];
  a[0] = A_w[g * 8 + t];
  a[1] = A_w[(g + 8) * 8 + t];
  a[2] = A_w[g * 8 + t + 4];
  a[3] = A_w[(g + 8) * 8 + t + 4];
  int b[2];
  b[0] = B_w[g * 8 + t];
  b[1] = B_w[g * 8 + t + 4];
  int d[4];
  g3::imma_16832_s8(d, a, b);
  D_out[g * 8 + 2 * t] = d[0];
  D_out[g * 8 + 2 * t + 1] = d[1];
  D_out[(g + 8) * 8 + 2 * t] = d[2];
  D_out[(g + 8) * 8 + 2 * t + 1] = d[3];
}

// ---- Production 8-entry INT8 Tensor Core CTA kernels (sm_80+ mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32)
// Stages up to 8 q8_1 entries (LIMBS=1: cols 0..7; LIMBS=2: cols 0..3 = xq, cols 4..7 = xq2) with stride (2*XB+1) uint4s
// (644 words for XB=80, 516 words for XB=64; both == 4 mod 32 -> 0 shared-memory bank conflicts on B loads) and transposes
// 16 subwarps x 16 sublanes of decoded int8 weights through s_w (slice stride 196 words, row stride 12 words -> 0 bank conflicts).
template <int XB = GUL_XB>
struct GulAct8T {
  static constexpr int NC8 = 8;
  static constexpr int Q_STRIDE_U4 = 2 * XB + 1;  // 161 (XB=80) or 129 (XB=64) uint4 -> == 4 mod 32 words (conflict-free)
  static constexpr int W_PER_TOK = XB * 9;
  struct __align__(16) Smem {
    uint4 q[NC8 * Q_STRIDE_U4];  // 20,608 B (XB=80) / 16,512 B (XB=64)
    uint32_t ds[XB * NC8];       // 2,560 B (XB=80) / 2,048 B (XB=64)
  };
  template <int LIMBS>
  __device__ static void stage(Smem& sm, const block_q8_1* __restrict__ xq, const block_q8_1* __restrict__ xq2,
                               const int32_t* __restrict__ tok, int n) {
    if constexpr (LIMBS == 1) {
      for (int i = int(threadIdx.x); i < n * W_PER_TOK; i += 256) {
        const int c = i / W_PER_TOK, w = i - c * W_PER_TOK, k = w / 9, j = w - k * 9;
        const uint32_t* gptr = reinterpret_cast<const uint32_t*>(xq + (size_t) tok[c] * XB) + w;
        uint32_t* sptr = (j == 0)
                             ? &sm.ds[k * NC8 + c]
                             : (reinterpret_cast<uint32_t*>(&sm.q[c * Q_STRIDE_U4 + ((j - 1) >> 2) * XB + k]) +
                                ((j - 1) & 3));
        vx::gpu::cp_async_ca_4B(sptr, gptr);
      }
      for (int idx = int(threadIdx.x); idx < (NC8 - n) * XB; idx += 256) {
        const int c = n + idx / XB, k = idx % XB;
        sm.ds[k * NC8 + c] = 0u;
      }
    } else {
      for (int i = int(threadIdx.x); i < n * W_PER_TOK; i += 256) {
        const int c = i / W_PER_TOK, w = i - c * W_PER_TOK, k = w / 9, j = w - k * 9;
        const uint32_t* gptr0 = reinterpret_cast<const uint32_t*>(xq + (size_t) tok[c] * XB) + w;
        const uint32_t* gptr1 = reinterpret_cast<const uint32_t*>(xq2 + (size_t) tok[c] * XB) + w;
        if (j == 0) {
          vx::gpu::cp_async_ca_4B(&sm.ds[k * NC8 + c], gptr0);
          vx::gpu::cp_async_ca_4B(&sm.ds[k * NC8 + (c + 4)], gptr1);
        } else {
          const int hk = (j - 1) >> 2, l4 = (j - 1) & 3;
          vx::gpu::cp_async_ca_4B(reinterpret_cast<uint32_t*>(&sm.q[c * Q_STRIDE_U4 + hk * XB + k]) + l4, gptr0);
          vx::gpu::cp_async_ca_4B(reinterpret_cast<uint32_t*>(&sm.q[(c + 4) * Q_STRIDE_U4 + hk * XB + k]) + l4, gptr1);
        }
      }
      for (int idx = int(threadIdx.x); idx < (4 - n) * XB; idx += 256) {
        const int c = n + idx / XB, k = idx % XB;
        sm.ds[k * NC8 + c] = 0u;
        sm.ds[k * NC8 + (c + 4)] = 0u;
      }
    }
    vx::gpu::cp_async_wait_all();
  }
};
using GulAct8 = GulAct8T<GUL_XB>;

inline constexpr int kImmaSwRowWords = 12;
inline constexpr int kImmaSwSliceWords = 16 * kImmaSwRowWords + 4;  // 196 words (784 B, 16-B aligned)
__device__ __forceinline__ uint32_t* imma_sw_row(uint32_t* s_w, int q, int m) {
  return s_w + q * kImmaSwSliceWords + m * kImmaSwRowWords;
}
__device__ __forceinline__ const uint32_t* imma_sw_row(const uint32_t* s_w, int q, int m) {
  return s_w + q * kImmaSwSliceWords + m * kImmaSwRowWords;
}

template <int GR, int LIMBS = 1>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
__global__ void __launch_bounds__(256, 1)
#else
__global__ void __launch_bounds__(256, 2)
#endif
gulop_g3_imma16832_cta_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                              const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                              const block_q8_1* __restrict__ xq, const block_q8_1* __restrict__ xq2, Layout L,
                              float* __restrict__ gate, float* __restrict__ up, int weighted = 1) {
  const int n_ff = L.n_ff, nt = 2 * n_ff / 16;
  constexpr int ENT_STEP = (LIMBS == 1) ? 8 : 4;
  __shared__ __align__(16) GulAct8::Smem s_act;
  __shared__ __align__(16) uint32_t s_w[16 * kImmaSwSliceWords];
  __shared__ int s_u[2];
  const int ng = *n_groups;
  const bool wsplit = weighted && n_groups[1] > ng;
  if (wsplit) {
    if (threadIdx.x == 0) {
      long long W = 0;
      for (int g = 0; g < ng; ++g) W += (long long) nt * (2 + (grp_start[g + 1] - grp_start[g]));
      s_u[0] = gul_first_unit(grp_start, ng, nt, W * blockIdx.x / gridDim.x);
      s_u[1] = gul_first_unit(grp_start, ng, nt, W * (blockIdx.x + 1) / gridDim.x);
    }
    __syncthreads();
  }
  const int tid = int(threadIdx.x);
  const int subwarp = tid >> 4, t16 = tid & 15;
  const int w8 = tid >> 5, lane = tid & 31, g_mma = lane >> 2, t4 = lane & 3;
  int sg = -1, se = -1;
  const long long total = (long long) ng * nt;
  const int u0 = wsplit ? s_u[0] : (int) (total * blockIdx.x / gridDim.x);
  const int u1 = wsplit ? s_u[1] : (int) (total * (blockIdx.x + 1) / gridDim.x);
  for (int u = u0; u < u1; ++u) {
    const int g = u / nt, tile = u - g * nt;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int row = tile * 16 + subwarp;
    const bool is_up = row >= n_ff;
    const int r_row = is_up ? row - n_ff : row;
    g3::Raw raw_x;
    g3::load<GR>((const uint8_t*) grp_ptr[g] + (is_up ? L.up_off : 0), r_row, t16, raw_x);
    const int step = (g == sg && se > e0) ? -ENT_STEP : ENT_STEP;
    for (int e = (step < 0 ? se : e0); step < 0 ? (e >= e0) : (e < e1); e += step) {
      const int n = min(ENT_STEP, e1 - e);
      if (g != sg || e != se) {
        __syncthreads();
        GulAct8::stage<LIMBS>(s_act, xq, xq2, ent_tok + e, n);
        __syncthreads();
        sg = g;
        se = e;
      }
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int j = 0; j < 5; ++j) {
        const int k_base = (j == 0) ? 0 : (j == 1) ? 32 : (j == 2) ? 64 : (j == 3) ? 16 : 48;
        const typename g3::Fmt3<GR>::W w = g3::dec<GR>(raw_x, t16, j);
        __syncthreads();
        uint32_t* sw_dst = imma_sw_row(s_w, t16, subwarp);
        reinterpret_cast<uint4*>(sw_dst)[0] =
            make_uint4((uint32_t) w.g[0], (uint32_t) w.g[1], (uint32_t) w.g[2], (uint32_t) w.g[3]);
        reinterpret_cast<uint4*>(sw_dst)[1] =
            make_uint4((uint32_t) w.g[4], (uint32_t) w.g[5], (uint32_t) w.g[6], (uint32_t) w.g[7]);
        sw_dst[8] = __float_as_uint(w.dw);
        if constexpr (GR == 32) {
          sw_dst[9] = (uint32_t) w.ls;
        } else if constexpr (GR == 16) {
          sw_dst[9] = (uint32_t) w.ls0;
          sw_dst[10] = (uint32_t) w.ls1;
        } else {
          sw_dst[9] = (uint32_t) (w.ls[0] | (w.ls[1] << 8) | (w.ls[2] << 16) | (w.ls[3] << 24));
        }
        __syncthreads();
#pragma unroll
        for (int hq = 0; hq < 2; ++hq) {
          const int q = w8 + 8 * hq;
          const int k = k_base + q;
          const uint32_t* sw_r0 = imma_sw_row(s_w, q, g_mma);
          const uint32_t* sw_r1 = imma_sw_row(s_w, q, g_mma + 8);
          const int a[4] = {(int) sw_r0[t4], (int) sw_r1[t4], (int) sw_r0[t4 + 4], (int) sw_r1[t4 + 4]};
          const uint32_t* b_col = reinterpret_cast<const uint32_t*>(&s_act.q[g_mma * GulAct8::Q_STRIDE_U4]);
          const int b[2] = {(int) b_col[k * 4 + t4], (int) b_col[(GUL_XB + k) * 4 + t4]};
          const uint32_t ds0 = s_act.ds[k * GulAct8::NC8 + 2 * t4];
          const uint32_t ds1 = s_act.ds[k * GulAct8::NC8 + 2 * t4 + 1];
          const float dlo0 = __half2float(__ushort_as_half((unsigned short) (ds0 & 0xFFFFu)));
          const float dlo1 = __half2float(__ushort_as_half((unsigned short) (ds1 & 0xFFFFu)));
          const float dw0 = __uint_as_float(sw_r0[8]);
          const float dw1 = __uint_as_float(sw_r1[8]);
          int s00 = 0, s01 = 0, s10 = 0, s11 = 0;
          if constexpr (GR == 32) {
            int d[4];
            g3::imma_16832_s8(d, a, b);
            const int ls0 = (int) sw_r0[9], ls1 = (int) sw_r1[9];
            s00 = d[0] * ls0;
            s01 = d[1] * ls0;
            s10 = d[2] * ls1;
            s11 = d[3] * ls1;
          } else if constexpr (GR == 16) {
            int d_lo[4], d_hi[4];
            const int a_lo[4] = {a[0], a[1], 0, 0};
            const int a_hi[4] = {0, 0, a[2], a[3]};
            g3::imma_16832_s8(d_lo, a_lo, b);
            g3::imma_16832_s8(d_hi, a_hi, b);
            const int ls0_0 = (int) sw_r0[9], ls1_0 = (int) sw_r0[10];
            const int ls0_1 = (int) sw_r1[9], ls1_1 = (int) sw_r1[10];
            s00 = d_lo[0] * ls0_0 + d_hi[0] * ls1_0;
            s01 = d_lo[1] * ls0_0 + d_hi[1] * ls1_0;
            s10 = d_lo[2] * ls0_1 + d_hi[2] * ls1_1;
            s11 = d_lo[3] * ls0_1 + d_hi[3] * ls1_1;
          } else {
            const uint32_t p0 = sw_r0[9], p1 = sw_r1[9];
#pragma unroll
            for (int qb = 0; qb < 4; ++qb) {
              const bool use_lo = (qb < 2);
              const bool lane_match = ((qb & 1) == 0) ? (t4 < 2) : (t4 >= 2);
              const int aq[4] = {(use_lo && lane_match) ? a[0] : 0, (use_lo && lane_match) ? a[1] : 0,
                                 (!use_lo && lane_match) ? a[2] : 0, (!use_lo && lane_match) ? a[3] : 0};
              int dq[4];
              g3::imma_16832_s8(dq, aq, b);
              const int lq0 = (int) ((p0 >> (8 * qb)) & 0xFFu);
              const int lq1 = (int) ((p1 >> (8 * qb)) & 0xFFu);
              s00 += dq[0] * lq0;
              s01 += dq[1] * lq0;
              s10 += dq[2] * lq1;
              s11 += dq[3] * lq1;
            }
          }
          acc[0] = __fmaf_rn(__fmul_rn(dw0, dlo0), __int2float_rn(s00), acc[0]);
          acc[1] = __fmaf_rn(__fmul_rn(dw0, dlo1), __int2float_rn(s01), acc[1]);
          acc[2] = __fmaf_rn(__fmul_rn(dw1, dlo0), __int2float_rn(s10), acc[2]);
          acc[3] = __fmaf_rn(__fmul_rn(dw1, dlo1), __int2float_rn(s11), acc[3]);
        }
      }
      __syncthreads();
      float* s_red = reinterpret_cast<float*>(s_w);
      const int rbase = w8 * 128 + lane * 4;
      s_red[rbase + 0] = acc[0];
      s_red[rbase + 1] = acc[1];
      s_red[rbase + 2] = acc[2];
      s_red[rbase + 3] = acc[3];
      __syncthreads();
      if (tid < 128) {
        const int lane_id = tid >> 2, sub = tid & 3;
        const int g_id = lane_id >> 2, t4_id = lane_id & 3;
        const int row_m = g_id + ((sub & 2) ? 8 : 0);
        const int col_c = 2 * t4_id + (sub & 1);
        if (col_c < n) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < 8; ++w) sum = __fadd_rn(sum, s_red[w * 128 + tid]);
          if constexpr (LIMBS == 2) {
            float sum2 = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum2 = __fadd_rn(sum2, s_red[w * 128 + (tid + 8)]);
            sum = __fadd_rn(sum, sum2);
          }
          sum = __fmul_rn(sum, 1.0f / 127.0f);
          const int full_row = tile * 16 + row_m;
          const bool out_up = full_row >= n_ff;
          const int out_r = out_up ? full_row - n_ff : full_row;
          (out_up ? up : gate)[(size_t) (e + col_c) * n_ff + out_r] = sum;
        }
      }
    }
  }
}

template <int TG, int LIMBS = 1, bool LANE = false, int N_IT = 5>
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
__global__ void __launch_bounds__(256, 1)
#else
__global__ void __launch_bounds__(256, 2)
#endif
gulop_imma16832_cta_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                           const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                           const block_q8_1* __restrict__ xq, const block_q8_1* __restrict__ xq2, Layout L,
                           float* __restrict__ gate, float* __restrict__ up, int weighted = 1) {
  static_assert(Fmt<TG>::ipb == 8 && Fmt<TG>::step == 2, "imma16832 assumes 8 items per block");
  static_assert(N_IT == 4 || N_IT == 5, "imma16832 supports N_IT == 4 (H=2048) or 5 (H=2560)");
  constexpr int XB = N_IT * 16;
  using Act = GulAct8T<XB>;
  const int n_ff = L.n_ff, nt = 2 * n_ff / 16;
  constexpr int ENT_STEP = (LIMBS == 1) ? 8 : 4;
  __shared__ __align__(16) uint32_t s_grid[GulGrid<TG>::words];
  __shared__ __align__(16) typename Act::Smem s_act;
  __shared__ __align__(16) uint32_t s_w[16 * kImmaSwSliceWords];
  __shared__ int s_u[2];
  for (int i = int(threadIdx.x); i < GulGrid<TG>::words; i += 256) {
    vx::gpu::cp_async_ca_4B(s_grid + i, GulGrid<TG>::src() + i);
  }
  vx::gpu::cp_async_wait_all();
  const int ng = *n_groups;
  const bool wsplit = weighted && n_groups[1] > ng;
  if (wsplit) {
    if (threadIdx.x == 0) {
      long long W = 0;
      for (int g = 0; g < ng; ++g) W += (long long) nt * (2 + (grp_start[g + 1] - grp_start[g]));
      s_u[0] = gul_first_unit(grp_start, ng, nt, W * blockIdx.x / gridDim.x);
      s_u[1] = gul_first_unit(grp_start, ng, nt, W * (blockIdx.x + 1) / gridDim.x);
    }
    __syncthreads();
  } else {
    __syncthreads();  // publish s_grid before decoding
  }
  const int tid = int(threadIdx.x);
  const int subwarp = tid >> 4, t16 = tid & 15;
  const int iqs = Fmt<TG>::step * (t16 % Fmt<TG>::ipb);
  const int w8 = tid >> 5, lane = tid & 31, g_mma = lane >> 2, t4 = lane & 3;
  int sg = -1, se = -1;
  const long long total = (long long) ng * nt;
  const int u0 = wsplit ? s_u[0] : (int) (total * blockIdx.x / gridDim.x);
  const int u1 = wsplit ? s_u[1] : (int) (total * (blockIdx.x + 1) / gridDim.x);
  for (int u = u0; u < u1; ++u) {
    const int g = u / nt, tile = u - g * nt;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int row = tile * 16 + subwarp;
    const bool is_up = row >= n_ff;
    const int r_row = is_up ? row - n_ff : row;
    GopRaw<TG> raw[N_IT];
    if constexpr (LANE) {
      static_assert(N_IT == 5, "LANE layout only defined for N_IT == 5");
      LaneRaw<TG> X_lane;
      lane_load<TG>((const uint8_t*) grp_ptr[g] + (is_up ? L.up_off : 0), r_row, t16, X_lane);
      lane_unpack<TG>(X_lane, t16, raw);
    } else {
      gop_raw_n<TG, N_IT>((const uint8_t*) grp_ptr[g] + (is_up ? L.up_off : 0) + (size_t) r_row * L.gu_row, t16, raw);
    }
    const int step = (g == sg && se > e0) ? -ENT_STEP : ENT_STEP;
    for (int e = (step < 0 ? se : e0); step < 0 ? (e >= e0) : (e < e1); e += step) {
      const int n = min(ENT_STEP, e1 - e);
      if (g != sg || e != se) {
        __syncthreads();
        Act::template stage<LIMBS>(s_act, xq, xq2, ent_tok + e, n);
        __syncthreads();
        sg = g;
        se = e;
      }
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int j = 0; j < N_IT; ++j) {
        const int k_base = (N_IT == 5)
                               ? ((j == 0) ? 0 : (j == 1) ? 32 : (j == 2) ? 64 : (j == 3) ? 16 : 48)
                               : ((j == 0) ? 0 : (j == 1) ? 32 : (j == 2) ? 16 : 48);
        typename Split<TG>::W w = gop_dec<TG>(raw[j], s_grid);
        if constexpr (TG == 21) w.ls = 1 + 2 * ((raw[j].sc >> ((iqs << 1) & 0x04)) & 0x0F);
        __syncthreads();
        uint32_t* sw_dst = imma_sw_row(s_w, t16, subwarp);
        reinterpret_cast<uint4*>(sw_dst)[0] =
            make_uint4((uint32_t) w.g[0], (uint32_t) w.g[1], (uint32_t) w.g[2], (uint32_t) w.g[3]);
        reinterpret_cast<uint4*>(sw_dst)[1] =
            make_uint4((uint32_t) w.g[4], (uint32_t) w.g[5], (uint32_t) w.g[6], (uint32_t) w.g[7]);
        sw_dst[8] = __float_as_uint(w.dw);
        if constexpr (TG == 12) {
          sw_dst[9] = (uint32_t) w.sc;
          sw_dst[10] = (uint32_t) w.m;
          sw_dst[11] = __float_as_uint(w.dmin);
        } else if constexpr (TG == 17 || TG == 22) {
          sw_dst[9] = (uint32_t) w.ls0;
          sw_dst[10] = (uint32_t) w.ls1;
        } else if constexpr (TG == kGulNvfp4) {
          sw_dst[9] = __float_as_uint(w.s1);
        } else {
          sw_dst[9] = (uint32_t) w.ls;
        }
        __syncthreads();
#pragma unroll
        for (int hq = 0; hq < 2; ++hq) {
          const int q = w8 + 8 * hq;
          const int k = k_base + q;
          const uint32_t* sw_r0 = imma_sw_row(s_w, q, g_mma);
          const uint32_t* sw_r1 = imma_sw_row(s_w, q, g_mma + 8);
          const int a[4] = {(int) sw_r0[t4], (int) sw_r1[t4], (int) sw_r0[t4 + 4], (int) sw_r1[t4 + 4]};
          const uint32_t* b_col = reinterpret_cast<const uint32_t*>(&s_act.q[g_mma * Act::Q_STRIDE_U4]);
          const int b[2] = {(int) b_col[k * 4 + t4], (int) b_col[(XB + k) * 4 + t4]};
          const uint32_t ds0 = s_act.ds[k * Act::NC8 + 2 * t4];
          const uint32_t ds1 = s_act.ds[k * Act::NC8 + 2 * t4 + 1];
          const float dlo0 = __half2float(__ushort_as_half((unsigned short) (ds0 & 0xFFFFu)));
          const float dlo1 = __half2float(__ushort_as_half((unsigned short) (ds1 & 0xFFFFu)));
          const float dw0 = __uint_as_float(sw_r0[8]);
          const float dw1 = __uint_as_float(sw_r1[8]);
          if constexpr (TG == 17 || TG == 22) {
            int d_lo[4], d_hi[4];
            const int a_lo[4] = {a[0], a[1], 0, 0};
            const int a_hi[4] = {0, 0, a[2], a[3]};
            g3::imma_16832_s8(d_lo, a_lo, b);
            g3::imma_16832_s8(d_hi, a_hi, b);
            const int ls0_0 = (int) sw_r0[9], ls1_0 = (int) sw_r0[10];
            const int ls0_1 = (int) sw_r1[9], ls1_1 = (int) sw_r1[10];
            const int s00 = (d_lo[0] * ls0_0 + d_hi[0] * ls1_0 + (d_lo[0] + d_hi[0]) / 2) / 4;
            const int s01 = (d_lo[1] * ls0_0 + d_hi[1] * ls1_0 + (d_lo[1] + d_hi[1]) / 2) / 4;
            const int s10 = (d_lo[2] * ls0_1 + d_hi[2] * ls1_1 + (d_lo[2] + d_hi[2]) / 2) / 4;
            const int s11 = (d_lo[3] * ls0_1 + d_hi[3] * ls1_1 + (d_lo[3] + d_hi[3]) / 2) / 4;
            acc[0] = __fmaf_rn(__fmul_rn(dw0, dlo0), __int2float_rn(s00), acc[0]);
            acc[1] = __fmaf_rn(__fmul_rn(dw0, dlo1), __int2float_rn(s01), acc[1]);
            acc[2] = __fmaf_rn(__fmul_rn(dw1, dlo0), __int2float_rn(s10), acc[2]);
            acc[3] = __fmaf_rn(__fmul_rn(dw1, dlo1), __int2float_rn(s11), acc[3]);
          } else if constexpr (TG == kGulNvfp4) {
            int d_lo[4], d_hi[4];
            const int a_lo[4] = {a[0], a[1], 0, 0};
            const int a_hi[4] = {0, 0, a[2], a[3]};
            g3::imma_16832_s8(d_lo, a_lo, b);
            g3::imma_16832_s8(d_hi, a_hi, b);
            const float s1_0 = __uint_as_float(sw_r0[9]);
            const float s1_1 = __uint_as_float(sw_r1[9]);
            acc[0] = __fmaf_rn(__fmul_rn(s1_0, dlo0), __int2float_rn(d_hi[0]), __fmaf_rn(__fmul_rn(dw0, dlo0), __int2float_rn(d_lo[0]), acc[0]));
            acc[1] = __fmaf_rn(__fmul_rn(s1_0, dlo1), __int2float_rn(d_hi[1]), __fmaf_rn(__fmul_rn(dw0, dlo1), __int2float_rn(d_lo[1]), acc[1]));
            acc[2] = __fmaf_rn(__fmul_rn(s1_1, dlo0), __int2float_rn(d_hi[2]), __fmaf_rn(__fmul_rn(dw1, dlo0), __int2float_rn(d_lo[2]), acc[2]));
            acc[3] = __fmaf_rn(__fmul_rn(s1_1, dlo1), __int2float_rn(d_hi[3]), __fmaf_rn(__fmul_rn(dw1, dlo1), __int2float_rn(d_lo[3]), acc[3]));
          } else {
            int d[4];
            g3::imma_16832_s8(d, a, b);
            const int ls0 = (int) sw_r0[9], ls1 = (int) sw_r1[9];
            if constexpr (TG == 12) {
              int xs = ggml_cuda_dp4a(b[0], 0x01010101, ggml_cuda_dp4a(b[1], 0x01010101, 0));
              xs += __shfl_xor_sync(0xffffffffu, xs, 1);
              xs += __shfl_xor_sync(0xffffffffu, xs, 2);
              const int xs0 = __shfl_sync(0xffffffffu, xs, 8 * t4);
              const int xs1 = __shfl_sync(0xffffffffu, xs, 8 * t4 + 4);
              const int m0 = (int) sw_r0[10], m1 = (int) sw_r1[10];
              const float dm0 = __uint_as_float(sw_r0[11]), dm1 = __uint_as_float(sw_r1[11]);
              acc[0] = __fmaf_rn(__fmul_rn(dw0, dlo0), __int2float_rn(d[0] * ls0),
                                 __fmaf_rn(-__fmul_rn(dm0, dlo0), __int2float_rn(m0 * xs0), acc[0]));
              acc[1] = __fmaf_rn(__fmul_rn(dw0, dlo1), __int2float_rn(d[1] * ls0),
                                 __fmaf_rn(-__fmul_rn(dm0, dlo1), __int2float_rn(m0 * xs1), acc[1]));
              acc[2] = __fmaf_rn(__fmul_rn(dw1, dlo0), __int2float_rn(d[2] * ls1),
                                 __fmaf_rn(-__fmul_rn(dm1, dlo0), __int2float_rn(m1 * xs0), acc[2]));
              acc[3] = __fmaf_rn(__fmul_rn(dw1, dlo1), __int2float_rn(d[3] * ls1),
                                 __fmaf_rn(-__fmul_rn(dm1, dlo1), __int2float_rn(m1 * xs1), acc[3]));
            } else {
              int s00, s01, s10, s11;
              if constexpr (TG == 16) {
                s00 = (d[0] * ls0) / 8;
                s01 = (d[1] * ls0) / 8;
                s10 = (d[2] * ls1) / 8;
                s11 = (d[3] * ls1) / 8;
              } else if constexpr (TG == 18) {
                s00 = (ls0 * d[0] + d[0] / 2) / 2;
                s01 = (ls0 * d[1] + d[1] / 2) / 2;
                s10 = (ls1 * d[2] + d[2] / 2) / 2;
                s11 = (ls1 * d[3] + d[3] / 2) / 2;
              } else if constexpr (TG == 108 || TG == kGulMxfp4) {
                (void) ls0;
                (void) ls1;
                s00 = d[0];
                s01 = d[1];
                s10 = d[2];
                s11 = d[3];
              } else {
                s00 = d[0] * ls0;
                s01 = d[1] * ls0;
                s10 = d[2] * ls1;
                s11 = d[3] * ls1;
              }
              acc[0] = __fmaf_rn(__fmul_rn(dw0, dlo0), __int2float_rn(s00), acc[0]);
              acc[1] = __fmaf_rn(__fmul_rn(dw0, dlo1), __int2float_rn(s01), acc[1]);
              acc[2] = __fmaf_rn(__fmul_rn(dw1, dlo0), __int2float_rn(s10), acc[2]);
              acc[3] = __fmaf_rn(__fmul_rn(dw1, dlo1), __int2float_rn(s11), acc[3]);
            }
          }
        }
      }
      __syncthreads();
      float* s_red = reinterpret_cast<float*>(s_w);
      const int rbase = w8 * 128 + lane * 4;
      s_red[rbase + 0] = acc[0];
      s_red[rbase + 1] = acc[1];
      s_red[rbase + 2] = acc[2];
      s_red[rbase + 3] = acc[3];
      __syncthreads();
      if (tid < 128) {
        const int lane_id = tid >> 2, sub = tid & 3;
        const int g_id = lane_id >> 2, t4_id = lane_id & 3;
        const int row_m = g_id + ((sub & 2) ? 8 : 0);
        const int col_c = 2 * t4_id + (sub & 1);
        if (col_c < n) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < 8; ++w) sum = __fadd_rn(sum, s_red[w * 128 + tid]);
          if constexpr (LIMBS == 2) {
            float sum2 = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum2 = __fadd_rn(sum2, s_red[w * 128 + (tid + 8)]);
            sum = __fadd_rn(sum, sum2);
          }
          const int full_row = tile * 16 + row_m;
          const bool out_up = full_row >= n_ff;
          const int out_r = out_up ? full_row - n_ff : full_row;
          (out_up ? up : gate)[(size_t) (e + col_c) * n_ff + out_r] = sum;
        }
      }
    }
  }
}
}  // namespace vx::kern::hc3
