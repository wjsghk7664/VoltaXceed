#pragma once
// Lightweight pure-device MMA primitives and TC2/TC2x format traits (zero __device__ globals, zero __global__ kernels).
// Shared between src/gpu/engine_dense_tc2.cu and Volta arch hooks (src/arch/volta/{hc_tc,l1x_tc2}_volta.cuh).
#include "kern/dense_gemv_dec.cuh"

namespace vx::kern::dense {

// ---------------------------------------------------------------------------------------------------------------
// MMA (quadpair = 8 rows x 8 columns x 4 k, f16 x f16 -> f32): d = a b + c
__device__ __forceinline__ void tc2_mma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, const float (&c)[8]) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%12,%13,%14,%15,%16,%17,%18,%19};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "f"(c[4]), "f"(c[5]), "f"(c[6]),
        "f"(c[7]));
#elif __CUDA_ARCH__ >= 750
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3, q = (lane >> 2) & 3;
  const int r0 = (lane & 1) | ((lane >> 2) & 4), tc_base = (lane >> 1) & 1;
  const bool is_s1 = (lane & 8) != 0;
  const int src_base = 4 * r0 + tc_base + ((q & 1) ? 8 : 0);
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int a_src = 8 * p + (g & 3) + ((g >> 2) << 4) + (t >= 2 ? 4 : 0);
    const uint32_t u0 = __shfl_sync(0xffffffffu, a0, a_src), u1 = __shfl_sync(0xffffffffu, a1, a_src);
    const uint32_t v0 = __shfl_sync(0xffffffffu, b0, a_src), v1 = __shfl_sync(0xffffffffu, b1, a_src);
    const uint32_t ap = (t & 1) ? u1 : u0;
    const uint32_t ra0 = (t < 2) ? ap : 0u, ra1 = (t < 2) ? 0u : ap;
    const uint32_t rb0 = (t & 1) ? v1 : v0;
    float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
        : "=f"(m0), "=f"(m1), "=f"(m2), "=f"(m3)
        : "r"(ra0), "r"(ra1), "r"(rb0), "f"(0.f), "f"(0.f), "f"(0.f), "f"(0.f));
    const float t_e = __shfl_xor_sync(0xffffffffu, is_s1 ? m0 : m2, 8);
    const float t_o = __shfl_xor_sync(0xffffffffu, is_s1 ? m1 : m3, 8);
    const float row0_e = is_s1 ? t_e : m0, row0_o = is_s1 ? t_o : m1;
    const float row1_e = is_s1 ? m2 : t_e, row1_o = is_s1 ? m3 : t_o;
#pragma unroll
    for (int c_hi = 0; c_hi < 2; ++c_hi) {
      const int src = src_base + 2 * c_hi;
      const float v00 = __shfl_sync(0xffffffffu, row0_e, src), v01 = __shfl_sync(0xffffffffu, row0_o, src);
      const float v10 = __shfl_sync(0xffffffffu, row1_e, src), v11 = __shfl_sync(0xffffffffu, row1_o, src);
      if ((q >> 1) == p) {
        const int base = 4 * c_hi;
        d[base + 0] = c[base + 0] + v00;
        d[base + 1] = c[base + 1] + v01;
        d[base + 2] = c[base + 2] + v10;
        d[base + 3] = c[base + 3] + v11;
      }
    }
  }
#else
  const int lane = threadIdx.x & 31;
  const int src_r0 = lane & 0x1d;
  const int src_r1 = src_r0 | 2;
  const uint32_t ar0_0 = __shfl_sync(0xffffffffu, a0, src_r0);
  const uint32_t ar0_1 = __shfl_sync(0xffffffffu, a1, src_r0);
  const uint32_t ar1_0 = __shfl_sync(0xffffffffu, a0, src_r1);
  const uint32_t ar1_1 = __shfl_sync(0xffffffffu, a1, src_r1);
  const float2 fa0_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_0));
  const float2 fa0_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_1));
  const float2 fa1_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_0));
  const float2 fa1_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_1));
#pragma unroll
  for (int ci = 0; ci < 4; ++ci) {
    const int src_c = (lane & 0x0e) | (ci & 1) | ((ci & 2) << 3);
    const uint32_t bc0 = __shfl_sync(0xffffffffu, b0, src_c);
    const uint32_t bc1 = __shfl_sync(0xffffffffu, b1, src_c);
    const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&bc0));
    const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&bc1));
    const int idx0 = (ci & 1) + ((ci & 2) << 1);
    const int idx1 = idx0 + 2;
    d[idx0] = c[idx0] + fa0_0.x * fb0.x + fa0_0.y * fb0.y + fa0_1.x * fb1.x + fa0_1.y * fb1.y;
    d[idx1] = c[idx1] + fa1_0.x * fb0.x + fa1_0.y * fb0.y + fa1_1.x * fb1.x + fa1_1.y * fb1.y;
  }
#endif
}

struct Tc2Acc {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  float m[2][4];
#else
  float d[8];
#endif
};

__device__ __forceinline__ void tc2_mma_zero(Tc2Acc& acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
#pragma unroll
  for (int p = 0; p < 2; ++p)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc.m[p][i] = 0.f;
#else
#pragma unroll
  for (int i = 0; i < 8; ++i) acc.d[i] = 0.f;
#endif
}

__device__ __forceinline__ void tc2_mma_acc(Tc2Acc& acc, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int a_src = 8 * p + (g & 3) + ((g >> 2) << 4) + (t >= 2 ? 4 : 0);
    const uint32_t u0 = __shfl_sync(0xffffffffu, a0, a_src), u1 = __shfl_sync(0xffffffffu, a1, a_src);
    const uint32_t v0 = __shfl_sync(0xffffffffu, b0, a_src), v1 = __shfl_sync(0xffffffffu, b1, a_src);
    const uint32_t ap = (t & 1) ? u1 : u0;
    const uint32_t ra0 = (t < 2) ? ap : 0u, ra1 = (t < 2) ? 0u : ap;
    const uint32_t rb0 = (t & 1) ? v1 : v0;
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(acc.m[p][0]), "+f"(acc.m[p][1]), "+f"(acc.m[p][2]), "+f"(acc.m[p][3])
        : "r"(ra0), "r"(ra1), "r"(rb0));
  }
#else
  tc2_mma(acc.d, a0, a1, b0, b1, acc.d);
#endif
}

struct Tc2A8 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  uint32_t ra0[2], ra1[2], ra2[2], ra3[2];
#else
  uint32_t a0, a1, a2, a3;
#endif
};

__device__ __forceinline__ void tc2_prep_a8(Tc2A8& A, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int a_src = 8 * p + (g & 3) + ((g >> 2) << 4) + (t >= 2 ? 4 : 0);
    const uint32_t u0 = __shfl_sync(0xffffffffu, a0, a_src), u1 = __shfl_sync(0xffffffffu, a1, a_src);
    const uint32_t u2 = __shfl_sync(0xffffffffu, a2, a_src), u3 = __shfl_sync(0xffffffffu, a3, a_src);
    const uint32_t ap0 = (t & 1) ? u1 : u0;
    const uint32_t ap1 = (t & 1) ? u3 : u2;
    A.ra0[p] = (t < 2) ? ap0 : 0u;
    A.ra1[p] = (t < 2) ? 0u : ap0;
    A.ra2[p] = (t < 2) ? ap1 : 0u;
    A.ra3[p] = (t < 2) ? 0u : ap1;
  }
#else
  A.a0 = a0, A.a1 = a1, A.a2 = a2, A.a3 = a3;
#endif
}

__device__ __forceinline__ void tc2_mma2_acc(Tc2Acc& acc, const Tc2A8& A, uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int a_src = 8 * p + (g & 3) + ((g >> 2) << 4) + (t >= 2 ? 4 : 0);
    const uint32_t v0 = __shfl_sync(0xffffffffu, b0, a_src), v1 = __shfl_sync(0xffffffffu, b1, a_src);
    const uint32_t v2 = __shfl_sync(0xffffffffu, b2, a_src), v3 = __shfl_sync(0xffffffffu, b3, a_src);
    const uint32_t rb0 = (t & 1) ? v1 : v0;
    const uint32_t rb1 = (t & 1) ? v3 : v2;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(acc.m[p][0]), "+f"(acc.m[p][1]), "+f"(acc.m[p][2]), "+f"(acc.m[p][3])
        : "r"(A.ra0[p]), "r"(A.ra1[p]), "r"(A.ra2[p]), "r"(A.ra3[p]), "r"(rb0), "r"(rb1));
  }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int a_src = 8 * p + (g & 3) + ((g >> 2) << 4) + (t >= 2 ? 4 : 0);
    const uint32_t v0 = __shfl_sync(0xffffffffu, b0, a_src), v1 = __shfl_sync(0xffffffffu, b1, a_src);
    const uint32_t v2 = __shfl_sync(0xffffffffu, b2, a_src), v3 = __shfl_sync(0xffffffffu, b3, a_src);
    const uint32_t rb0 = (t & 1) ? v1 : v0;
    const uint32_t rb1 = (t & 1) ? v3 : v2;
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(acc.m[p][0]), "+f"(acc.m[p][1]), "+f"(acc.m[p][2]), "+f"(acc.m[p][3])
        : "r"(A.ra0[p]), "r"(A.ra1[p]), "r"(rb0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(acc.m[p][0]), "+f"(acc.m[p][1]), "+f"(acc.m[p][2]), "+f"(acc.m[p][3])
        : "r"(A.ra2[p]), "r"(A.ra3[p]), "r"(rb1));
  }
#else
  tc2_mma(acc.d, A.a0, A.a1, b0, b1, acc.d);
  tc2_mma(acc.d, A.a2, A.a3, b2, b3, acc.d);
#endif
}

__device__ __forceinline__ void tc2_mma_unpack(float (&d)[8], const Tc2Acc& acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3;
  const int r0 = (lane & 1) | ((lane >> 2) & 4), tc_base = (lane >> 1) & 1;
  const bool is_s1 = (lane & 8) != 0;
  const int src_base = 4 * r0 + tc_base + ((q & 1) ? 8 : 0);
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const float m0 = acc.m[p][0], m1 = acc.m[p][1], m2 = acc.m[p][2], m3 = acc.m[p][3];
    const float t_e = __shfl_xor_sync(0xffffffffu, is_s1 ? m0 : m2, 8);
    const float t_o = __shfl_xor_sync(0xffffffffu, is_s1 ? m1 : m3, 8);
    const float row0_e = is_s1 ? t_e : m0, row0_o = is_s1 ? t_o : m1;
    const float row1_e = is_s1 ? m2 : t_e, row1_o = is_s1 ? m3 : t_o;
#pragma unroll
    for (int c_hi = 0; c_hi < 2; ++c_hi) {
      const int src = src_base + 2 * c_hi;
      const float v00 = __shfl_sync(0xffffffffu, row0_e, src), v01 = __shfl_sync(0xffffffffu, row0_o, src);
      const float v10 = __shfl_sync(0xffffffffu, row1_e, src), v11 = __shfl_sync(0xffffffffu, row1_o, src);
      if ((q >> 1) == p) {
        const int base = 4 * c_hi;
        d[base + 0] = v00;
        d[base + 1] = v01;
        d[base + 2] = v10;
        d[base + 3] = v11;
      }
    }
  }
#else
#pragma unroll
  for (int i = 0; i < 8; ++i) d[i] = acc.d[i];
#endif
}
// two bytes of qv (picked by sel 0x4140 / 0x4342) -> half2 of (byte - bias), exact (bytes 0..255, kbias2 = 1024 + bias)
__device__ __forceinline__ uint32_t tc2_code2(uint32_t qv, uint32_t sel, uint32_t kbias2) {
  const uint32_t raw = __byte_perm(qv, 0x64646464u, sel);  // {0x64, b} per half: 1024 + b
  const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&raw), *reinterpret_cast<const __half2*>(&kbias2));
  return *reinterpret_cast<const uint32_t*>(&h);
}
// aligned words [p & ~3, + 4 N) (the funnel shift by (p & 3) * 8 happens at use, so the loads stay in flight)
template <int N>
__device__ __forceinline__ void tc2_words(const uint8_t* p, uint32_t (&w)[N]) {
  const uint32_t* q = reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(p) & ~uintptr_t(3));
#pragma unroll
  for (int i = 0; i < N; ++i) w[i] = wld(q + i);
}


namespace tc2v3 {

inline constexpr int kTc2Slots = 6, kTc2WsFloats = 16 * 32768, kTc2MaxTiles = 4096;

// Formats: QK (columns per super-block), BLOCK (bytes), HALVES (half steps per super-block, KH columns each), WORDS
// (aligned words that cover a block whatever its 4-byte alignment), RS (shared-memory row stride in words), the
// lane's words of a half step read from its A row's shared copy, the A row's scales, the A fragments.
template <int F> struct Tc2;

// Q6_K: 210-byte super-blocks (ql[128], qh[64], sc[16] int8, d fp16), two halves of 128 columns. In half n, ql byte l
// (0..63) holds column l (low nibble) and l + 64 (high nibble); qh byte l (0..31) bits 0-1 / 2-3 / 4-5 / 6-7 the two
// high bits of columns l / l + 32 / l + 64 / l + 96; sub-block j (16 columns 16 j ..) has scale sc[8 n + j].
// Quadpair qp: low sub-block qp (columns 16 qp + 4 m + 0..3, m = 0..3) and high sub-block 4 + qp (+ 64). Blocks are
// 2-byte aligned; every region offset inside a block is a multiple of 4, so one shift (block address & 3) serves all.
// RS = 72 words: 16-byte aligned rows, = 8 mod 32 so a quarter warp's 16-byte fragment reads hit distinct banks.
template <> struct Tc2<T_Q6_K> {
  static constexpr int QK = 256, BLOCK = 210, HALVES = 2, KH = 128, WORDS = 53, RS = 72;
  struct Raw { uint32_t ql[5], qh[5], sc[3], d, sh; };
  static __device__ __forceinline__ void read(const uint32_t* srow, int half, int qp, uint32_t sh, Raw& r) {
    const int oq = 16 * half + 4 * qp, oh = 32 + 8 * half + 4 * (qp & 1), os = 48 + 2 * half;
    const uint4 a = *reinterpret_cast<const uint4*>(srow + oq);
    const uint4 b = *reinterpret_cast<const uint4*>(srow + oh);
    const uint2 c = *reinterpret_cast<const uint2*>(srow + os);
    r.ql[0] = a.x, r.ql[1] = a.y, r.ql[2] = a.z, r.ql[3] = a.w, r.ql[4] = srow[oq + 4];
    r.qh[0] = b.x, r.qh[1] = b.y, r.qh[2] = b.z, r.qh[3] = b.w, r.qh[4] = srow[oh + 4];
    r.sc[0] = c.x, r.sc[1] = c.y, r.sc[2] = srow[os + 2];
    r.d = srow[52];
    r.sh = sh;
  }
  // the A row's scales of quadpair qp's low / high sub-block, exact fp32 (d * sc)
  static __device__ __forceinline__ void scales(const Raw& r, int qp, float& s_lo, float& s_hi) {
    const float d = f16f((r.d >> r.sh) & 0xffffu);
    const uint32_t w0 = __funnelshift_r(r.sc[0], r.sc[1], r.sh), w1 = __funnelshift_r(r.sc[1], r.sc[2], r.sh);
    const uint32_t sel = 0x7540u | static_cast<uint32_t>(qp);
    s_lo = __fmul_rn(d, sel_f<128>(w0 ^ 0x80808080u, sel));  // sc[8 n + qp]
    s_hi = __fmul_rn(d, sel_f<128>(w1 ^ 0x80808080u, sel));  // sc[8 n + 4 + qp]
  }
  // A fragment of k-step m (0..3) of the low (hs = 0) or high (1) sub-block: 4 codes q - 32 as two half2
  static __device__ __forceinline__ void frag(const Raw& r, int qp, int m, int hs, uint32_t& a0, uint32_t& a1) {
    const uint32_t l = __funnelshift_r(r.ql[m], r.ql[m + 1], r.sh), qh = __funnelshift_r(r.qh[m], r.qh[m + 1], r.sh);
    const int bl = 2 * (qp >> 1) + 4 * hs;
    const uint32_t l4 = hs ? (l >> 4) & 0x0F0F0F0Fu : l & 0x0F0F0F0Fu;
    const uint32_t qv = l4 | (((qh >> bl) & 0x03030303u) << 4);
    a0 = tc2_code2(qv, 0x4140u, 0x64206420u);  // 1056 = 1024 + 32
    a1 = tc2_code2(qv, 0x4342u, 0x64206420u);
  }
  // column of k-step m of sub-block hs inside the half
  static __device__ __forceinline__ int col(int qp, int m, int hs) { return 64 * hs + 16 * qp + 4 * m; }
};

template <int F> struct Tc2Ok { static constexpr bool value = false; };
template <> struct Tc2Ok<T_Q6_K> { static constexpr bool value = true; };


}  // namespace tc2v3

namespace tc2x {

template <int F> struct Tx;

// byte k (0..11) of the 12 K-quant scale bytes held in three words
__device__ __forceinline__ int kbyte(uint32_t s0, uint32_t s1, uint32_t s2, int k) {
  const uint32_t w = k < 4 ? s0 : (k < 8 ? s1 : s2);
  return static_cast<int>((w >> (8 * (k & 3))) & 0xffu);
}
// ggml get_scale_min_k4: 6-bit scale and min of sub-block j
__device__ __forceinline__ void k4_scm(uint32_t s0, uint32_t s1, uint32_t s2, int j, int& sc, int& m) {
  if (j < 4) {
    sc = kbyte(s0, s1, s2, j) & 63;
    m = kbyte(s0, s1, s2, j + 4) & 63;
  } else {
    sc = (kbyte(s0, s1, s2, j + 4) & 0xF) | ((kbyte(s0, s1, s2, j - 4) >> 6) << 4);
    m = (kbyte(s0, s1, s2, j + 4) >> 4) | ((kbyte(s0, s1, s2, j) >> 6) << 4);
  }
}
struct KRaw {
  uint32_t q[8], qh[4], d;
  int sc_lo, sc_hi, m_lo, m_hi, b_lo;
};

// Q4_K: 144-byte super-blocks (d, dmin fp16, scales[12], qs[128]); 64-column group j: qs bytes 32 j .. 32 j + 31, low
// nibbles = columns 64 j + l, high nibbles = 64 j + 32 + l. Blocks are 4-byte aligned (no shift).
template <> struct Tx<T_Q4_K> {
  static constexpr int QK = 256, BLOCK = 144, HALVES = 2, KH = 128, WORDS = 36, RS = 40;
  static constexpr bool MIN = true;
  using Raw = KRaw;
  static __device__ __forceinline__ void read(const uint32_t* srow, int half, int qp, uint32_t, Raw& r) {
    const int o = 4 + 16 * half + 4 * (qp & 1);
    const uint4 a = *reinterpret_cast<const uint4*>(srow + o), b = *reinterpret_cast<const uint4*>(srow + o + 8);
    r.q[0] = a.x, r.q[1] = a.y, r.q[2] = a.z, r.q[3] = a.w, r.q[4] = b.x, r.q[5] = b.y, r.q[6] = b.z, r.q[7] = b.w;
    r.d = srow[0];
    const int j = 4 * half + (qp >> 1);
    k4_scm(srow[1], srow[2], srow[3], j, r.sc_lo, r.m_lo);
    k4_scm(srow[1], srow[2], srow[3], j + 2, r.sc_hi, r.m_hi);
  }
  static __device__ __forceinline__ void scales(const Raw& r, float& s_lo, float& s_hi, float& m_lo, float& m_hi) {
    const float d = f16f(r.d & 0xffffu), dm = f16f(r.d >> 16);
    s_lo = __fmul_rn(d, static_cast<float>(r.sc_lo)), s_hi = __fmul_rn(d, static_cast<float>(r.sc_hi));
    m_lo = __fmul_rn(dm, static_cast<float>(r.m_lo)), m_hi = __fmul_rn(dm, static_cast<float>(r.m_hi));
  }
  static __device__ __forceinline__ void frag(const Raw& r, int qp, int m, int hs, uint32_t& a0, uint32_t& a1) {
    const uint32_t w = r.q[4 * hs + m];
    const uint32_t c = (qp >> 1) ? (w >> 4) & 0x0F0F0F0Fu : w & 0x0F0F0F0Fu;
    a0 = tc2_code2(c, 0x4140u, 0x64006400u);  // 1024: q exact
    a1 = tc2_code2(c, 0x4342u, 0x64006400u);
  }
  static __device__ __forceinline__ int col(int qp, int m, int hs) { return 64 * hs + 16 * qp + 4 * m; }
};

// Q5_K: 176-byte super-blocks (d, dmin, scales[12], qh[32], qs[128]); qs as Q4_K, the fifth bit of column 64 j + l is
// qh[l] bit 2 j, of 64 j + 32 + l bit 2 j + 1.
template <> struct Tx<T_Q5_K> {
  static constexpr int QK = 256, BLOCK = 176, HALVES = 2, KH = 128, WORDS = 44, RS = 72;
  static constexpr bool MIN = true;
  using Raw = KRaw;
  static __device__ __forceinline__ void read(const uint32_t* srow, int half, int qp, uint32_t, Raw& r) {
    const int o = 12 + 16 * half + 4 * (qp & 1);
    const uint4 a = *reinterpret_cast<const uint4*>(srow + o), b = *reinterpret_cast<const uint4*>(srow + o + 8);
    const uint4 h = *reinterpret_cast<const uint4*>(srow + 4 + 4 * (qp & 1));
    r.q[0] = a.x, r.q[1] = a.y, r.q[2] = a.z, r.q[3] = a.w, r.q[4] = b.x, r.q[5] = b.y, r.q[6] = b.z, r.q[7] = b.w;
    r.qh[0] = h.x, r.qh[1] = h.y, r.qh[2] = h.z, r.qh[3] = h.w;
    r.d = srow[0];
    const int j = 4 * half + (qp >> 1);
    k4_scm(srow[1], srow[2], srow[3], j, r.sc_lo, r.m_lo);
    k4_scm(srow[1], srow[2], srow[3], j + 2, r.sc_hi, r.m_hi);
    r.b_lo = 4 * half + (qp >> 1);
  }
  static __device__ __forceinline__ void scales(const Raw& r, float& s_lo, float& s_hi, float& m_lo, float& m_hi) {
    Tx<T_Q4_K>::scales(r, s_lo, s_hi, m_lo, m_hi);
  }
  static __device__ __forceinline__ void frag(const Raw& r, int qp, int m, int hs, uint32_t& a0, uint32_t& a1) {
    const uint32_t w = r.q[4 * hs + m];
    const uint32_t lo = (qp >> 1) ? (w >> 4) & 0x0F0F0F0Fu : w & 0x0F0F0F0Fu;
    const uint32_t c = lo | (((r.qh[m] >> (r.b_lo + 2 * hs)) & 0x01010101u) << 4);
    a0 = tc2_code2(c, 0x4140u, 0x64006400u);
    a1 = tc2_code2(c, 0x4342u, 0x64006400u);
  }
  static __device__ __forceinline__ int col(int qp, int m, int hs) { return 64 * hs + 16 * qp + 4 * m; }
};

// IQ4_XS: 136-byte super-blocks (d fp16, scales_h u16, scales_l[4], qs[128]); sub-block ib (32 columns): qs bytes
// 16 ib + j, low nibble = column 32 ib + j, high nibble = 32 ib + 16 + j; value = d (ls - 32) kvalues[nibble].
struct XRaw {
  uint32_t q[8], d, sl;
  int ib_lo;
};
template <> struct Tx<T_IQ4_XS> {
  static constexpr int QK = 256, BLOCK = 136, HALVES = 2, KH = 128, WORDS = 34, RS = 40;
  static constexpr bool MIN = false;
  using Raw = XRaw;
  static __device__ __forceinline__ void read(const uint32_t* srow, int half, int qp, uint32_t, Raw& r) {
    const int ib = 4 * half + (qp >> 1), o = 2 + 4 * ib;  // 8-byte aligned
    const uint2 a0 = *reinterpret_cast<const uint2*>(srow + o), a1 = *reinterpret_cast<const uint2*>(srow + o + 2);
    const uint2 b0 = *reinterpret_cast<const uint2*>(srow + o + 8), b1 = *reinterpret_cast<const uint2*>(srow + o + 10);
    r.q[0] = a0.x, r.q[1] = a0.y, r.q[2] = a1.x, r.q[3] = a1.y, r.q[4] = b0.x, r.q[5] = b0.y, r.q[6] = b1.x, r.q[7] = b1.y;
    r.d = srow[0], r.sl = srow[1], r.ib_lo = ib;
  }
  static __device__ __forceinline__ void scales(const Raw& r, float& s_lo, float& s_hi, float& m_lo, float& m_hi) {
    const float d = f16f(r.d & 0xffffu);
    const uint32_t sh = r.d >> 16;
    const int ib0 = r.ib_lo, ib1 = r.ib_lo + 2;
    const int l0 = static_cast<int>(((r.sl >> (4 * ib0)) & 0xFu) | (((sh >> (2 * ib0)) & 3u) << 4));
    const int l1 = static_cast<int>(((r.sl >> (4 * ib1)) & 0xFu) | (((sh >> (2 * ib1)) & 3u) << 4));
    s_lo = __fmul_rn(d, static_cast<float>(l0 - 32)), s_hi = __fmul_rn(d, static_cast<float>(l1 - 32));
    m_lo = 0.f, m_hi = 0.f;
  }
  static __device__ __forceinline__ void frag(const Raw& r, int qp, int m, int hs, uint32_t& a0, uint32_t& a1) {
    const uint32_t w = r.q[4 * hs + m];
    const uint32_t nb = (qp & 1) ? (w >> 4) & 0x0F0F0F0Fu : w & 0x0F0F0F0Fu;
    // kvalues + 128 = {1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241}
    const uint32_t v = nb & 0x07070707u, t = v | (v >> 4);
    const uint32_t s = (t & 0xFFu) | ((t >> 8) & 0xFF00u);  // the four 3-bit indices as PRMT selector nibbles
    const uint32_t lo = __byte_perm(0x3F2D1801u, 0x766A5D4Fu, s), hi = __byte_perm(0xA6998D81u, 0xF1D9C5B5u, s);
    const uint32_t mk = ((nb >> 3) & 0x01010101u) * 0xFFu;
    const uint32_t c = (hi & mk) | (lo & ~mk);
    a0 = tc2_code2(c, 0x4140u, 0x64806480u);  // 1152 = 1024 + 128
    a1 = tc2_code2(c, 0x4342u, 0x64806480u);
  }
  static __device__ __forceinline__ int col(int qp, int m, int hs) { return 64 * hs + 16 * qp + 4 * m; }
};

// Q6_K: TC2 v3's own traits, adapted to this kernel's interface (routes the Q6_K z GEMV through tc2x so
// the tail-aware split below can serve it; with the same S it is TC2 v3's arithmetic)
template <> struct Tx<T_Q6_K> {
  using B = tc2v3::Tc2<T_Q6_K>;
  static constexpr int QK = B::QK, BLOCK = B::BLOCK, HALVES = B::HALVES, KH = B::KH, WORDS = B::WORDS, RS = B::RS;
  static constexpr bool MIN = false;
  struct Raw { B::Raw b; int qp; };
  static __device__ __forceinline__ void read(const uint32_t* srow, int half, int qp, uint32_t sh, Raw& r) {
    B::read(srow, half, qp, sh, r.b);
    r.qp = qp;
  }
  static __device__ __forceinline__ void scales(const Raw& r, float& s_lo, float& s_hi, float& m_lo, float& m_hi) {
    B::scales(r.b, r.qp, s_lo, s_hi);
    m_lo = 0.f, m_hi = 0.f;
  }
  static __device__ __forceinline__ void frag(const Raw& r, int qp, int m, int hs, uint32_t& a0, uint32_t& a1) { B::frag(r.b, qp, m, hs, a0, a1); }
  static __device__ __forceinline__ int col(int qp, int m, int hs) { return B::col(qp, m, hs); }
};


}  // namespace tc2x

}  // namespace vx::kern::dense
