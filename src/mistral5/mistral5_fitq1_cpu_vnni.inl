// Shared 256-bit VNNI GEMM microkernels (instantiated for BOTH Intel VEX AVX-VNNI and EVEX AVX-512VL+VNNI).
// Expects VX_VNNI_DPBUSD(acc, u8_a, s8_b) to be defined by the includer.

#include "mistral5_fitq1_cpu_tile.inl"

// Single-token streaming VNNI GEMM: 1-inst vpdpbusd directly into int32 for ALL 7 FITQ 1.0 codes!
template <int CODE>
void gemm_rows_t1(const uint32_t* streams, const uint16_t* s_row, float unit, int32_t c256,
                  int row0, int n_rows, int K,
                  const int8_t* x_i8, float x_scale, int32_t x_sum, float* y_out) {
  using T = CodeTraits<CODE>;
  const int tc_n = K >> 4;
  const int tr0 = row0 >> 4;
  const int tr_n = n_rows >> 4;
  alignas(32) uint32_t tmp[T::W_c + 8];

  for (int t_rel = 0; t_rel < tr_n; ++t_rel) {
    const int tr = tr0 + t_rel;
    const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * T::W;
    if (t_rel + 1 < tr_n) {
      _mm_prefetch(reinterpret_cast<const char*>(row_tiles + static_cast<int64_t>(tc_n) * T::W), _MM_HINT_T0);
    }
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256(), acc3 = _mm256_setzero_si256();
    __m256i acc4 = _mm256_setzero_si256(), acc5 = _mm256_setzero_si256();
    __m256i acc6 = _mm256_setzero_si256(), acc7 = _mm256_setzero_si256();

    for (int tc = 0; tc < tc_n; ++tc) {
      const uint32_t* t0 = row_tiles + static_cast<int64_t>(tc) * T::W;
      if (tc + 4 < tc_n) {
        _mm_prefetch(reinterpret_cast<const char*>(t0 + 4 * T::W), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(t0 + 4 * T::W + 16), _MM_HINT_T0);
      }
      const __m256i xv = _mm256_broadcastsi128_si256(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_i8 + (tc << 4))));
      load_tile_circular_simd<CODE>(t0, tmp);
      const __m256i q0 = decode_tile_rowpair_simd<CODE, 0>(t0, tmp);
      const __m256i q1 = decode_tile_rowpair_simd<CODE, 1>(t0, tmp);
      const __m256i q2 = decode_tile_rowpair_simd<CODE, 2>(t0, tmp);
      const __m256i q3 = decode_tile_rowpair_simd<CODE, 3>(t0, tmp);
      const __m256i q4 = decode_tile_rowpair_simd<CODE, 4>(t0, tmp);
      const __m256i q5 = decode_tile_rowpair_simd<CODE, 5>(t0, tmp);
      const __m256i q6 = decode_tile_rowpair_simd<CODE, 6>(t0, tmp);
      const __m256i q7 = decode_tile_rowpair_simd<CODE, 7>(t0, tmp);
      acc0 = VX_VNNI_DPBUSD(acc0, q0, xv);
      acc1 = VX_VNNI_DPBUSD(acc1, q1, xv);
      acc2 = VX_VNNI_DPBUSD(acc2, q2, xv);
      acc3 = VX_VNNI_DPBUSD(acc3, q3, xv);
      acc4 = VX_VNNI_DPBUSD(acc4, q4, xv);
      acc5 = VX_VNNI_DPBUSD(acc5, q5, xv);
      acc6 = VX_VNNI_DPBUSD(acc6, q6, xv);
      acc7 = VX_VNNI_DPBUSD(acc7, q7, xv);
    }

    int32_t sums[16];
    hsum_2x4_epi32_simd(acc0, sums[0], sums[1]);
    hsum_2x4_epi32_simd(acc1, sums[2], sums[3]);
    hsum_2x4_epi32_simd(acc2, sums[4], sums[5]);
    hsum_2x4_epi32_simd(acc3, sums[6], sums[7]);
    hsum_2x4_epi32_simd(acc4, sums[8], sums[9]);
    hsum_2x4_epi32_simd(acc5, sums[10], sums[11]);
    hsum_2x4_epi32_simd(acc6, sums[12], sums[13]);
    hsum_2x4_epi32_simd(acc7, sums[14], sums[15]);

    const int base_row = tr << 4;
    const __m256 sr0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + base_row))),
                                     _mm256_set1_ps(unit));
    const __m256 sr1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + base_row + 8))),
                                     _mm256_set1_ps(unit));
    alignas(32) float sr_arr[16];
    _mm256_store_ps(sr_arr, sr0);
    _mm256_store_ps(sr_arr + 8, sr1);
    float* dst = y_out + static_cast<size_t>(t_rel) * 16u;
    for (int lr = 0; lr < 16; ++lr) {
      dst[lr] = fitq1_epilogue_scale(sums[lr], x_sum, c256, x_scale, sr_arr[lr]);
    }
  }
}

// Multi-token VNNI GEMM (T in [2..64]): unified 1-inst vpdpbusd 2-row-pair x 4-token microkernel for ALL 7 codes!
template <int CODE>
void gemm_rows_multi(const uint32_t* streams, const uint16_t* s_row, float unit, int32_t c256,
                     int row0, int n_rows, int K,
                     const int8_t* const* x_ptrs, const float* x_scales, const int32_t* x_sums,
                     int T, float* y_out, int ld_y) {
  using TTraits = CodeTraits<CODE>;
  const int tc_n = K >> 4;
  const int tr0 = row0 >> 4;
  const int tr_n = n_rows >> 4;
  alignas(32) uint32_t tmp[TTraits::W_c + 8];
  alignas(32) uint8_t q_buf[8][kSubTiles][32];
  alignas(32) __m256i acc_v[kMaxChunkT][8];

  for (int t_rel = 0; t_rel < tr_n; ++t_rel) {
    const int tr = tr0 + t_rel;
    const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * TTraits::W;
    std::memset(acc_v, 0, static_cast<size_t>(T) * 8u * sizeof(__m256i));

    for (int tc0 = 0; tc0 < tc_n; tc0 += kSubTiles) {
      const int kn = (tc_n - tc0 < kSubTiles) ? (tc_n - tc0) : kSubTiles;
      if (tc0 + kSubTiles < tc_n) {
        _mm_prefetch(reinterpret_cast<const char*>(row_tiles + static_cast<int64_t>(tc0 + kSubTiles) * TTraits::W),
                     _MM_HINT_T0);
      }
      for (int k = 0; k < kn; ++k) {
        const uint32_t* tile = row_tiles + static_cast<int64_t>(tc0 + k) * TTraits::W;
        load_tile_circular_simd<CODE>(tile, tmp);
        const __m256i q0 = decode_tile_rowpair_simd<CODE, 0>(tile, tmp);
        const __m256i q1 = decode_tile_rowpair_simd<CODE, 1>(tile, tmp);
        const __m256i q2 = decode_tile_rowpair_simd<CODE, 2>(tile, tmp);
        const __m256i q3 = decode_tile_rowpair_simd<CODE, 3>(tile, tmp);
        const __m256i q4 = decode_tile_rowpair_simd<CODE, 4>(tile, tmp);
        const __m256i q5 = decode_tile_rowpair_simd<CODE, 5>(tile, tmp);
        const __m256i q6 = decode_tile_rowpair_simd<CODE, 6>(tile, tmp);
        const __m256i q7 = decode_tile_rowpair_simd<CODE, 7>(tile, tmp);
        _mm256_store_si256(reinterpret_cast<__m256i*>(q_buf[0][k]), q0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(q_buf[1][k]), q1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(q_buf[2][k]), q2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(q_buf[3][k]), q3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(q_buf[4][k]), q4);
        _mm256_store_si256(reinterpret_cast<__m256i*>(q_buf[5][k]), q5);
        _mm256_store_si256(reinterpret_cast<__m256i*>(q_buf[6][k]), q6);
        _mm256_store_si256(reinterpret_cast<__m256i*>(q_buf[7][k]), q7);
      }

      const int col_base = tc0 << 4;
      int t0 = 0;
      for (; t0 + 4 <= T; t0 += 4) {
        const int8_t* xp0 = x_ptrs[t0 + 0] + col_base;
        const int8_t* xp1 = x_ptrs[t0 + 1] + col_base;
        const int8_t* xp2 = x_ptrs[t0 + 2] + col_base;
        const int8_t* xp3 = x_ptrs[t0 + 3] + col_base;

        for (int r2p = 0; r2p < 4; ++r2p) {
          const int ra = r2p << 1;
          const int rb = ra + 1;
          __m256i a0 = acc_v[t0 + 0][ra], a1 = acc_v[t0 + 1][ra], a2 = acc_v[t0 + 2][ra], a3 = acc_v[t0 + 3][ra];
          __m256i b0 = acc_v[t0 + 0][rb], b1 = acc_v[t0 + 1][rb], b2 = acc_v[t0 + 2][rb], b3 = acc_v[t0 + 3][rb];
          for (int k = 0; k < kn; ++k) {
            const __m256i qa = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[ra][k]));
            const __m256i qb = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[rb][k]));
            const int off = k << 4;
            const __m256i x0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp0 + off)));
            a0 = VX_VNNI_DPBUSD(a0, qa, x0);
            b0 = VX_VNNI_DPBUSD(b0, qb, x0);
            const __m256i x1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp1 + off)));
            a1 = VX_VNNI_DPBUSD(a1, qa, x1);
            b1 = VX_VNNI_DPBUSD(b1, qb, x1);
            const __m256i x2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp2 + off)));
            a2 = VX_VNNI_DPBUSD(a2, qa, x2);
            b2 = VX_VNNI_DPBUSD(b2, qb, x2);
            const __m256i x3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp3 + off)));
            a3 = VX_VNNI_DPBUSD(a3, qa, x3);
            b3 = VX_VNNI_DPBUSD(b3, qb, x3);
          }
          acc_v[t0 + 0][ra] = a0; acc_v[t0 + 1][ra] = a1; acc_v[t0 + 2][ra] = a2; acc_v[t0 + 3][ra] = a3;
          acc_v[t0 + 0][rb] = b0; acc_v[t0 + 1][rb] = b1; acc_v[t0 + 2][rb] = b2; acc_v[t0 + 3][rb] = b3;
        }
      }
      for (; t0 < T; ++t0) {
        const int8_t* xp = x_ptrs[t0] + col_base;
        __m256i a0 = acc_v[t0][0], a1 = acc_v[t0][1], a2 = acc_v[t0][2], a3 = acc_v[t0][3];
        __m256i a4 = acc_v[t0][4], a5 = acc_v[t0][5], a6 = acc_v[t0][6], a7 = acc_v[t0][7];
        for (int k = 0; k < kn; ++k) {
          const __m256i xv = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + (k << 4))));
          const __m256i qb0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[0][k]));
          const __m256i qb1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[1][k]));
          const __m256i qb2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[2][k]));
          const __m256i qb3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[3][k]));
          const __m256i qb4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[4][k]));
          const __m256i qb5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[5][k]));
          const __m256i qb6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[6][k]));
          const __m256i qb7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_buf[7][k]));
          a0 = VX_VNNI_DPBUSD(a0, qb0, xv);
          a1 = VX_VNNI_DPBUSD(a1, qb1, xv);
          a2 = VX_VNNI_DPBUSD(a2, qb2, xv);
          a3 = VX_VNNI_DPBUSD(a3, qb3, xv);
          a4 = VX_VNNI_DPBUSD(a4, qb4, xv);
          a5 = VX_VNNI_DPBUSD(a5, qb5, xv);
          a6 = VX_VNNI_DPBUSD(a6, qb6, xv);
          a7 = VX_VNNI_DPBUSD(a7, qb7, xv);
        }
        acc_v[t0][0] = a0; acc_v[t0][1] = a1; acc_v[t0][2] = a2; acc_v[t0][3] = a3;
        acc_v[t0][4] = a4; acc_v[t0][5] = a5; acc_v[t0][6] = a6; acc_v[t0][7] = a7;
      }
    }

    const int base_row = tr << 4;
    const __m256 sr0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + base_row))),
                                     _mm256_set1_ps(unit));
    const __m256 sr1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + base_row + 8))),
                                     _mm256_set1_ps(unit));
    alignas(32) float sr_arr[16];
    _mm256_store_ps(sr_arr, sr0);
    _mm256_store_ps(sr_arr + 8, sr1);

    for (int t = 0; t < T; ++t) {
      float* dst = y_out + static_cast<size_t>(t) * static_cast<size_t>(ld_y) + static_cast<size_t>(t_rel) * 16u;
      const float xs = x_scales[t];
      const int32_t xa = x_sums[t];
      int32_t s16[16];
      for (int r2 = 0; r2 < 8; ++r2) {
        hsum_2x4_epi32_simd(acc_v[t][r2], s16[2 * r2], s16[2 * r2 + 1]);
      }
      for (int lr = 0; lr < 16; ++lr) {
        dst[lr] = fitq1_epilogue_scale(s16[lr], xa, c256, xs, sr_arr[lr]);
      }
    }
  }
}

inline void dispatch_gemm_rows(uint8_t code, const uint32_t* streams, const uint16_t* s_row, float unit, int32_t c256,
                               int row0, int n_rows, int K,
                               const int8_t* const* x_ptrs, const float* x_scales, const int32_t* x_sums,
                               int T, float* y_out, int ld_y) {
  if (T == 1) {
    switch (code) {
      case kCodeT2:   gemm_rows_t1<kCodeT2>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs[0], x_scales[0], x_sums[0], y_out); break;
      case kCodeT2P5: gemm_rows_t1<kCodeT2P5>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs[0], x_scales[0], x_sums[0], y_out); break;
      case kCodeT3:   gemm_rows_t1<kCodeT3>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs[0], x_scales[0], x_sums[0], y_out); break;
      case kCodeT3P5: gemm_rows_t1<kCodeT3P5>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs[0], x_scales[0], x_sums[0], y_out); break;
      case kCodeT4:   gemm_rows_t1<kCodeT4>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs[0], x_scales[0], x_sums[0], y_out); break;
      case kCodeT5:   gemm_rows_t1<kCodeT5>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs[0], x_scales[0], x_sums[0], y_out); break;
      case kCodeT6:   gemm_rows_t1<kCodeT6>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs[0], x_scales[0], x_sums[0], y_out); break;
      default: break;
    }
    return;
  }
  switch (code) {
    case kCodeT2:   gemm_rows_multi<kCodeT2>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    case kCodeT2P5: gemm_rows_multi<kCodeT2P5>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    case kCodeT3:   gemm_rows_multi<kCodeT3>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    case kCodeT3P5: gemm_rows_multi<kCodeT3P5>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    case kCodeT4:   gemm_rows_multi<kCodeT4>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    case kCodeT5:   gemm_rows_multi<kCodeT5>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    case kCodeT6:   gemm_rows_multi<kCodeT6>(streams, s_row, unit, c256, row0, n_rows, K, x_ptrs, x_scales, x_sums, T, y_out, ld_y); break;
    default: break;
  }
}
