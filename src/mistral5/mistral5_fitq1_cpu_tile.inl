// Shared 256-bit SIMD FITQ 1.0 16x16 tile decoder (all 7 packed trellis codes).
// Included inside per-ISA target regions (AVX2, AVX-VNNI, AVX-512VL+VNNI) so all three ISAs
// share one single source of truth with guaranteed zero-overhead inlining across GCC/Clang/MSVC.

// Helper: load tile coarse words into circular stack buffer ONLY for kS==10 (t2p5) / kS==12 (t3).
// For t2/t3p5/t4/t5/t6, decode_tile_rowpair_simd reads directly from `tile` with ZERO stack copy!
template <int CODE>
inline void load_tile_circular_simd(const uint32_t* tile, uint32_t* tmp) {
  using T = CodeTraits<CODE>;
  if constexpr ((T::kS == 8 && T::L == 32) || (T::kS == 6 && T::L == 24)) {
    (void)tile;
    (void)tmp;
  } else {
    tmp[0] = tile[T::W_c - 1];
    std::memcpy(tmp + 1, tile, static_cast<size_t>(T::W_c) * sizeof(uint32_t));
    tmp[T::W_c + 1] = tile[0];
    for (int i = T::W_c + 2; i < T::W_c + 8; ++i) tmp[i] = 0;
  }
}

// Decode 2 consecutive rows (8 steps = 32 uint8 weights: row 2*R2 in low 128b, row 2*R2+1 in high 128b).
// Compile-time R2 eliminates all per-row-pair branches, shuffle selects, and address arithmetic in the hot inner loop!
template <int CODE, int R2>
inline __m256i decode_tile_rowpair_simd(const uint32_t* tile, const uint32_t* tmp) {
  using T = CodeTraits<CODE>;
  __m256i state;
  if constexpr (T::kS == 8 && T::L == 32) {
    (void)tmp;
    // Verified 64/64 exact single-shuffle direct-from-tile extraction for t2, t4, t5, t6 (ZERO copy!)
    const __m256i kShuf = _mm256_setr_epi8(
        7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7,
        11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11);
    __m128i raw;
    if constexpr (R2 == 0) {
      raw = _mm_setr_epi32(static_cast<int>(tile[15]), static_cast<int>(tile[0]), static_cast<int>(tile[1]), 0);
    } else if constexpr (T::W == T::W_c && R2 == 7) {
      raw = _mm_setr_epi32(static_cast<int>(tile[13]), static_cast<int>(tile[14]), static_cast<int>(tile[15]), 0);
    } else {
      raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + (R2 << 1) - 1));
    }
    state = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(raw), kShuf);
  } else if constexpr (T::kS == 6 && T::L == 24) {
    (void)tmp;
    // Verified 64/64 exact 3-cycle direct-from-tile shuffle + shift for t3p5 (ZERO copy, ZERO branch!)
    constexpr int k = R2 >> 1;
    constexpr int p = R2 & 1;
    __m128i raw;
    if constexpr (R2 == 0) {
      raw = _mm_setr_epi32(static_cast<int>(tile[11]), static_cast<int>(tile[0]),
                           static_cast<int>(tile[1]), static_cast<int>(tile[2]));
    } else if constexpr (R2 == 7) {
      raw = _mm_setr_epi32(static_cast<int>(tile[9]), static_cast<int>(tile[10]),
                           static_cast<int>(tile[11]), static_cast<int>(tile[0]));
    } else {
      raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + 3 * k + p - 1));
    }
    const __m256i kShuf = p
        ? _mm256_setr_epi8(
              5, 6, 7, 0, 4, 5, 6, 7, 11, 4, 5, 6, 10, 11, 4, 5,
              10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11, 15, 8, 9, 10)
        : _mm256_setr_epi8(
              7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7,
              4, 5, 6, 7, 11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4);
    const __m256i kShift = _mm256_setr_epi32(2, 4, 6, 8, 2, 4, 6, 8);
    const __m256i v = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(raw), kShuf);
    state = _mm256_and_si256(_mm256_srlv_epi32(v, kShift), _mm256_set1_epi32(0x00FFFFFF));
  } else {
    // kS == 10 (t2p5) or kS == 12 (t3): branchless SIMD 8-step funnel shift from tmp[w0..w0+7] (ZERO scalar loop!).
    constexpr int base_step = R2 << 3;
    constexpr int rb0 = (base_step + 1) * T::kS;
    constexpr int rb1 = (base_step + 2) * T::kS;
    constexpr int rb2 = (base_step + 3) * T::kS;
    constexpr int rb3 = (base_step + 4) * T::kS;
    constexpr int rb4 = (base_step + 5) * T::kS;
    constexpr int rb5 = (base_step + 6) * T::kS;
    constexpr int rb6 = (base_step + 7) * T::kS;
    constexpr int rb7 = (base_step + 8) * T::kS;
    constexpr int w0 = rb0 >> 5;
    const __m256i words = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tmp + w0));
    const __m256i idx_hi = _mm256_setr_epi32(
        (rb0 >> 5) - w0, (rb1 >> 5) - w0, (rb2 >> 5) - w0, (rb3 >> 5) - w0,
        (rb4 >> 5) - w0, (rb5 >> 5) - w0, (rb6 >> 5) - w0, (rb7 >> 5) - w0);
    const __m256i idx_lo = _mm256_setr_epi32(
        (rb0 >> 5) - w0 + 1, (rb1 >> 5) - w0 + 1, (rb2 >> 5) - w0 + 1, (rb3 >> 5) - w0 + 1,
        (rb4 >> 5) - w0 + 1, (rb5 >> 5) - w0 + 1, (rb6 >> 5) - w0 + 1, (rb7 >> 5) - w0 + 1);
    const __m256i sh_l = _mm256_setr_epi32(
        rb0 & 31, rb1 & 31, rb2 & 31, rb3 & 31, rb4 & 31, rb5 & 31, rb6 & 31, rb7 & 31);
    const __m256i sh_r = _mm256_setr_epi32(
        32 - (rb0 & 31), 32 - (rb1 & 31), 32 - (rb2 & 31), 32 - (rb3 & 31),
        32 - (rb4 & 31), 32 - (rb5 & 31), 32 - (rb6 & 31), 32 - (rb7 & 31));
    const __m256i w_hi = _mm256_permutevar8x32_epi32(words, idx_hi);
    const __m256i w_lo = _mm256_permutevar8x32_epi32(words, idx_lo);
    state = _mm256_or_si256(_mm256_sllv_epi32(w_hi, sh_l), _mm256_srlv_epi32(w_lo, sh_r));
  }

  if constexpr (!T::is_split) {
    const __m256i kK = _mm256_setr_epi32(
        static_cast<int>(kSyAvK[0]), static_cast<int>(kSyAvK[1]),
        static_cast<int>(kSyAvK[2]), static_cast<int>(kSyAvK[3]),
        static_cast<int>(kSyAvK[0]), static_cast<int>(kSyAvK[1]),
        static_cast<int>(kSyAvK[2]), static_cast<int>(kSyAvK[3]));
    const __m256i r1 = _mm256_mullo_epi32(state, kK);
    const __m256i m = _mm256_and_si256(r1, _mm256_set1_epi32(static_cast<int>(0x87878787u)));
    return _mm256_add_epi32(_mm256_mullo_epi32(m, _mm256_set1_epi32(0x11)), r1);
  } else {
    const uint32_t* wf = tile + T::W_c;
    __m256i f;
    if constexpr (T::f_bits == 2) {
      const __m128i lo = _mm_set1_epi32(static_cast<int>(wf[2 * R2]));
      const __m128i hi = _mm_set1_epi32(static_cast<int>(wf[2 * R2 + 1]));
      const __m256i fw = _mm256_set_m128i(hi, lo);
      const __m256i sh = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
      f = _mm256_and_si256(_mm256_srlv_epi32(fw, sh), _mm256_set1_epi32(0x03030303));
    } else if constexpr (T::f_bits == 4) {
      const __m128i v4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wf + 4 * R2));
      const __m128i lo = _mm_unpacklo_epi32(v4, v4);
      const __m128i hi = _mm_unpackhi_epi32(v4, v4);
      const __m256i fw = _mm256_set_m128i(hi, lo);
      const __m256i sh = _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4);
      f = _mm256_and_si256(_mm256_srlv_epi32(fw, sh), _mm256_set1_epi32(0x0F0F0F0F));
    } else {
      // Branchless SIMD t5 (f_bits==3) extraction: 0 stack store-forwarding stalls!
      const __m256i wvec = _mm256_zextsi128_si256(_mm_setr_epi32(
          static_cast<int>(wf[3 * R2]), static_cast<int>(wf[3 * R2 + 1]),
          static_cast<int>(wf[3 * R2 + 2]), 0));
      const __m256i va = _mm256_permutevar8x32_epi32(wvec, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 0, 1));
      const __m256i vb = _mm256_permutevar8x32_epi32(wvec, _mm256_setr_epi32(3, 3, 3, 3, 3, 3, 1, 2));
      const __m256i sh_a = _mm256_setr_epi32(0, 3, 0, 3, 0, 3, 6, 7);
      const __m256i sh_b = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 4, 5);
      const __m256i m_a = _mm256_setr_epi32(
          0x07070707, 0x07070707, 0x07070707, 0x07070707,
          0x07070707, 0x07070707, 0x03030303, 0x01010101);
      const __m256i m_b = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0x04040404, 0x06060606);
      f = _mm256_or_si256(
          _mm256_and_si256(_mm256_srlv_epi32(va, sh_a), m_a),
          _mm256_and_si256(_mm256_srlv_epi32(vb, sh_b), m_b));
    }

    const __m256i kK0 = _mm256_setr_epi32(
        static_cast<int>(kFitqK0[0]), static_cast<int>(kFitqK0[1]),
        static_cast<int>(kFitqK0[2]), static_cast<int>(kFitqK0[3]),
        static_cast<int>(kFitqK0[0]), static_cast<int>(kFitqK0[1]),
        static_cast<int>(kFitqK0[2]), static_cast<int>(kFitqK0[3]));
    const __m256i kNib = _mm256_set1_epi32(0x0F0F0F0F);
    const __m256i A = _mm256_mullo_epi32(state, kK0);
    __m256i c = _mm256_add_epi8(_mm256_and_si256(A, kNib), _mm256_and_si256(_mm256_srli_epi32(A, 4), kNib));
    if constexpr (!T::is_q2) {
      const __m256i kK1 = _mm256_setr_epi32(
          static_cast<int>(kFitqK1[0]), static_cast<int>(kFitqK1[1]),
          static_cast<int>(kFitqK1[2]), static_cast<int>(kFitqK1[3]),
          static_cast<int>(kFitqK1[0]), static_cast<int>(kFitqK1[1]),
          static_cast<int>(kFitqK1[2]), static_cast<int>(kFitqK1[3]));
      const __m256i B_ = _mm256_mullo_epi32(state, kK1);
      c = _mm256_add_epi8(c, _mm256_and_si256(B_, kNib));
    }

    if constexpr (T::sc == 1 && T::delta == 4) {
      // f <= 3 in every byte, so 16-bit << 2 never bleeds across bytes (1 inst instead of 3 add_epi8!)
      return _mm256_add_epi8(c, _mm256_slli_epi16(f, 2));
    } else if constexpr (T::sc == 4 && T::delta == 7) {
      // c <= 45 -> 4*c <= 180; f <= 7 -> 7*f <= 49; sum <= 229
      const __m256i c2 = _mm256_add_epi8(c, c);
      const __m256i c4 = _mm256_add_epi8(c2, c2);
      const __m256i f2 = _mm256_add_epi8(f, f);
      const __m256i f4 = _mm256_add_epi8(f2, f2);
      const __m256i f7 = _mm256_sub_epi8(_mm256_add_epi8(f4, f4), f);
      return _mm256_add_epi8(c4, f7);
    } else {
      // sc == 4, delta == 3 (t6): 4*c <= 180, 3*f <= 45, sum <= 225
      const __m256i c2 = _mm256_add_epi8(c, c);
      const __m256i c4 = _mm256_add_epi8(c2, c2);
      const __m256i f3 = _mm256_add_epi8(_mm256_add_epi8(f, f), f);
      return _mm256_add_epi8(c4, f3);
    }
  }
}

// Horizontal sum of two 128-bit lanes of 4x int32 each -> out0 (low lane sum), out1 (high lane sum).
inline void hsum_2x4_epi32_simd(__m256i v, int32_t& out0, int32_t& out1) {
  const __m256i h1 = _mm256_hadd_epi32(v, v);
  const __m256i h2 = _mm256_hadd_epi32(h1, h1);
  out0 = _mm_cvtsi128_si32(_mm256_castsi256_si128(h2));
  out1 = _mm_cvtsi128_si32(_mm256_extracti128_si256(h2, 1));
}
