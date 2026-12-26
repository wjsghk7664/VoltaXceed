#include "model/engram_adapter.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>

#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
#include <immintrin.h>
#endif

#include "core/error.h"
#include "platform/platform.h"

namespace axd::model {

namespace {

constexpr char kVxegMagic[8] = {'V', 'X', 'E', 'G', '0', '0', '0', '1'};
constexpr uint32_t kVxegVersion = 1u;

inline size_t align64_sz(size_t n) noexcept { return (n + 63u) & ~size_t(63u); }

// Portable IEEE-754 binary16 -> binary32 scalar conversion (exact for normals, subnormals, zero, inf/nan).
inline float fp16_bits_to_f32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(float));
  return out;
}

inline void convert_fp16_row_to_f32(const uint16_t* src, float* dst, int n) noexcept {
  int i = 0;
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
  for (; i + 8 <= n; i += 8) {
    const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    const __m256 f8 = _mm256_cvtph_ps(h8);
    _mm256_storeu_ps(dst + i, f8);
  }
#endif
  for (; i < n; ++i) {
    dst[i] = fp16_bits_to_f32(src[i]);
  }
}

struct VxegHeader {
  char magic[8];
  uint32_t version;
  uint32_t hidden_size;
  uint32_t table_size;
  uint32_t per_hash_dim;
  uint32_t num_hashes;
  uint32_t num_suffix;
  uint32_t num_prev;
  uint32_t num_layers;
  float alpha;
  uint8_t reserved[20];
};
static_assert(sizeof(VxegHeader) == 64, "VXEG header must be exactly 64 bytes");

void read_aligned_block(std::ifstream& f, void* dst, size_t nbytes, const char* what) {
  // Chunked I/O (<= 128 MiB/call) avoids 32-bit _read / POSIX read(2) 2 GiB truncation on large (>4 GB) .vxeg tables.
  constexpr size_t kChunkBytes = size_t(128) * 1024u * 1024u;
  char* p = static_cast<char*>(dst);
  size_t rem = nbytes;
  while (rem > 0) {
    const size_t take = std::min(rem, kChunkBytes);
    if (!f.read(p, static_cast<std::streamsize>(take))) {
      vx::fail("load_engram_vxeg: truncated file while reading {}", what);
    }
    p += take;
    rem -= take;
  }
  const size_t pad = align64_sz(nbytes) - nbytes;
  if (pad > 0) {
    char skip[64];
    if (!f.read(skip, static_cast<std::streamsize>(pad))) {
      vx::fail("load_engram_vxeg: truncated padding after {}", what);
    }
  }
}

void write_aligned_block(std::ofstream& f, const void* src, size_t nbytes) {
  constexpr size_t kChunkBytes = size_t(128) * 1024u * 1024u;
  const char* p = static_cast<const char*>(src);
  size_t rem = nbytes;
  while (rem > 0) {
    const size_t take = std::min(rem, kChunkBytes);
    f.write(p, static_cast<std::streamsize>(take));
    p += take;
    rem -= take;
  }
  const size_t pad = align64_sz(nbytes) - nbytes;
  if (pad > 0) {
    static constexpr char kZeros[64] = {};
    f.write(kZeros, static_cast<std::streamsize>(pad));
  }
}

}  // namespace

int32_t EngramAdapter::hash_ngram(const int32_t* rev_toks, int n, int h, bool is_prev) const noexcept {
  if (hash_mode == 1u) {
    static constexpr uint64_t kIndepSeeds[8] = {
        0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL,
        0x94D049BB133111EBULL, 0xD6E8FEB86659FD93ULL,
        0xA0761D6478BD642FULL, 0xE7037ED1A0B428DBULL,
        0x8EBC6AF09C88C6E3ULL, 0x589965CC75374CC3ULL,
    };
    static constexpr uint64_t kIndepMults[8] = {
        0x2545F4914F6CDD1DULL, 0x369DEA0F31A53F85ULL,
        0x6A09E667F3BCC909ULL, 0xBB67AE8584CAA73BULL,
        0x3C6EF372FE94F82BULL, 0xA54FF53A5F1D36F1ULL,
        0x510E527FADE682D1ULL, 0x9B05688C2B3E6C1FULL,
    };
    uint64_t z = kIndepSeeds[h & 7] ^
                 (static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ULL) ^
                 (is_prev ? 0xD1B54A32D192ED03ULL : 0ULL);
    for (int j = 0; j < n; ++j) {
      const uint64_t tok = static_cast<uint64_t>(static_cast<uint32_t>(rev_toks[j]));
      const uint64_t x = tok + kIndepSeeds[(h + j) & 7];
      const uint64_t mj = kIndepMults[h & 7] + static_cast<uint64_t>(j) * 0x94D049BB133111EBULL;
      z ^= x * mj;
      z ^= z >> 30;
      z *= 0xBF58476D1CE4E5B9ULL;
      z ^= z >> 27;
    }
    z *= 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return static_cast<int32_t>(z % static_cast<uint64_t>(table_size));
  }

  int64_t acc = 0;
  for (int j = 0; j < n; ++j) {
    const int64_t mult = kEngramHashMultBase + kEngramHashMultStep * static_cast<int64_t>(j);
    acc += static_cast<int64_t>(rev_toks[j]) * mult;
  }
  const int64_t seed =
      (is_prev ? kEngramPrevSeedOffset : 0LL) + 10000LL * static_cast<int64_t>(n) + 97LL * static_cast<int64_t>(h);
  const int64_t m = static_cast<int64_t>(table_size);
  int64_t r = (acc + seed) % m;
  if (r < 0) r += m;
  return static_cast<int32_t>(r);
}

bool EngramAdapter::gather_one_token(const int32_t* rev_ctx, int avail, float* out_row_f32) const noexcept {
  constexpr int kMaxGroups = 16;
  constexpr int kMaxHashes = 8;
  int32_t buckets[kMaxGroups][kMaxHashes];
  uint8_t group_on[kMaxGroups];

  bool any_active = false;
  int g = 0;

  // 1) Suffix n-grams: rev_ctx[0..n-1] = (x_t, x_{t-1}, ..., x_{t-n+1})
  for (int n : ngram_orders) {
    bool ok = (avail >= n);
    if (ok) {
      for (int h = 0; h < num_hashes; ++h) {
        const int ti = g * num_hashes + h;
        const int32_t b = hash_ngram(rev_ctx, n, h, /*is_prev=*/false);
        buckets[g][h] = b;
        if (!is_occupied(ti, b)) {
          ok = false;
          break;
        }
      }
    }
    group_on[g] = ok ? 1u : 0u;
    any_active |= ok;
    ++g;
  }

  // 2) Previous-context n-grams: rev_ctx[1..n] = (x_{t-1}, ..., x_{t-n})
  for (int n : prev_ngram_orders) {
    bool ok = (avail >= n + 1);
    if (ok) {
      for (int h = 0; h < num_hashes; ++h) {
        const int ti = g * num_hashes + h;
        const int32_t b = hash_ngram(rev_ctx + 1, n, h, /*is_prev=*/true);
        buckets[g][h] = b;
        if (!is_occupied(ti, b)) {
          ok = false;
          break;
        }
      }
    }
    group_on[g] = ok ? 1u : 0u;
    any_active |= ok;
    ++g;
  }

  // Fast OOD zero-overhead path: skip all FP16 dequantization!
  if (!any_active) {
    std::memset(out_row_f32, 0, static_cast<size_t>(concat_dim) * sizeof(float));
    return false;
  }

  const size_t dh = static_cast<size_t>(per_hash_dim);
  const size_t table_stride = static_cast<size_t>(table_size) * dh;
  for (int gi = 0; gi < num_groups; ++gi) {
    const size_t group_dst_off = static_cast<size_t>(gi * num_hashes) * dh;
    if (!group_on[gi]) {
      std::memset(out_row_f32 + group_dst_off, 0, static_cast<size_t>(num_hashes) * dh * sizeof(float));
      continue;
    }
    for (int h = 0; h < num_hashes; ++h) {
      const int ti = gi * num_hashes + h;
      const uint16_t* src = tables_fp16.data() + static_cast<size_t>(ti) * table_stride +
                            static_cast<size_t>(buckets[gi][h]) * dh;
      convert_fp16_row_to_f32(src, out_row_f32 + group_dst_off + static_cast<size_t>(h) * dh, per_hash_dim);
    }
  }
  return true;
}

int EngramAdapter::gather_linear(std::span<const int32_t> history,
                                 const int32_t* tokens,
                                 int M,
                                 float* out_c_f32,
                                 uint8_t* out_active_u8) const noexcept {
  if (M <= 0 || !tokens) return 0;
  constexpr int kMaxCtx = 16;
  const int need = std::min(kMaxCtx, max_history_need + 1);
  const int hist_len = static_cast<int>(history.size());
  int n_active = 0;
  int32_t rev_ctx[kMaxCtx];
  for (int m = 0; m < M; ++m) {
    int avail = 0;
    for (int k = 0; k < need; ++k) {
      const int idx_in_chunk = m - k;
      if (idx_in_chunk >= 0) {
        rev_ctx[avail++] = tokens[idx_in_chunk];
      } else {
        const int h_idx = hist_len + idx_in_chunk;
        if (h_idx >= 0) {
          rev_ctx[avail++] = history[static_cast<size_t>(h_idx)];
        } else {
          break;
        }
      }
    }
    const bool act = gather_one_token(rev_ctx, avail, out_c_f32 + static_cast<size_t>(m) * static_cast<size_t>(concat_dim));
    out_active_u8[m] = act ? 1u : 0u;
    if (act) ++n_active;
  }
  return n_active;
}

int EngramAdapter::gather_tree(std::span<const int32_t> history,
                               const int32_t* tokens,
                               const int32_t* parent,
                               int M,
                               float* out_c_f32,
                               uint8_t* out_active_u8) const noexcept {
  if (M <= 0 || !tokens) return 0;
  if (parent == nullptr) {
    return gather_linear(history, tokens, M, out_c_f32, out_active_u8);
  }
  constexpr int kMaxCtx = 16;
  const int need = std::min(kMaxCtx, max_history_need + 1);
  const int hist_len = static_cast<int>(history.size());
  int n_active = 0;
  int32_t rev_ctx[kMaxCtx];
  for (int m = 0; m < M; ++m) {
    int avail = 0;
    int cur = m;
    while (avail < need && cur >= 0) {
      rev_ctx[avail++] = tokens[cur];
      cur = (cur == 0) ? -1 : parent[cur];
    }
    int h_pos = hist_len - 1;
    while (avail < need && h_pos >= 0) {
      rev_ctx[avail++] = history[static_cast<size_t>(h_pos--)];
    }
    const bool act = gather_one_token(rev_ctx, avail, out_c_f32 + static_cast<size_t>(m) * static_cast<size_t>(concat_dim));
    out_active_u8[m] = act ? 1u : 0u;
    if (act) ++n_active;
  }
  return n_active;
}

const EngramLayerWeights* EngramAdapter::find_layer(int l) const noexcept {
  for (const auto& lw : layers) {
    if (lw.layer == l) return &lw;
  }
  return nullptr;
}

double EngramAdapter::occupancy_fill_rate() const noexcept {
  if (occ_bits.empty() || num_tables <= 0 || table_size <= 0) return 0.0;
  uint64_t set_bits = 0;
  for (int ti = 0; ti < num_tables; ++ti) {
    const uint8_t* row = occ_bits.data() + static_cast<size_t>(ti) * static_cast<size_t>(occ_row_bytes);
    const int full_bytes = table_size >> 3;
    for (int b = 0; b < full_bytes; ++b) {
      uint8_t v = row[b];
      while (v) {
        v &= static_cast<uint8_t>(v - 1u);
        ++set_bits;
      }
    }
    const int rem = table_size & 7;
    if (rem > 0) {
      uint8_t v = static_cast<uint8_t>(row[full_bytes] & ((1u << rem) - 1u));
      while (v) {
        v &= static_cast<uint8_t>(v - 1u);
        ++set_bits;
      }
    }
  }
  return static_cast<double>(set_bits) /
         (static_cast<double>(num_tables) * static_cast<double>(table_size));
}

uint64_t EngramAdapter::estimate_vram_bytes(int max_batch) const noexcept {
  uint64_t vram = 0;
  for (const auto& lw : layers) {
    vram += lw.w_proj_fp16.size() * sizeof(uint16_t) +
            (lw.w_m_f32.size() + lw.w_u_f32.size()) * sizeof(float);
  }
  const uint64_t mb = static_cast<uint64_t>(std::max(1, max_batch));
  vram += mb * (static_cast<uint64_t>(concat_dim) * sizeof(float) + sizeof(uint8_t)) + 65536ull;
  return vram;
}

std::shared_ptr<EngramAdapter> load_engram_vxeg(const std::filesystem::path& path,
                                                const DenseModelSpec& spec) {
  std::ifstream f(path, std::ios::binary);
  if (!f.is_open()) {
    vx::fail("load_engram_vxeg: cannot open '{}'", vx::platform::path_to_utf8(path));
  }
  VxegHeader hdr{};
  if (!f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
    vx::fail("load_engram_vxeg: file '{}' smaller than 64-byte header", vx::platform::path_to_utf8(path));
  }
  if (std::memcmp(hdr.magic, kVxegMagic, 8) != 0) {
    vx::fail("load_engram_vxeg: invalid magic in '{}' (expected VXEG0001)", vx::platform::path_to_utf8(path));
  }
  if (hdr.version != kVxegVersion) {
    vx::fail("load_engram_vxeg: unsupported version {} (expected {})", hdr.version, kVxegVersion);
  }
  if (static_cast<int>(hdr.hidden_size) != spec.n_embd) {
    vx::fail("load_engram_vxeg: hidden_size {} != model n_embd {}", hdr.hidden_size, spec.n_embd);
  }
  if (hdr.table_size == 0 || hdr.per_hash_dim == 0 || hdr.num_hashes == 0 || hdr.num_hashes > 8 ||
      hdr.num_suffix + hdr.num_prev == 0 || hdr.num_suffix + hdr.num_prev > 16 || hdr.num_layers == 0 ||
      static_cast<int>(hdr.num_layers) > spec.n_layer) {
    vx::fail("load_engram_vxeg: invalid dimensions (M={} dh={} k={} ng={} nL={})",
             hdr.table_size, hdr.per_hash_dim, hdr.num_hashes, hdr.num_suffix + hdr.num_prev, hdr.num_layers);
  }

  auto out = std::make_shared<EngramAdapter>();
  out->path = path;
  out->hidden_size = static_cast<int>(hdr.hidden_size);
  out->table_size = static_cast<int>(hdr.table_size);
  out->per_hash_dim = static_cast<int>(hdr.per_hash_dim);
  out->num_hashes = static_cast<int>(hdr.num_hashes);
  out->alpha = hdr.alpha;
  out->hash_mode = hdr.reserved[0];
  if (out->hash_mode > 1u) {
    vx::fail("load_engram_vxeg: unsupported hash_mode {} (expected 0 or 1)", out->hash_mode);
  }
  out->num_groups = static_cast<int>(hdr.num_suffix + hdr.num_prev);
  out->num_tables = out->num_groups * out->num_hashes;
  out->concat_dim = out->num_tables * out->per_hash_dim;
  out->occ_row_bytes = (out->table_size + 7) / 8;

  const size_t meta_u32_cnt = static_cast<size_t>(hdr.num_suffix) + hdr.num_prev + hdr.num_layers;
  std::vector<uint32_t> meta(meta_u32_cnt);
  read_aligned_block(f, meta.data(), meta_u32_cnt * sizeof(uint32_t), "metadata");

  size_t off = 0;
  out->ngram_orders.resize(hdr.num_suffix);
  for (uint32_t i = 0; i < hdr.num_suffix; ++i) {
    const int n = static_cast<int>(meta[off++]);
    if (n < 1 || n > 8) vx::fail("load_engram_vxeg: invalid suffix order {}", n);
    out->ngram_orders[i] = n;
    out->max_history_need = std::max(out->max_history_need, n - 1);
  }
  out->prev_ngram_orders.resize(hdr.num_prev);
  for (uint32_t i = 0; i < hdr.num_prev; ++i) {
    const int n = static_cast<int>(meta[off++]);
    if (n < 1 || n > 8) vx::fail("load_engram_vxeg: invalid prev order {}", n);
    out->prev_ngram_orders[i] = n;
    out->max_history_need = std::max(out->max_history_need, n);
  }
  out->inject_layers.resize(hdr.num_layers);
  for (uint32_t i = 0; i < hdr.num_layers; ++i) {
    const int l = static_cast<int>(meta[off++]);
    if (l < 0 || l >= spec.n_layer) {
      vx::fail("load_engram_vxeg: inject layer {} out of [0, {})", l, spec.n_layer);
    }
    out->inject_layers[i] = l;
  }

  const size_t occ_bytes = static_cast<size_t>(out->num_tables) * static_cast<size_t>(out->occ_row_bytes);
  out->occ_bits.resize(occ_bytes);
  read_aligned_block(f, out->occ_bits.data(), occ_bytes, "occupancy bitsets");

  const size_t table_elems = static_cast<size_t>(out->num_tables) * static_cast<size_t>(out->table_size) *
                             static_cast<size_t>(out->per_hash_dim);
  out->tables_fp16.resize(table_elems);
  read_aligned_block(f, out->tables_fp16.data(), table_elems * sizeof(uint16_t), "shared tables_fp16");

  out->layers.resize(hdr.num_layers);
  const size_t wp_elems = static_cast<size_t>(out->hidden_size) * static_cast<size_t>(out->concat_dim);
  for (uint32_t i = 0; i < hdr.num_layers; ++i) {
    auto& lw = out->layers[i];
    lw.layer = out->inject_layers[i];
    lw.w_proj_fp16.resize(wp_elems);
    lw.w_m_f32.resize(static_cast<size_t>(out->concat_dim));
    lw.w_u_f32.resize(static_cast<size_t>(out->hidden_size));
    read_aligned_block(f, lw.w_proj_fp16.data(), wp_elems * sizeof(uint16_t), "w_proj_fp16");
    read_aligned_block(f, lw.w_m_f32.data(), lw.w_m_f32.size() * sizeof(float), "w_m_f32");
    read_aligned_block(f, lw.w_u_f32.data(), lw.w_u_f32.size() * sizeof(float), "w_u_f32");
  }
  return out;
}

void write_engram_vxeg(const std::filesystem::path& path, const EngramAdapter& a) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f.is_open()) {
    vx::fail("write_engram_vxeg: cannot create '{}'", vx::platform::path_to_utf8(path));
  }
  VxegHeader hdr{};
  std::memcpy(hdr.magic, kVxegMagic, 8);
  hdr.version = kVxegVersion;
  hdr.hidden_size = static_cast<uint32_t>(a.hidden_size);
  hdr.table_size = static_cast<uint32_t>(a.table_size);
  hdr.per_hash_dim = static_cast<uint32_t>(a.per_hash_dim);
  hdr.num_hashes = static_cast<uint32_t>(a.num_hashes);
  hdr.num_suffix = static_cast<uint32_t>(a.ngram_orders.size());
  hdr.num_prev = static_cast<uint32_t>(a.prev_ngram_orders.size());
  hdr.num_layers = static_cast<uint32_t>(a.inject_layers.size());
  hdr.alpha = a.alpha;
  hdr.reserved[0] = a.hash_mode;
  f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

  std::vector<uint32_t> meta;
  meta.reserve(a.ngram_orders.size() + a.prev_ngram_orders.size() + a.inject_layers.size());
  for (int n : a.ngram_orders) meta.push_back(static_cast<uint32_t>(n));
  for (int n : a.prev_ngram_orders) meta.push_back(static_cast<uint32_t>(n));
  for (int l : a.inject_layers) meta.push_back(static_cast<uint32_t>(l));
  write_aligned_block(f, meta.data(), meta.size() * sizeof(uint32_t));
  write_aligned_block(f, a.occ_bits.data(), a.occ_bits.size());
  write_aligned_block(f, a.tables_fp16.data(), a.tables_fp16.size() * sizeof(uint16_t));
  for (const auto& lw : a.layers) {
    write_aligned_block(f, lw.w_proj_fp16.data(), lw.w_proj_fp16.size() * sizeof(uint16_t));
    write_aligned_block(f, lw.w_m_f32.data(), lw.w_m_f32.size() * sizeof(float));
    write_aligned_block(f, lw.w_u_f32.data(), lw.w_u_f32.size() * sizeof(float));
  }
  if (!f.good()) {
    vx::fail("write_engram_vxeg: write error on '{}'", vx::platform::path_to_utf8(path));
  }
}

}  // namespace axd::model
