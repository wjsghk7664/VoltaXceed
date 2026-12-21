// Host-side Mistral 5 40GbE RemoteAux transport, framing, 3-tier ragged placement planner,
// asymmetric multi-GPU worker partitioner, and persistent async M5RemoteAuxClient.
// Zero CUDA dependencies: compiles cleanly in vxhost on both Linux (GCC/Clang) and Windows (MSVC /W4 /WX).
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

#include "mistral5/mistral5_remote_aux.h"
#include "gguf/gguf.h"
#include "model/qwen4exp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <utility>

#if defined(__AVX2__) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)))
#include <immintrin.h>
#endif

#if defined(__linux__)
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace vx::mistral5 {

namespace {

constexpr uint32_t kFp16SafeMaxBits = 0x47000000u;  // +32768.0f in IEEE-754 binary32

inline void cpu_pause_hint() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  asm volatile("pause" ::: "memory");
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_pause();
#endif
}

inline uint16_t f32_to_f16_scalar_one(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp = (x >> 23) & 0xFFu;
  const uint32_t mant = x & 0x007FFFFFu;
  if (exp == 0xFFu) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? (0x0200u | (mant >> 13)) : 0u));
  }
  const int32_t e = static_cast<int32_t>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - e);
    uint32_t res = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (res & 1u))) ++res;
    return static_cast<uint16_t>(sign | res);
  }
  uint32_t res = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
  return static_cast<uint16_t>(sign | res);
}

inline float f16_to_f32_scalar_one(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

bool fp32_safe_scalar(const float* src, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    uint32_t u = 0;
    std::memcpy(&u, src + i, sizeof(u));
    if ((u & 0x7FFFFFFFu) > kFp16SafeMaxBits) return false;
  }
  return true;
}

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
__attribute__((target("avx2")))
bool fp32_safe_avx2(const float* src, size_t n) {
  const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
  const __m256i limit = _mm256_set1_epi32(static_cast<int>(kFp16SafeMaxBits));
  __m256i max_v = _mm256_setzero_si256();
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m256i v0 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 0)), abs_mask);
    const __m256i v1 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 8)), abs_mask);
    const __m256i v2 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 16)), abs_mask);
    const __m256i v3 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 24)), abs_mask);
    max_v = _mm256_max_epi32(max_v, _mm256_max_epi32(_mm256_max_epi32(v0, v1), _mm256_max_epi32(v2, v3)));
    if (((i + 32) & 1023u) == 0u) {
      if (_mm256_movemask_epi8(_mm256_cmpgt_epi32(max_v, limit)) != 0) return false;
    }
  }
  for (; i + 8 <= n; i += 8) {
    const __m256i v0 = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), abs_mask);
    max_v = _mm256_max_epi32(max_v, v0);
  }
  if (_mm256_movemask_epi8(_mm256_cmpgt_epi32(max_v, limit)) != 0) return false;
  return fp32_safe_scalar(src + i, n - i);
}

__attribute__((target("avx2,f16c")))
void f32_to_f16_avx2(const float* src, uint16_t* dst, size_t n) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 v = _mm256_loadu_ps(src + i);
    const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
  }
  for (; i < n; ++i) dst[i] = f32_to_f16_scalar_one(src[i]);
}

__attribute__((target("avx2,f16c")))
void f16_to_f32_avx2(const uint16_t* src, float* dst, size_t n) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    const __m256 v = _mm256_cvtph_ps(h);
    _mm256_storeu_ps(dst + i, v);
  }
  for (; i < n; ++i) dst[i] = f16_to_f32_scalar_one(src[i]);
}

__attribute__((target("avx2")))
void vec_add_f32_avx2(float* dst, const float* src, size_t n) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 a = _mm256_loadu_ps(dst + i);
    const __m256 b = _mm256_loadu_ps(src + i);
    _mm256_storeu_ps(dst + i, _mm256_add_ps(a, b));
  }
  for (; i < n; ++i) dst[i] += src[i];
}
#endif

#if defined(_WIN32)
struct WsaInitGuard {
  WsaInitGuard() {
    WSADATA wsa{};
    (void)::WSAStartup(MAKEWORD(2, 2), &wsa);
  }
  ~WsaInitGuard() { (void)::WSACleanup(); }
};
void ensure_wsa_initialized() {
  static WsaInitGuard g;
  (void)g;
}
std::string last_sock_err() {
  return "WSA error " + std::to_string(::WSAGetLastError());
}
bool set_nonblocking(SOCKET fd, bool nb) {
  u_long mode = nb ? 1UL : 0UL;
  return ::ioctlsocket(fd, FIONBIO, &mode) == 0;
}
bool sock_wait_ready(SOCKET fd, const std::atomic<bool>& aborted, short events,
                     bool has_dl, std::chrono::steady_clock::time_point deadline,
                     const char* op, std::string* err) {
  while (true) {
    if (aborted.load(std::memory_order_acquire)) {
      if (err) *err = std::string(op) + " interrupted";
      return false;
    }
    int poll_ms = 200;
    if (has_dl) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        if (err) *err = std::string(op) + " timeout";
        return false;
      }
      const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
      poll_ms = static_cast<int>(std::min<int64_t>(200, std::max<int64_t>(1, rem)));
    }
    WSAPOLLFD pfd{};
    pfd.fd = fd;
    pfd.events = events;
    const int rc = ::WSAPoll(&pfd, 1, poll_ms);
    if (rc > 0) return true;
    if (rc < 0) {
      if (err) *err = std::string(op) + " poll failed: " + last_sock_err();
      return false;
    }
  }
}
#elif defined(__linux__)
bool set_nonblocking(int fd, bool nb) {
  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0) return false;
  return ::fcntl(fd, F_SETFL, nb ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK)) == 0;
}
bool sock_wait_ready(int fd, const std::atomic<bool>& aborted, short events,
                     bool has_dl, std::chrono::steady_clock::time_point deadline,
                     const char* op, std::string* err) {
  while (true) {
    if (aborted.load(std::memory_order_acquire)) {
      if (err) *err = std::string(op) + " interrupted";
      return false;
    }
    int poll_ms = 200;
    if (has_dl) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        if (err) *err = std::string(op) + " timeout";
        return false;
      }
      const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
      poll_ms = static_cast<int>(std::min<int64_t>(200, std::max<int64_t>(1, rem)));
    }
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = events;
    const int rc = ::poll(&pfd, 1, poll_ms);
    if (rc > 0) return true;
    if (rc < 0) {
      if (errno == EINTR) continue;
      if (err) *err = std::string(op) + " poll failed: " + std::string(std::strerror(errno));
      return false;
    }
  }
}
#endif

}  // namespace

bool parse_m5_remote_aux_spec(const std::string& spec, std::string* out_host, uint16_t* out_port,
                              uint16_t default_port) {
  if (spec.empty()) return false;
  std::string s = spec;
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
  if (s.empty()) return false;
  const size_t colon = s.rfind(':');
  if (colon == std::string::npos) {
    if (out_host) *out_host = s;
    if (out_port) *out_port = default_port;
    return true;
  }
  const std::string host = s.substr(0, colon);
  const std::string port_s = s.substr(colon + 1);
  if (host.empty() || port_s.empty()) return false;
  char* endp = nullptr;
  const long p = std::strtol(port_s.c_str(), &endp, 10);
  if (endp == port_s.c_str() || *endp != '\0' || p <= 0 || p > 65535L) return false;
  if (out_host) *out_host = host;
  if (out_port) *out_port = static_cast<uint16_t>(p);
  return true;
}

std::string resolve_m5_remote_aux_spec(const std::string& cli_remote_aux,
                                       const std::string& cli_aux_peer,
                                       const std::optional<std::string>& env_val) {
  std::string out;
  if (!cli_remote_aux.empty()) {
    out = cli_remote_aux;
  } else if (!cli_aux_peer.empty()) {
    out = cli_aux_peer;
  } else if (env_val.has_value() && !env_val->empty()) {
    out = *env_val;
  }
  while (!out.empty() && (out.front() == ' ' || out.front() == '\t')) out.erase(out.begin());
  while (!out.empty() && (out.back() == ' ' || out.back() == '\t')) out.pop_back();
  if (out == "none" || out == "off" || out == "0") out.clear();
  return out;
}

std::string format_m5_checkpoint_fingerprint(M5CheckpointFingerprint fp) {
  char buf[40] = {};
  std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                static_cast<unsigned long long>(fp.hi),
                static_cast<unsigned long long>(fp.lo));
  return std::string(buf);
}

M5CheckpointFingerprint compute_m5_checkpoint_fingerprint(const gguf::ModelFiles& mf,
                                                          const model::HParams& hp) {
  auto av64 = [](uint64_t x) -> uint64_t {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
  };
  auto mix_bytes_lane = [&](uint64_t& a, uint64_t& b, const uint8_t* p, size_t n) {
    size_t i = 0;
    while (i + 16u <= n) {
      uint64_t w0 = 0, w1 = 0;
      std::memcpy(&w0, p + i, 8);
      std::memcpy(&w1, p + i + 8, 8);
      a = (a ^ w0) * 0x9E3779B97F4A7C15ULL;
      a ^= a >> 29;
      b = (b ^ w1) * 0xBF58476D1CE4E5B9ULL;
      b ^= b >> 31;
      i += 16u;
    }
    while (i + 8u <= n) {
      uint64_t w = 0;
      std::memcpy(&w, p + i, 8);
      a = (a ^ w) * 0x9E3779B97F4A7C15ULL;
      a ^= a >> 29;
      i += 8u;
    }
    if (i < n) {
      uint64_t tail = 0;
      std::memcpy(&tail, p + i, n - i);
      b = (b ^ tail ^ (static_cast<uint64_t>(n - i) << 56)) * 0x94D049BB133111EBULL;
      b ^= b >> 27;
    }
  };
  auto feed_u64 = [&](uint64_t& a, uint64_t& b, uint64_t v) {
    a = (a ^ (v + 0x9E3779B97F4A7C15ULL)) * 0xBF58476D1CE4E5B9ULL;
    a ^= a >> 29;
    b = (b ^ av64(v ^ 0xD6E8FEB86659FD93ULL)) * 0x94D049BB133111EBULL;
    b ^= b >> 31;
  };
  auto feed_str = [&](uint64_t& a, uint64_t& b, const std::string& s) {
    feed_u64(a, b, static_cast<uint64_t>(s.size()));
    if (!s.empty()) {
      mix_bytes_lane(a, b, reinterpret_cast<const uint8_t*>(s.data()), s.size());
    }
  };

  // Step 1: Hash 100% of every tensor's raw weight bytes in monotonic (shard, abs_offset) order
  // using a 4-way unrolled 32B/iter mixer so large multi-shard checkpoints scan sequentially with zero blind spots.
  std::vector<const gguf::TensorInfo*> by_io = mf.tensors();
  std::sort(by_io.begin(), by_io.end(), [](const gguf::TensorInfo* lhs, const gguf::TensorInfo* rhs) {
    if (lhs->shard != rhs->shard) return lhs->shard < rhs->shard;
    if (lhs->abs_offset != rhs->abs_offset) return lhs->abs_offset < rhs->abs_offset;
    return lhs->name < rhs->name;
  });

  struct TensorDigest {
    const gguf::TensorInfo* info = nullptr;
    uint64_t d_lo = 0;
    uint64_t d_hi = 0;
  };
  std::vector<TensorDigest> digests;
  digests.reserve(by_io.size());

  for (const gguf::TensorInfo* t : by_io) {
    uint64_t t0 = 0x4D35544449473031ULL ^ t->nbytes;
    uint64_t t1 = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(t->type);
    uint64_t t2 = 0xBF58476D1CE4E5B9ULL ^ t->n_elems;
    uint64_t t3 = 0x94D049BB133111EBULL;
    const uint8_t* data = mf.tensor_data(*t);
    const uint64_t n = t->nbytes;
    if (data && n > 0) {
      size_t i = 0;
      const size_t nsz = static_cast<size_t>(n);
      while (i + 32u <= nsz) {
        uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
        std::memcpy(&w0, data + i, 8);
        std::memcpy(&w1, data + i + 8, 8);
        std::memcpy(&w2, data + i + 16, 8);
        std::memcpy(&w3, data + i + 24, 8);
        t0 = (t0 ^ w0) * 0x9E3779B97F4A7C15ULL;
        t1 = (t1 ^ w1) * 0xBF58476D1CE4E5B9ULL;
        t2 = (t2 ^ w2) * 0x94D049BB133111EBULL;
        t3 = (t3 ^ w3) * 0xD6E8FEB86659FD93ULL;
        i += 32u;
      }
      if (i < nsz) {
        mix_bytes_lane(t0, t1, data + i, nsz - i);
      }
    }
    const uint64_t d_lo = av64(t0 ^ av64(t1 + 0x9E3779B97F4A7C15ULL) ^ av64(t2 + 0xBF58476D1CE4E5B9ULL));
    const uint64_t d_hi = av64(t3 ^ av64(t2 + 0xD6E8FEB86659FD93ULL) ^ av64(t0 + 0x94D049BB133111EBULL));
    digests.push_back({t, d_lo, d_hi});
  }

  // Step 2: Fold hyperparameters + tensor metadata + content digests in canonical sorted tensor-name order
  // so single-file and multi-shard splits of identical weights match while any weight/shape/clamp_c diff rejects.
  std::sort(digests.begin(), digests.end(), [](const TensorDigest& a, const TensorDigest& b) {
    return a.info->name < b.info->name;
  });

  uint64_t s0 = 0x4D35434B46503031ULL;
  uint64_t s1 = 0xD6E8FEB86659FD93ULL;
  feed_str(s0, s1, hp.arch);
  feed_u64(s0, s1, static_cast<uint64_t>(hp.n_layer));
  feed_u64(s0, s1, static_cast<uint64_t>(hp.n_embd));
  feed_u64(s0, s1, static_cast<uint64_t>(hp.n_expert));
  feed_u64(s0, s1, static_cast<uint64_t>(hp.moe_latent_dim));
  feed_u64(s0, s1, static_cast<uint64_t>(hp.expert_ff));
  feed_u64(s0, s1, static_cast<uint64_t>(hp.exp_ff_lengths.size()));
  for (int eff : hp.exp_ff_lengths) {
    feed_u64(s0, s1, static_cast<uint64_t>(static_cast<int64_t>(eff)));
  }
  const float clamp_f = static_cast<float>(hp.relu_sqr_clamp);
  uint32_t clamp_bits = 0;
  std::memcpy(&clamp_bits, &clamp_f, sizeof(clamp_bits));
  feed_u64(s0, s1, static_cast<uint64_t>(clamp_bits));

  feed_u64(s0, s1, static_cast<uint64_t>(digests.size()));
  for (const auto& d : digests) {
    feed_str(s0, s1, d.info->name);
    feed_u64(s0, s1, static_cast<uint64_t>(d.info->type));
    feed_u64(s0, s1, d.info->n_elems);
    feed_u64(s0, s1, d.info->nbytes);
    feed_u64(s0, s1, static_cast<uint64_t>(d.info->shape.size()));
    for (uint64_t dim : d.info->shape) feed_u64(s0, s1, dim);
    feed_u64(s0, s1, d.d_lo);
    feed_u64(s0, s1, d.d_hi);
  }

  M5CheckpointFingerprint out{};
  out.lo = av64(s0 ^ av64(s1 + 0x9E3779B97F4A7C15ULL));
  out.hi = av64(s1 ^ av64(s0 + 0xBF58476D1CE4E5B9ULL));
  if (!out.valid()) out.lo = 1ULL;
  return out;
}

bool m5_ra_fp32_safe_for_fp16(const float* src, size_t n) {
  if (!src || n == 0) return true;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool kHasAvx2 = (__builtin_cpu_supports("avx2") != 0);
  if (kHasAvx2) return fp32_safe_avx2(src, n);
#endif
  return fp32_safe_scalar(src, n);
}

void m5_ra_f32_to_f16(const float* src, uint16_t* dst, size_t n) {
  if (!src || !dst || n == 0) return;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool kHasF16c = (__builtin_cpu_supports("avx2") != 0) && (__builtin_cpu_supports("f16c") != 0);
  if (kHasF16c) {
    f32_to_f16_avx2(src, dst, n);
    return;
  }
#endif
  for (size_t i = 0; i < n; ++i) dst[i] = f32_to_f16_scalar_one(src[i]);
}

void m5_ra_f16_to_f32(const uint16_t* src, float* dst, size_t n) {
  if (!src || !dst || n == 0) return;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool kHasF16c = (__builtin_cpu_supports("avx2") != 0) && (__builtin_cpu_supports("f16c") != 0);
  if (kHasF16c) {
    f16_to_f32_avx2(src, dst, n);
    return;
  }
#endif
  for (size_t i = 0; i < n; ++i) dst[i] = f16_to_f32_scalar_one(src[i]);
}

void m5_ra_vec_add_f32(float* dst, const float* src, size_t n) {
  if (!dst || !src || n == 0) return;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool kHasAvx2 = (__builtin_cpu_supports("avx2") != 0);
  if (kHasAvx2) {
    vec_add_f32_avx2(dst, src, n);
    return;
  }
#endif
  for (size_t i = 0; i < n; ++i) dst[i] += src[i];
}

bool m5_ra_force_fp32_env() {
  if (const char* e = std::getenv("VX_M5_REMOTE_AUX_FP32"); e && *e) {
    return std::atoi(e) != 0;
  }
  return false;
}

int m5_ra_timeout_ms_env() {
  if (const char* e = std::getenv("VX_M5_REMOTE_AUX_TIMEOUT_MS"); e && *e) {
    char* endp = nullptr;
    const long v = std::strtol(e, &endp, 10);
    if (endp != e && *endp == '\0' && v > 0 && v <= 3600000L) {
      return static_cast<int>(v);
    }
  }
  return 60000;
}

// ---- Asymmetric Multi-GPU Worker Partition Planner ----

M5WorkerPartitionResult plan_m5_worker_gpu_partition(const std::vector<M5PlacementExpert>& items,
                                                     const std::vector<uint64_t>& worker_gpu_budgets) {
  M5WorkerPartitionResult res;
  const size_t n = items.size();
  const size_t ng = worker_gpu_budgets.size();
  res.gpu_of_item.assign(n, -1);
  res.bytes_per_gpu.assign(ng, 0ULL);
  res.count_per_gpu.assign(ng, 0u);
  if (n == 0 || ng == 0) {
    for (const auto& it : items) {
      if (it.exp_ff > 0 && it.aligned_pair_bytes() > 0) ++res.unfit_count;
    }
    return res;
  }

  std::vector<size_t> order;
  order.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (items[i].exp_ff > 0 && items[i].aligned_pair_bytes() > 0) {
      order.push_back(i);
    }
  }
  // Order by (layer asc, bytes desc, global_exp asc) so within EVERY layer experts distribute
  // proportionally to GPU VRAM ratios (e.g. 16:16:32 => 25%:25%:50% per layer AND globally!).
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    const auto& ia = items[a];
    const auto& ib = items[b];
    if (ia.layer != ib.layer) return ia.layer < ib.layer;
    const uint64_t ba = ia.aligned_pair_bytes();
    const uint64_t bb = ib.aligned_pair_bytes();
    if (ba != bb) return ba > bb;
    return ia.global_exp < ib.global_exp;
  });

  std::vector<uint64_t> rem = worker_gpu_budgets;
  for (size_t idx : order) {
    const uint64_t need = items[idx].aligned_pair_bytes();
    int best_g = -1;
    double best_frac = -1.0;
    uint64_t best_rem = 0;
    for (size_t g = 0; g < ng; ++g) {
      if (worker_gpu_budgets[g] == 0 || rem[g] < need) continue;
      const double frac = static_cast<double>(rem[g]) / static_cast<double>(worker_gpu_budgets[g]);
      if (best_g < 0 || frac > best_frac + 1e-12 ||
          (std::fabs(frac - best_frac) <= 1e-12 && rem[g] > best_rem)) {
        best_g = static_cast<int>(g);
        best_frac = frac;
        best_rem = rem[g];
      }
    }
    if (best_g < 0) {
      ++res.unfit_count;
      continue;
    }
    const size_t bg = static_cast<size_t>(best_g);
    res.gpu_of_item[idx] = best_g;
    rem[bg] -= need;
    res.bytes_per_gpu[bg] += need;
    res.count_per_gpu[bg] += 1u;
    res.total_assigned_bytes += need;
    res.total_assigned_count += 1u;
  }
  return res;
}

// ---- Global Popularity-per-Byte 3-Tier Placement Planner ----

M5ThreeTierPlan plan_m5_3tier_experts(const std::vector<M5PlacementExpert>& experts,
                                      const std::vector<uint64_t>& local_rank_budgets_all_vram,
                                      const std::vector<uint64_t>& local_rank_budgets_with_offload,
                                      double local_dyn_cache_frac,
                                      const std::vector<uint64_t>& worker_gpu_budgets) {
  const size_t n = experts.size();
  const size_t W = local_rank_budgets_all_vram.size();
  const double dyn_frac = std::clamp(local_dyn_cache_frac, 0.0, 0.5);

  auto build_plan = [&](const std::vector<uint64_t>& rank_static_budgets, bool allow_overflow) -> M5ThreeTierPlan {
    M5ThreeTierPlan plan;
    plan.tier.assign(n, M5ExpertTier::Dead);
    plan.remote_gpu.assign(n, -1);

    // Group live experts by owning local rank, sort descending by prior_pop / pair_bytes.
    std::vector<std::vector<size_t>> by_rank(W);
    for (size_t i = 0; i < n; ++i) {
      const auto& e = experts[i];
      if (e.exp_ff <= 0 || e.pair_bytes() == 0) {
        ++plan.dead_count;
        continue;
      }
      if (e.rank >= 0 && static_cast<size_t>(e.rank) < W) {
        by_rank[static_cast<size_t>(e.rank)].push_back(i);
      }
    }

    auto score_cmp = [&](size_t a, size_t b) {
      const auto& ea = experts[a];
      const auto& eb = experts[b];
      const double sa = static_cast<double>(ea.prior_pop) / static_cast<double>(ea.pair_bytes());
      const double sb = static_cast<double>(eb.prior_pop) / static_cast<double>(eb.pair_bytes());
      if (sa != sb) return sa > sb;
      if (ea.pair_bytes() != eb.pair_bytes()) return ea.pair_bytes() < eb.pair_bytes();
      if (ea.layer != eb.layer) return ea.layer < eb.layer;
      return ea.global_exp < eb.global_exp;
    };

    std::vector<size_t> spill_idxs;
    for (size_t r = 0; r < W; ++r) {
      auto& lst = by_rank[r];
      std::sort(lst.begin(), lst.end(), score_cmp);
      uint64_t used = 0;
      const uint64_t bud = rank_static_budgets[r];
      for (size_t idx : lst) {
        const uint64_t pb = experts[idx].pair_bytes();
        if (used + pb <= bud) {
          plan.tier[idx] = M5ExpertTier::LocalVram;
          used += pb;
          plan.local_vram_bytes += pb;
          ++plan.local_vram_count;
        } else {
          spill_idxs.push_back(idx);
        }
      }
    }

    if (spill_idxs.empty()) {
      plan.all_vram_2server = true;
      return plan;
    }

    // Sort all cross-rank spilled experts globally by descending prior_pop / pair_bytes and pack
    // top-scoring experts into RemoteAux GPUs up to each remote GPU's exact aligned budget!
    std::sort(spill_idxs.begin(), spill_idxs.end(), score_cmp);
    const size_t ng = worker_gpu_budgets.size();
    std::vector<uint64_t> rem_remote = worker_gpu_budgets;
    std::vector<size_t> picked_for_remote;
    std::vector<int32_t> picked_initial_gpu;
    picked_for_remote.reserve(spill_idxs.size());
    picked_initial_gpu.reserve(spill_idxs.size());
    for (size_t idx : spill_idxs) {
      const uint64_t need = experts[idx].aligned_pair_bytes();
      int best_g = -1;
      double best_frac = -1.0;
      uint64_t best_rem = 0;
      for (size_t g = 0; g < ng; ++g) {
        if (worker_gpu_budgets[g] == 0 || rem_remote[g] < need) continue;
        const double frac = static_cast<double>(rem_remote[g]) / static_cast<double>(worker_gpu_budgets[g]);
        if (best_g < 0 || frac > best_frac + 1e-12 ||
            (std::fabs(frac - best_frac) <= 1e-12 && rem_remote[g] > best_rem)) {
          best_g = static_cast<int>(g);
          best_frac = frac;
          best_rem = rem_remote[g];
        }
      }
      if (best_g >= 0) {
        rem_remote[static_cast<size_t>(best_g)] -= need;
        picked_for_remote.push_back(idx);
        picked_initial_gpu.push_back(best_g);
      } else {
        plan.tier[idx] = M5ExpertTier::LocalRam;
        plan.local_ram_bytes += experts[idx].pair_bytes();
        ++plan.local_ram_count;
      }
    }

    if (!picked_for_remote.empty()) {
      // Re-partition the exact set of RemoteAux-selected experts with per-layer proportional
      // balancing across all worker GPUs so every layer executes across all worker GPUs in parallel!
      // If tight bin-packing fragmentation drops an expert during re-partition, keep the proven
      // 100%-fitting initial assignment so 2-server all-VRAM is never lost to fragmentation.
      std::vector<M5PlacementExpert> rem_items;
      rem_items.reserve(picked_for_remote.size());
      for (size_t idx : picked_for_remote) rem_items.push_back(experts[idx]);
      const M5WorkerPartitionResult wp = plan_m5_worker_gpu_partition(rem_items, worker_gpu_budgets);
      const std::vector<int32_t>& chosen_gpu = (wp.unfit_count == 0) ? wp.gpu_of_item : picked_initial_gpu;
      for (size_t k = 0; k < picked_for_remote.size(); ++k) {
        const size_t idx = picked_for_remote[k];
        if (chosen_gpu[k] >= 0) {
          plan.tier[idx] = M5ExpertTier::RemoteAux;
          plan.remote_gpu[idx] = chosen_gpu[k];
          plan.remote_vram_bytes += experts[idx].pair_bytes();
          ++plan.remote_vram_count;
        } else {
          plan.tier[idx] = M5ExpertTier::LocalRam;
          plan.local_ram_bytes += experts[idx].pair_bytes();
          ++plan.local_ram_count;
        }
      }
    }

    plan.all_vram_2server = (plan.local_ram_count == 0);
    (void)allow_overflow;
    return plan;
  };

  // Pass 1: Optimistic 100% 2-Server All-VRAM check (zero staging, zero dynamic cache carve-out).
  M5ThreeTierPlan opt = build_plan(local_rank_budgets_all_vram, false);
  if (opt.all_vram_2server) {
    return opt;
  }

  // Pass 2: Overflow exists -> reserve staging + optional dynamic cache carve-out on local ranks,
  // pack static Local VRAM -> RemoteAux -> Local RAM overflow.
  std::vector<uint64_t> offload_static_budgets(W, 0ULL);
  for (size_t r = 0; r < W; ++r) {
    const uint64_t b = (r < local_rank_budgets_with_offload.size())
                           ? local_rank_budgets_with_offload[r]
                           : local_rank_budgets_all_vram[r];
    offload_static_budgets[r] = static_cast<uint64_t>(static_cast<double>(b) * (1.0 - dyn_frac));
  }
  return build_plan(offload_static_budgets, true);
}

// ---- M5RemoteAuxLink (40GbE Low-Latency TCP) ----

M5RemoteAuxLink::M5RemoteAuxLink() {
#if defined(_WIN32)
  ensure_wsa_initialized();
#endif
}

M5RemoteAuxLink::~M5RemoteAuxLink() { close(); }

void M5RemoteAuxLink::tune_socket(intptr_t fd) {
  if (fd == -1) return;
#if defined(_WIN32)
  const SOCKET s = static_cast<SOCKET>(fd);
  BOOL one = TRUE;
  int buf = 4 * 1024 * 1024;
  (void)::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
  (void)::setsockopt(s, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char*>(&buf), sizeof(buf));
  (void)::setsockopt(s, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&buf), sizeof(buf));
  (void)set_nonblocking(s, true);
#elif defined(__linux__)
  const int s = static_cast<int>(fd);
  int one = 1;
  int buf = 4 * 1024 * 1024;
  (void)::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  (void)::setsockopt(s, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
  (void)::setsockopt(s, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
#ifdef TCP_QUICKACK
  (void)::setsockopt(s, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
#ifdef SO_BUSY_POLL
  int busy_us = 50;
  (void)::setsockopt(s, SOL_SOCKET, SO_BUSY_POLL, &busy_us, sizeof(busy_us));
#endif
  (void)set_nonblocking(s, true);
#endif
}

bool M5RemoteAuxLink::bind_and_listen(const std::string& bind_ip, uint16_t port, std::string* err) {
  close();
  aborted_.store(false, std::memory_order_release);
#if defined(_WIN32)
  SOCKET lfd = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (lfd == INVALID_SOCKET) {
    if (err) *err = "socket() failed: " + last_sock_err();
    return false;
  }
  BOOL reuse = TRUE;
  (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (bind_ip.empty() || bind_ip == "0.0.0.0") {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  } else if (::inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1) {
    ::closesocket(lfd);
    if (err) *err = "invalid bind IP '" + bind_ip + "'";
    return false;
  }
  if (::bind(lfd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
    const std::string e = last_sock_err();
    ::closesocket(lfd);
    if (err) *err = "bind(" + bind_ip + ":" + std::to_string(port) + ") failed: " + e;
    return false;
  }
  if (::listen(lfd, 8) != 0) {
    const std::string e = last_sock_err();
    ::closesocket(lfd);
    if (err) *err = "listen() failed: " + e;
    return false;
  }
  listen_fd_.store(static_cast<intptr_t>(lfd), std::memory_order_release);
  return true;
#elif defined(__linux__)
  const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (lfd < 0) {
    if (err) *err = "socket() failed: " + std::string(std::strerror(errno));
    return false;
  }
  int reuse = 1;
  (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (bind_ip.empty() || bind_ip == "0.0.0.0") {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  } else if (::inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1) {
    ::close(lfd);
    if (err) *err = "invalid bind IP '" + bind_ip + "'";
    return false;
  }
  if (::bind(lfd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
    const std::string e = std::strerror(errno);
    ::close(lfd);
    if (err) *err = "bind(" + bind_ip + ":" + std::to_string(port) + ") failed: " + e;
    return false;
  }
  if (::listen(lfd, 8) != 0) {
    const std::string e = std::strerror(errno);
    ::close(lfd);
    if (err) *err = "listen() failed: " + e;
    return false;
  }
  listen_fd_.store(static_cast<intptr_t>(lfd), std::memory_order_release);
  return true;
#else
  (void)bind_ip;
  (void)port;
  if (err) *err = "M5RemoteAuxLink unsupported platform";
  return false;
#endif
}

uint16_t M5RemoteAuxLink::local_listen_port() const {
  const intptr_t lfd = listen_fd_.load(std::memory_order_acquire);
  if (lfd == -1) return 0;
  sockaddr_in addr{};
#if defined(_WIN32)
  int len = sizeof(addr);
  if (::getsockname(static_cast<SOCKET>(lfd), reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
    return ntohs(addr.sin_port);
  }
#elif defined(__linux__)
  socklen_t len = sizeof(addr);
  if (::getsockname(static_cast<int>(lfd), reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
    return ntohs(addr.sin_port);
  }
#endif
  return 0;
}

bool M5RemoteAuxLink::accept_next(std::string* err, std::string* peer_ip_out) {
  close_client();
  aborted_.store(false, std::memory_order_release);
  const intptr_t lfd = listen_fd_.load(std::memory_order_acquire);
  if (lfd == -1) {
    if (err) *err = "accept_next() on unbound listener";
    return false;
  }
  sockaddr_in peer{};
#if defined(_WIN32)
  int plen = sizeof(peer);
  SOCKET cfd = ::accept(static_cast<SOCKET>(lfd), reinterpret_cast<sockaddr*>(&peer), &plen);
  if (cfd == INVALID_SOCKET) {
    if (err) *err = "accept() failed: " + last_sock_err();
    return false;
  }
  tune_socket(static_cast<intptr_t>(cfd));
  sock_.store(static_cast<intptr_t>(cfd), std::memory_order_release);
  if (peer_ip_out) {
    char buf[INET_ADDRSTRLEN] = {};
    if (::inet_ntop(AF_INET, &peer.sin_addr, buf, sizeof(buf))) *peer_ip_out = buf;
  }
  return true;
#elif defined(__linux__)
  socklen_t plen = sizeof(peer);
  int cfd = -1;
  while (true) {
    cfd = ::accept(static_cast<int>(lfd), reinterpret_cast<sockaddr*>(&peer), &plen);
    if (cfd >= 0) break;
    if (errno == EINTR) {
      if (aborted_.load(std::memory_order_acquire)) {
        if (err) *err = "accept() interrupted";
        return false;
      }
      continue;
    }
    if (err) *err = "accept() failed: " + std::string(std::strerror(errno));
    return false;
  }
  tune_socket(static_cast<intptr_t>(cfd));
  sock_.store(static_cast<intptr_t>(cfd), std::memory_order_release);
  if (peer_ip_out) {
    char buf[INET_ADDRSTRLEN] = {};
    if (::inet_ntop(AF_INET, &peer.sin_addr, buf, sizeof(buf))) *peer_ip_out = buf;
  }
  return true;
#else
  (void)peer_ip_out;
  if (err) *err = "unsupported platform";
  return false;
#endif
}

bool M5RemoteAuxLink::connect_to(const std::string& host, uint16_t port, int timeout_ms, std::string* err) {
  close();
  aborted_.store(false, std::memory_order_release);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(100, timeout_ms));
  std::string last_e;

#if defined(_WIN32) || defined(__linux__)
  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* res = nullptr;
  const std::string port_s = std::to_string(port);
  const int gai_rc = ::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res);
  if (gai_rc != 0 || !res) {
    if (err) *err = "getaddrinfo(" + host + ":" + port_s + ") failed";
    return false;
  }
  sockaddr_in target{};
  std::memcpy(&target, res->ai_addr, sizeof(target));
  ::freeaddrinfo(res);

  while (true) {
    if (aborted_.load(std::memory_order_acquire)) {
      if (err) *err = "connect interrupted";
      return false;
    }
#if defined(_WIN32)
    SOCKET fd = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (fd == INVALID_SOCKET) {
      if (err) *err = "socket() failed: " + last_sock_err();
      return false;
    }
    (void)set_nonblocking(fd, true);
    int rc = ::connect(fd, reinterpret_cast<const sockaddr*>(&target), sizeof(target));
    if (rc == 0) {
      tune_socket(static_cast<intptr_t>(fd));
      sock_.store(static_cast<intptr_t>(fd), std::memory_order_release);
      return true;
    }
    const int werr = ::WSAGetLastError();
    if (werr == WSAEWOULDBLOCK || werr == WSAEINPROGRESS) {
      if (sock_wait_ready(fd, aborted_, POLLWRNORM, true, deadline, "connect", &last_e)) {
        int so_err = 0;
        int slen = sizeof(so_err);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &slen) == 0 && so_err == 0) {
          tune_socket(static_cast<intptr_t>(fd));
          sock_.store(static_cast<intptr_t>(fd), std::memory_order_release);
          return true;
        }
        last_e = "connect SO_ERROR=" + std::to_string(so_err);
      }
    } else {
      last_e = "connect failed: WSA error " + std::to_string(werr);
    }
    ::closesocket(fd);
#else
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
      if (err) *err = "socket() failed: " + std::string(std::strerror(errno));
      return false;
    }
    (void)set_nonblocking(fd, true);
    const int rc = ::connect(fd, reinterpret_cast<const sockaddr*>(&target), sizeof(target));
    if (rc == 0) {
      tune_socket(static_cast<intptr_t>(fd));
      sock_.store(static_cast<intptr_t>(fd), std::memory_order_release);
      return true;
    }
    if (errno == EINPROGRESS) {
      if (sock_wait_ready(fd, aborted_, POLLOUT, true, deadline, "connect", &last_e)) {
        int so_err = 0;
        socklen_t slen = sizeof(so_err);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 && so_err == 0) {
          tune_socket(static_cast<intptr_t>(fd));
          sock_.store(static_cast<intptr_t>(fd), std::memory_order_release);
          return true;
        }
        last_e = "connect failed: " + std::string(std::strerror(so_err));
      }
    } else {
      last_e = "connect failed: " + std::string(std::strerror(errno));
    }
    ::close(fd);
#endif
    if (std::chrono::steady_clock::now() >= deadline) {
      if (err) *err = "connect(" + host + ":" + port_s + ") timed out: " + last_e;
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
#else
  (void)host;
  (void)port;
  (void)timeout_ms;
  if (err) *err = "unsupported platform";
  return false;
#endif
}

void M5RemoteAuxLink::interrupt() {
  aborted_.store(true, std::memory_order_release);
  const intptr_t fd = sock_.load(std::memory_order_acquire);
  if (fd != -1) {
#if defined(_WIN32)
    (void)::shutdown(static_cast<SOCKET>(fd), SD_BOTH);
#elif defined(__linux__)
    (void)::shutdown(static_cast<int>(fd), SHUT_RDWR);
#endif
  }
}

void M5RemoteAuxLink::close_client() {
  const intptr_t fd = sock_.exchange(-1, std::memory_order_acq_rel);
  if (fd != -1) {
#if defined(_WIN32)
    (void)::shutdown(static_cast<SOCKET>(fd), SD_BOTH);
    (void)::closesocket(static_cast<SOCKET>(fd));
#elif defined(__linux__)
    (void)::shutdown(static_cast<int>(fd), SHUT_RDWR);
    (void)::close(static_cast<int>(fd));
#endif
  }
}

void M5RemoteAuxLink::close() {
  close_client();
  const intptr_t lfd = listen_fd_.exchange(-1, std::memory_order_acq_rel);
  if (lfd != -1) {
#if defined(_WIN32)
    (void)::closesocket(static_cast<SOCKET>(lfd));
#elif defined(__linux__)
    (void)::close(static_cast<int>(lfd));
#endif
  }
}

bool M5RemoteAuxLink::send_all(const void* data, uint64_t nbytes, std::string* err) {
  if (nbytes == 0) return true;
  const intptr_t fd = sock_.load(std::memory_order_acquire);
  if (fd == -1) {
    if (err) *err = "send() on closed socket";
    return false;
  }
  const int tmo = io_timeout_ms_.load(std::memory_order_relaxed);
  const bool has_dl = (tmo >= 0);
  const auto deadline = has_dl ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(tmo))
                               : std::chrono::steady_clock::time_point{};
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t off = 0;
  while (off < nbytes) {
    if (aborted_.load(std::memory_order_acquire)) {
      if (err) *err = "M5RemoteAux TCP send interrupted";
      return false;
    }
#if defined(_WIN32)
    const int chunk = static_cast<int>(std::min<uint64_t>(nbytes - off, 1ULL << 26));
    const int n = ::send(static_cast<SOCKET>(fd), reinterpret_cast<const char*>(p + off), chunk, 0);
    if (n > 0) {
      off += static_cast<uint64_t>(n);
      continue;
    }
    const int werr = ::WSAGetLastError();
    if (n < 0 && werr == WSAEWOULDBLOCK) {
      if (!sock_wait_ready(static_cast<SOCKET>(fd), aborted_, POLLWRNORM, has_dl, deadline, "M5RA send", err)) {
        return false;
      }
      continue;
    }
    if (err) *err = "send() failed: WSA error " + std::to_string(werr);
    return false;
#elif defined(__linux__)
    const ssize_t n = ::send(static_cast<int>(fd), p + off, static_cast<size_t>(nbytes - off),
                             MSG_NOSIGNAL | MSG_DONTWAIT);
    if (n > 0) {
      off += static_cast<uint64_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      if (!sock_wait_ready(static_cast<int>(fd), aborted_, POLLOUT, has_dl, deadline, "M5RA send", err)) {
        return false;
      }
      continue;
    }
    if (err) *err = "send() failed: " + std::string(std::strerror(errno));
    return false;
#else
    (void)p;
    if (err) *err = "unsupported platform";
    return false;
#endif
  }
  return true;
}

bool M5RemoteAuxLink::recv_all(void* data, uint64_t nbytes, std::string* err) {
  if (nbytes == 0) return true;
  const intptr_t fd = sock_.load(std::memory_order_acquire);
  if (fd == -1) {
    if (err) *err = "recv() on closed socket";
    return false;
  }
  const int tmo = io_timeout_ms_.load(std::memory_order_relaxed);
  const bool has_dl = (tmo >= 0);
  const auto deadline = has_dl ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(tmo))
                               : std::chrono::steady_clock::time_point{};
  auto* p = static_cast<uint8_t*>(data);
  uint64_t off = 0;
  while (off < nbytes) {
    if (aborted_.load(std::memory_order_acquire)) {
      if (err) *err = "M5RemoteAux TCP recv interrupted";
      return false;
    }
#if defined(_WIN32)
    const int chunk = static_cast<int>(std::min<uint64_t>(nbytes - off, 1ULL << 26));
    const int n = ::recv(static_cast<SOCKET>(fd), reinterpret_cast<char*>(p + off), chunk, 0);
    if (n > 0) {
      off += static_cast<uint64_t>(n);
      continue;
    }
    if (n == 0) {
      if (err) *err = aborted_.load(std::memory_order_acquire) ? "M5RA recv interrupted" : "recv() EOF";
      return false;
    }
    const int werr = ::WSAGetLastError();
    if (werr == WSAEWOULDBLOCK) {
      if (!sock_wait_ready(static_cast<SOCKET>(fd), aborted_, POLLRDNORM, has_dl, deadline, "M5RA recv", err)) {
        return false;
      }
      continue;
    }
    if (err) *err = "recv() failed: WSA error " + std::to_string(werr);
    return false;
#elif defined(__linux__)
    const ssize_t n = ::recv(static_cast<int>(fd), p + off, static_cast<size_t>(nbytes - off), MSG_DONTWAIT);
    if (n > 0) {
      off += static_cast<uint64_t>(n);
      continue;
    }
    if (n == 0) {
      if (err) *err = aborted_.load(std::memory_order_acquire) ? "M5RA recv interrupted" : "recv() EOF";
      return false;
    }
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      if (!sock_wait_ready(static_cast<int>(fd), aborted_, POLLIN, has_dl, deadline, "M5RA recv", err)) {
        return false;
      }
      continue;
    }
    if (err) *err = "recv() failed: " + std::string(std::strerror(errno));
    return false;
#else
    (void)p;
    if (err) *err = "unsupported platform";
    return false;
#endif
  }
#if defined(__linux__) && defined(TCP_QUICKACK)
  int one = 1;
  (void)::setsockopt(static_cast<int>(fd), IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
  return true;
}

bool M5RemoteAuxLink::send_frame_iov(M5RaMsgType type, const void* const* ptrs, const uint64_t* lens, int count,
                                     std::string* err) {
  const intptr_t fd = sock_.load(std::memory_order_acquire);
  if (fd == -1) {
    if (err) *err = "send_frame_iov() on closed socket";
    return false;
  }
  uint64_t total = 0;
  for (int i = 0; i < count; ++i) total += lens[i];
  M5RaFrameHdr hdr{kM5RaMagic, static_cast<uint32_t>(type), total};

#if defined(__linux__)
  if (count <= 15) {
    const int tmo = io_timeout_ms_.load(std::memory_order_relaxed);
    const bool has_dl = (tmo >= 0);
    const auto deadline = has_dl ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(tmo))
                                 : std::chrono::steady_clock::time_point{};
    struct iovec iov[16];
    iov[0].iov_base = &hdr;
    iov[0].iov_len = sizeof(hdr);
    int nvec = 1;
    for (int i = 0; i < count; ++i) {
      if (lens[i] == 0) continue;
      iov[nvec].iov_base = const_cast<void*>(ptrs[i]);
      iov[nvec].iov_len = static_cast<size_t>(lens[i]);
      ++nvec;
    }
    int cur = 0;
    while (cur < nvec) {
      if (aborted_.load(std::memory_order_acquire)) {
        if (err) *err = "M5RA sendmsg interrupted";
        return false;
      }
      struct msghdr msg{};
      msg.msg_iov = &iov[cur];
      msg.msg_iovlen = static_cast<size_t>(nvec - cur);
      const ssize_t n = ::sendmsg(static_cast<int>(fd), &msg, MSG_NOSIGNAL | MSG_DONTWAIT);
      if (n < 0) {
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
          if (!sock_wait_ready(static_cast<int>(fd), aborted_, POLLOUT, has_dl, deadline, "M5RA sendmsg", err)) {
            return false;
          }
          continue;
        }
        if (err) *err = "sendmsg() failed: " + std::string(std::strerror(errno));
        return false;
      }
      if (n == 0) {
        if (err) *err = "sendmsg() peer closed";
        return false;
      }
      size_t rem = static_cast<size_t>(n);
      while (cur < nvec && rem >= iov[cur].iov_len) {
        rem -= iov[cur].iov_len;
        ++cur;
      }
      if (cur < nvec && rem > 0) {
        iov[cur].iov_base = static_cast<uint8_t*>(iov[cur].iov_base) + rem;
        iov[cur].iov_len -= rem;
      }
    }
    return true;
  }
#endif
  // Coalesce small frames (<= 64 KiB) into one send() on Windows or >15 segments to prevent tiny packets.
  if (sizeof(hdr) + total <= 65536ULL) {
    uint8_t stack_buf[65536];
    std::memcpy(stack_buf, &hdr, sizeof(hdr));
    size_t off = sizeof(hdr);
    for (int i = 0; i < count; ++i) {
      if (lens[i] > 0) {
        std::memcpy(stack_buf + off, ptrs[i], static_cast<size_t>(lens[i]));
        off += static_cast<size_t>(lens[i]);
      }
    }
    return send_all(stack_buf, static_cast<uint64_t>(off), err);
  }
  if (!send_all(&hdr, sizeof(hdr), err)) return false;
  for (int i = 0; i < count; ++i) {
    if (lens[i] > 0 && !send_all(ptrs[i], lens[i], err)) return false;
  }
  return true;
}

bool M5RemoteAuxLink::send_frame(M5RaMsgType type, const void* payload, uint64_t nbytes, std::string* err) {
  const void* ptrs[1] = {payload};
  const uint64_t lens[1] = {nbytes};
  return send_frame_iov(type, ptrs, lens, nbytes > 0 ? 1 : 0, err);
}

bool M5RemoteAuxLink::recv_header(M5RaFrameHdr* out_hdr, std::string* err) {
  M5RaFrameHdr hdr{};
  if (!recv_all(&hdr, sizeof(hdr), err)) return false;
  if (hdr.magic != kM5RaMagic) {
    if (err) *err = "M5RA frame magic mismatch";
    return false;
  }
  *out_hdr = hdr;
  return true;
}

bool M5RemoteAuxLink::recv_payload(void* dst, uint64_t nbytes, std::string* err) {
  if (nbytes == 0) return true;
  return recv_all(dst, nbytes, err);
}

bool M5RemoteAuxLink::recv_frame(M5RaMsgType* out_type, std::vector<uint8_t>* out_payload, std::string* err) {
  M5RaFrameHdr hdr{};
  if (!recv_header(&hdr, err)) return false;
  if (out_type) *out_type = static_cast<M5RaMsgType>(hdr.type);
  if (out_payload) {
    out_payload->resize(static_cast<size_t>(hdr.payload_bytes));
    if (hdr.payload_bytes > 0 && !recv_payload(out_payload->data(), hdr.payload_bytes, err)) return false;
  } else if (hdr.payload_bytes > 0) {
    std::vector<uint8_t> drain(static_cast<size_t>(hdr.payload_bytes));
    if (!recv_payload(drain.data(), hdr.payload_bytes, err)) return false;
  }
  return true;
}

// ---- M5RemoteAuxClient (Persistent Low-Latency Async I/O Thread) ----

struct M5RemoteAuxClient::Impl {
  M5RemoteAuxLink link;
  M5RaHelloAck caps{};
  M5RaAssignAck assigned{};
  M5RaExecReqHdr req_hdr{};
  M5RemoteAuxStats stats{};
  std::string peer_label;
  std::atomic<bool> ready{false};
  std::atomic<bool> faulted{false};
  mutable std::mutex fault_mu;
  std::string fault_err;
  bool force_fp32 = m5_ra_force_fp32_env();
  int rpc_timeout_ms = m5_ra_timeout_ms_env();
  uint64_t next_seq = 1;

  void mark_faulted(const std::string& msg) {
    link.close();
    ready.store(false, std::memory_order_release);
    {
      std::lock_guard<std::mutex> flk(fault_mu);
      if (fault_err.empty()) {
        fault_err = msg.empty() ? "M5 RemoteAux transport fault" : msg;
      }
    }
    faulted.store(true, std::memory_order_release);
  }

  std::string get_fault_err() const {
    std::lock_guard<std::mutex> flk(fault_mu);
    return fault_err;
  }

  // Persistent spinning/CV I/O thread (0 pthread_create per layer!)
  std::thread io_thread;
  std::mutex mu;
  std::condition_variable cv;
  std::mutex done_mu;
  std::condition_variable done_cv;
  std::atomic<bool> stop{false};
  uint64_t pad_ep0_[7]{};  // cache-line separation without triggering MSVC C4324
  std::atomic<uint64_t> epoch{0};
  uint64_t pad_ep1_[7]{};
  std::atomic<uint64_t> done_ep{0};
  uint64_t pad_ep2_[7]{};
  uint64_t launched_ep = 0;
  int spin_us = 25000;
  bool inflight = false;

  // Per-request state
  const float* req_z_in_f32 = nullptr;
  const M5RaExecGroupDesc* req_groups = nullptr;
  const int32_t* req_rows = nullptr;
  const float* req_w = nullptr;
  void* req_out_buf = nullptr;
  std::vector<uint16_t> tx_z_f16;

  bool resp_is_fp16 = false;
  bool io_ok = true;
  std::string io_err;
  std::vector<uint8_t> rx_tmp;

  void start_io_thread() {
    if (io_thread.joinable()) return;
    stop.store(false, std::memory_order_relaxed);
    epoch.store(0, std::memory_order_relaxed);
    done_ep.store(0, std::memory_order_relaxed);
    launched_ep = 0;
    if (const char* e = std::getenv("VX_M5_REMOTE_AUX_SPIN_MS"); e && *e) {
      const int ms = std::atoi(e);
      if (ms >= 0 && ms <= 500) spin_us = ms * 1000;
    }
    io_thread = std::thread([this]() { io_loop(); });
  }

  void stop_io_thread() {
    if (!io_thread.joinable()) return;
    {
      std::lock_guard<std::mutex> lk(mu);
      stop.store(true, std::memory_order_release);
      epoch.fetch_add(1, std::memory_order_acq_rel);
    }
    link.interrupt();
    cv.notify_one();
    io_thread.join();
    {
      std::lock_guard<std::mutex> dlk(done_mu);
      done_ep.store(launched_ep, std::memory_order_release);
    }
    done_cv.notify_all();
    inflight = false;
  }

  void io_loop() {
    uint64_t my_ep = 0;
    while (true) {
      uint64_t cur = epoch.load(std::memory_order_acquire);
      if (cur == my_ep && !stop.load(std::memory_order_acquire)) {
        if (spin_us > 0) {
          const auto t0 = std::chrono::steady_clock::now();
          int it = 0;
          while ((cur = epoch.load(std::memory_order_acquire)) == my_ep && !stop.load(std::memory_order_acquire)) {
            cpu_pause_hint();
            if ((++it & 255) == 0) {
              if (std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count() >= spin_us) {
                break;
              }
            }
          }
        }
        if (cur == my_ep && !stop.load(std::memory_order_acquire)) {
          std::unique_lock<std::mutex> lk(mu);
          cv.wait(lk, [&]() {
            return stop.load(std::memory_order_acquire) || epoch.load(std::memory_order_acquire) != my_ep;
          });
          cur = epoch.load(std::memory_order_acquire);
        }
      }
      if (stop.load(std::memory_order_acquire)) return;
      my_ep = cur;

      io_ok = true;
      io_err.clear();
      resp_is_fp16 = false;

      if (faulted.load(std::memory_order_acquire) || !link.is_connected()) {
        io_ok = false;
        const std::string prev = get_fault_err();
        io_err = prev.empty()
                     ? "M5 RemoteAux session is closed/faulted; reconnect and re-ASSIGN required"
                     : ("M5 RemoteAux session faulted (" + prev + "); reconnect and re-ASSIGN required");
        {
          std::lock_guard<std::mutex> dlk(done_mu);
          done_ep.store(my_ep, std::memory_order_release);
        }
        done_cv.notify_one();
        continue;
      }

      const size_t z_elems = static_cast<size_t>(req_hdr.R) * static_cast<size_t>(req_hdr.d_lat);
      const bool use_in_f16 = ((req_hdr.flags & kM5RaFlagInputFp16) != 0u) &&
                              m5_ra_fp32_safe_for_fp16(req_z_in_f32, z_elems);
      M5RaExecReqHdr wire_hdr = req_hdr;
      const void* z_ptr = req_z_in_f32;
      uint64_t z_bytes = static_cast<uint64_t>(z_elems) * sizeof(float);
      if (use_in_f16) {
        tx_z_f16.resize(z_elems);
        m5_ra_f32_to_f16(req_z_in_f32, tx_z_f16.data(), z_elems);
        z_ptr = tx_z_f16.data();
        z_bytes = static_cast<uint64_t>(z_elems) * sizeof(uint16_t);
      } else {
        wire_hdr.flags &= ~kM5RaFlagInputFp16;
      }

      const uint64_t g_bytes = static_cast<uint64_t>(wire_hdr.n_groups) * sizeof(M5RaExecGroupDesc);
      const uint64_t r_bytes = static_cast<uint64_t>(wire_hdr.total_cells) * sizeof(int32_t);
      const uint64_t w_bytes = static_cast<uint64_t>(wire_hdr.total_cells) * sizeof(float);
      const void* ptrs[5] = {&wire_hdr, z_ptr, req_groups, req_rows, req_w};
      const uint64_t lens[5] = {sizeof(wire_hdr), z_bytes, g_bytes, r_bytes, w_bytes};

      const int tmo = rpc_timeout_ms;
      const auto rpc_t0 = std::chrono::steady_clock::now();
      auto rem_tmo_ms = [&]() -> int {
        if (tmo < 0) return -1;
        const auto el = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - rpc_t0)
                            .count();
        return static_cast<int>(std::max<int64_t>(0, static_cast<int64_t>(tmo) - el));
      };

      auto validate_resp_hdr = [&](const M5RaExecRespHdr& rhdr, uint64_t data_bytes, bool* out_f16) -> bool {
        if (rhdr.seq != wire_hdr.seq) {
          io_err = "M5 RemoteAux ExecResp sequence mismatch (expected " + std::to_string(wire_hdr.seq) +
                   ", got " + std::to_string(rhdr.seq) + ")";
          return false;
        }
        if (rhdr.R != wire_hdr.R || rhdr.d_lat != wire_hdr.d_lat) {
          io_err = "M5 RemoteAux ExecResp shape mismatch";
          return false;
        }
        if (rhdr.status != 0) {
          io_err = "M5 RemoteAux worker returned ExecResp error status " + std::to_string(rhdr.status);
          return false;
        }
        const bool is_f16 = (rhdr.flags & kM5RaFlagWantOutFp16) != 0u;
        const uint64_t expect_b = static_cast<uint64_t>(z_elems) * (is_f16 ? sizeof(uint16_t) : sizeof(float));
        if (data_bytes != expect_b) {
          io_err = "M5 RemoteAux ExecResp payload size mismatch";
          return false;
        }
        *out_f16 = is_f16;
        return true;
      };

      link.set_io_timeout_ms(tmo);
      if (!link.send_frame_iov(M5RaMsgType::ExecReq, ptrs, lens, 5, &io_err)) {
        io_ok = false;
      } else {
        stats.tx_bytes += sizeof(M5RaFrameHdr) + sizeof(wire_hdr) + z_bytes + g_bytes + r_bytes + w_bytes;
        M5RaFrameHdr fhdr{};
        link.set_io_timeout_ms(rem_tmo_ms());
        if (!link.recv_header(&fhdr, &io_err)) {
          io_ok = false;
        } else if (static_cast<M5RaMsgType>(fhdr.type) != M5RaMsgType::ExecResp ||
                   fhdr.payload_bytes < sizeof(M5RaExecRespHdr)) {
          io_ok = false;
          io_err = "Unexpected ExecResp frame from M5 RemoteAux worker";
        } else {
          M5RaExecRespHdr rhdr{};
          const uint64_t data_bytes = fhdr.payload_bytes - sizeof(M5RaExecRespHdr);
          // Receive header + output payload; coalesce small responses into 1 recv_payload!
          if (fhdr.payload_bytes <= 65536ULL) {
            rx_tmp.resize(static_cast<size_t>(fhdr.payload_bytes));
            link.set_io_timeout_ms(rem_tmo_ms());
            if (!link.recv_payload(rx_tmp.data(), fhdr.payload_bytes, &io_err)) {
              io_ok = false;
            } else {
              std::memcpy(&rhdr, rx_tmp.data(), sizeof(rhdr));
              stats.rx_bytes += sizeof(M5RaFrameHdr) + fhdr.payload_bytes;
              bool is_f16 = false;
              if (!validate_resp_hdr(rhdr, data_bytes, &is_f16)) {
                io_ok = false;
              } else {
                if (data_bytes > 0 && req_out_buf) {
                  std::memcpy(req_out_buf, rx_tmp.data() + sizeof(rhdr), static_cast<size_t>(data_bytes));
                }
                resp_is_fp16 = is_f16;
              }
            }
          } else {
            link.set_io_timeout_ms(rem_tmo_ms());
            if (!link.recv_payload(&rhdr, sizeof(rhdr), &io_err)) {
              io_ok = false;
            } else {
              bool is_f16 = false;
              if (!validate_resp_hdr(rhdr, data_bytes, &is_f16)) {
                io_ok = false;
              } else {
                link.set_io_timeout_ms(rem_tmo_ms());
                if (data_bytes > 0 && !link.recv_payload(req_out_buf, data_bytes, &io_err)) {
                  io_ok = false;
                } else {
                  stats.rx_bytes += sizeof(M5RaFrameHdr) + fhdr.payload_bytes;
                  resp_is_fp16 = is_f16;
                }
              }
            }
          }
        }
      }
      if (!io_ok) {
        // Tear down the TCP socket immediately on any timeout/transport/framing/protocol failure so a
        // delayed or misaligned response from this request can NEVER contaminate a subsequent EXEC call.
        mark_faulted(io_err);
      }
      {
        std::lock_guard<std::mutex> dlk(done_mu);
        done_ep.store(my_ep, std::memory_order_release);
      }
      done_cv.notify_one();
    }
  }
};

M5RemoteAuxClient::M5RemoteAuxClient() : impl_(std::make_unique<Impl>()) {}
M5RemoteAuxClient::~M5RemoteAuxClient() { shutdown(); }

void M5RemoteAuxClient::shutdown() {
  if (!impl_) return;
  impl_->stop_io_thread();
  impl_->link.close();
  impl_->ready.store(false, std::memory_order_release);
  impl_->faulted.store(false, std::memory_order_release);
  {
    std::lock_guard<std::mutex> flk(impl_->fault_mu);
    impl_->fault_err.clear();
  }
}

void M5RemoteAuxClient::set_rpc_timeout_ms(int timeout_ms) {
  if (!impl_) return;
  impl_->rpc_timeout_ms = timeout_ms;
  impl_->link.set_io_timeout_ms(timeout_ms);
}

int M5RemoteAuxClient::rpc_timeout_ms() const { return impl_ ? impl_->rpc_timeout_ms : 60000; }
bool M5RemoteAuxClient::is_connected() const { return impl_ && impl_->link.is_connected(); }
bool M5RemoteAuxClient::is_ready() const {
  return impl_ && impl_->ready.load(std::memory_order_acquire) &&
         !impl_->faulted.load(std::memory_order_acquire) && impl_->link.is_connected();
}
bool M5RemoteAuxClient::is_faulted() const { return impl_ && impl_->faulted.load(std::memory_order_acquire); }
std::string M5RemoteAuxClient::last_error() const { return impl_ ? impl_->get_fault_err() : std::string{}; }
const std::string& M5RemoteAuxClient::peer_label() const { return impl_->peer_label; }
const M5RaHelloAck& M5RemoteAuxClient::caps() const { return impl_->caps; }
const M5RaAssignAck& M5RemoteAuxClient::assigned() const { return impl_->assigned; }
const M5RemoteAuxStats& M5RemoteAuxClient::stats() const { return impl_->stats; }

bool M5RemoteAuxClient::connect_and_hello(const std::string& host, uint16_t port,
                                          int n_layer, int n_moe, int n_expert, int d_lat,
                                          int max_rows, float clamp_c,
                                          M5CheckpointFingerprint checkpoint_fp,
                                          M5RaHelloAck* out_ack, std::string* err) {
  shutdown();
  if (!checkpoint_fp.valid()) {
    if (err) *err = "Invalid zero checkpoint fingerprint for M5 RemoteAux HELLO";
    return false;
  }
  if (!std::isfinite(clamp_c)) {
    if (err) *err = "Non-finite clamp_c for M5 RemoteAux HELLO";
    return false;
  }
  impl_->peer_label = host + ":" + std::to_string(port);
  impl_->force_fp32 = m5_ra_force_fp32_env();
  impl_->next_seq = 1;
  const int conn_tmo = (impl_->rpc_timeout_ms > 0) ? std::min(15000, impl_->rpc_timeout_ms) : 15000;
  if (!impl_->link.connect_to(host, port, conn_tmo, err)) return false;
  impl_->link.set_io_timeout_ms(impl_->rpc_timeout_ms);

  M5RaHelloReq req{kM5RaProtoVer, n_layer, n_moe, n_expert, d_lat, max_rows, clamp_c, 0u,
                   checkpoint_fp.lo, checkpoint_fp.hi};
  if (!impl_->link.send_frame(M5RaMsgType::Hello, &req, sizeof(req), err)) {
    shutdown();
    return false;
  }
  M5RaMsgType mt{};
  std::vector<uint8_t> pay;
  if (!impl_->link.recv_frame(&mt, &pay, err) || mt != M5RaMsgType::HelloAck ||
      pay.size() != sizeof(M5RaHelloAck)) {
    if (err && err->empty()) *err = "Invalid HelloAck from M5 RemoteAux worker " + impl_->peer_label;
    shutdown();
    return false;
  }
  M5RaHelloAck ack{};
  std::memcpy(&ack, pay.data(), sizeof(ack));
  const M5CheckpointFingerprint wfp{ack.checkpoint_fp_lo, ack.checkpoint_fp_hi};
  if (ack.status != 0 || ack.n_gpus <= 0 || ack.n_gpus > kM5RaMaxGpus) {
    if (err) {
      if (ack.status == -2) {
        *err = "M5 RemoteAux worker " + impl_->peer_label +
               " rejected Hello: checkpoint fingerprint mismatch (primary=" +
               format_m5_checkpoint_fingerprint(checkpoint_fp) + ", worker=" +
               format_m5_checkpoint_fingerprint(wfp) + ")";
      } else if (ack.status == -3) {
        *err = "M5 RemoteAux worker " + impl_->peer_label +
               " rejected Hello: relu_sqr_clamp mismatch (primary=" + std::to_string(clamp_c) +
               ", worker=" + std::to_string(ack.clamp_c) + ")";
      } else {
        *err = "M5 RemoteAux worker " + impl_->peer_label + " rejected Hello (status=" + std::to_string(ack.status) +
               ", n_gpus=" + std::to_string(ack.n_gpus) + ")";
      }
    }
    shutdown();
    return false;
  }
  if (wfp != checkpoint_fp) {
    if (err) {
      *err = "M5 RemoteAux worker " + impl_->peer_label +
             " HelloAck checkpoint fingerprint mismatch (primary=" +
             format_m5_checkpoint_fingerprint(checkpoint_fp) + ", worker=" +
             format_m5_checkpoint_fingerprint(wfp) + ")";
    }
    shutdown();
    return false;
  }
  if (!std::isfinite(ack.clamp_c) || std::fabs(ack.clamp_c - clamp_c) > 1e-6f) {
    if (err) {
      *err = "M5 RemoteAux worker " + impl_->peer_label +
             " HelloAck relu_sqr_clamp mismatch (primary=" + std::to_string(clamp_c) +
             ", worker=" + std::to_string(ack.clamp_c) + ")";
    }
    shutdown();
    return false;
  }
  impl_->caps = ack;
  if (out_ack) *out_ack = ack;
  return true;
}

bool M5RemoteAuxClient::assign_experts(const std::vector<M5RaAssignEntry>& entries, uint64_t expected_bytes,
                                       M5RaAssignAck* out_ack, std::string* err) {
  if (!is_connected()) {
    if (err) *err = "M5RemoteAuxClient not connected";
    return false;
  }
  // Loading 60+ GiB from cold HDD/NFS/SSHFS on a remote worker can take ~15 min on cold page cache; allow >= 1800s for ASSIGN.
  const int prev_tmo = impl_->rpc_timeout_ms;
  impl_->link.set_io_timeout_ms(std::max(prev_tmo, 1800000));

  M5RaAssignHdr ah{static_cast<uint32_t>(entries.size()), 0u, expected_bytes};
  const void* ptrs[2] = {&ah, entries.empty() ? nullptr : entries.data()};
  const uint64_t lens[2] = {sizeof(ah), static_cast<uint64_t>(entries.size()) * sizeof(M5RaAssignEntry)};
  if (!impl_->link.send_frame_iov(M5RaMsgType::Assign, ptrs, lens, entries.empty() ? 1 : 2, err)) {
    impl_->link.set_io_timeout_ms(prev_tmo);
    shutdown();
    return false;
  }
  M5RaMsgType mt{};
  std::vector<uint8_t> pay;
  if (!impl_->link.recv_frame(&mt, &pay, err) || mt != M5RaMsgType::AssignAck ||
      pay.size() != sizeof(M5RaAssignAck)) {
    impl_->link.set_io_timeout_ms(prev_tmo);
    if (err && err->empty()) *err = "Invalid AssignAck from M5 RemoteAux worker " + impl_->peer_label;
    shutdown();
    return false;
  }
  impl_->link.set_io_timeout_ms(prev_tmo);
  M5RaAssignAck ack{};
  std::memcpy(&ack, pay.data(), sizeof(ack));
  if (ack.status != 0) {
    if (err) *err = "M5 RemoteAux worker ASSIGN failed (status=" + std::to_string(ack.status) + ")";
    shutdown();
    return false;
  }
  impl_->assigned = ack;
  impl_->faulted.store(false, std::memory_order_release);
  {
    std::lock_guard<std::mutex> flk(impl_->fault_mu);
    impl_->fault_err.clear();
  }
  impl_->ready.store(true, std::memory_order_release);
  impl_->start_io_thread();
  if (out_ack) *out_ack = ack;
  return true;
}

void M5RemoteAuxClient::dispatch_async(int layer, int R, int d_lat, const float* z_in_f32,
                                       const M5RaExecGroupDesc* groups, int n_groups,
                                       const int32_t* cell_rows, const float* cell_w, int total_cells,
                                       bool exact_mode, bool det_reduce, bool use_pf_f16,
                                       void* out_buf) {
  impl_->req_hdr.layer = layer;
  impl_->req_hdr.R = R;
  impl_->req_hdr.n_groups = n_groups;
  impl_->req_hdr.total_cells = total_cells;
  impl_->req_hdr.d_lat = d_lat;
  uint32_t flags = 0u;
  if (!det_reduce && !exact_mode && !impl_->force_fp32) {
    flags |= kM5RaFlagInputFp16 | kM5RaFlagWantOutFp16;
  }
  if (exact_mode) flags |= kM5RaFlagExactMode;
  if (det_reduce) flags |= kM5RaFlagDetReduce;
  if (use_pf_f16 && !det_reduce && !exact_mode) flags |= kM5RaFlagUsePfF16;
  impl_->req_hdr.flags = flags;
  impl_->req_hdr.seq = impl_->next_seq++;
  impl_->req_z_in_f32 = z_in_f32;
  impl_->req_groups = groups;
  impl_->req_rows = cell_rows;
  impl_->req_w = cell_w;
  impl_->req_out_buf = out_buf;
  impl_->stats.exec_calls += 1;
  impl_->stats.exec_cells += static_cast<uint64_t>(total_cells);

  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->launched_ep = impl_->epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
    impl_->inflight = true;
  }
  impl_->cv.notify_one();
}

void M5RemoteAuxClient::wait_no_throw() noexcept {
  if (!impl_ || !impl_->inflight) return;
  const uint64_t target = impl_->launched_ep;
  int it = 0;
  while (impl_->done_ep.load(std::memory_order_acquire) < target) {
    cpu_pause_hint();
    if (++it > 4000) {
      std::unique_lock<std::mutex> dlk(impl_->done_mu);
      impl_->done_cv.wait(dlk, [&]() { return impl_->done_ep.load(std::memory_order_acquire) >= target; });
      break;
    }
  }
  impl_->inflight = false;
}

bool M5RemoteAuxClient::wait_and_receive(bool* out_is_fp16, std::string* err) {
  if (!impl_) return false;
  if (!impl_->inflight) {
    if (out_is_fp16) *out_is_fp16 = false;
    return true;
  }
  const auto wt0 = std::chrono::steady_clock::now();
  wait_no_throw();
  impl_->stats.total_wait_ms +=
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
  if (!impl_->io_ok) {
    if (err) *err = impl_->io_err.empty() ? "M5 RemoteAux RPC failed" : impl_->io_err;
    return false;
  }
  if (out_is_fp16) *out_is_fp16 = impl_->resp_is_fp16;
  return true;
}

#if !defined(VX_M5_HAVE_CUDA_WORKER)
bool run_m5_aux_worker(const M5AuxWorkerConfig& cfg, std::string* err) {
  (void)cfg;
  if (err) *err = "m5-aux-worker requires a CUDA build (built with -DVX_CUDA=OFF)";
  return false;
}
#endif

}  // namespace vx::mistral5
