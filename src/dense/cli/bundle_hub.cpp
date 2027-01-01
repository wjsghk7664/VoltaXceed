#include "cli/bundle_hub.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "core/error.h"
#include "core/version.h"
#include "fitq/fitq2_file.h"
#include "fitq/fitq_dense_model.h"
#include "fitq/fitq_file.h"
#include "gguf/gguf.h"
#include "platform/platform.h"
#include "server/openai_server.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace axd::cli {

namespace fs = std::filesystem;

namespace {

std::string to_lower_ascii(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

std::string trim_ws(std::string_view sv) {
  size_t b = 0;
  while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
  size_t e = sv.size();
  while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
  return std::string(sv.substr(b, e - b));
}

std::string getenv_str(const char* name) {
  if (const char* v = std::getenv(name); v && *v) return std::string(v);
  return {};
}

bool ends_with_ci(std::string_view s, std::string_view suffix) {
  if (s.size() < suffix.size()) return false;
  return to_lower_ascii(s.substr(s.size() - suffix.size())) == to_lower_ascii(suffix);
}

bool is_hex_str_of_len(std::string_view s, size_t expected_len) {
  if (s.size() != expected_len) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
  }
  return true;
}

bool is_safe_hf_component(std::string_view s) {
  if (s.empty() || s.size() > 128) return false;
  if (s == "." || s == ".." || s.front() == '-' || s.front() == '.') return false;
  if (s.find("..") != std::string_view::npos) return false;
  for (char c : s) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
    if (!ok) return false;
  }
  return true;
}

bool is_safe_hf_revision(std::string_view s) {
  if (s.empty() || s.size() > 128) return false;
  if (s == "." || s == ".." || s.front() == '-' || s.front() == '/' || s.back() == '/') return false;
  if (s.find("..") != std::string_view::npos || s.find("//") != std::string_view::npos) return false;
  for (char c : s) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.' || c == '/';
    if (!ok) return false;
  }
  return true;
}

std::string url_encode_hf_revision(std::string_view rev) {
  static constexpr char kHex[] = "0123456789ABCDEF";
  std::string out;
  out.reserve(rev.size() + 8);
  for (unsigned char c : rev) {
    const bool unreserved = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                            (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~';
    if (unreserved) {
      out.push_back(static_cast<char>(c));
    } else {
      out.push_back('%');
      out.push_back(kHex[(c >> 4) & 0xFu]);
      out.push_back(kHex[c & 0xFu]);
    }
  }
  return out;
}

bool is_safe_remote_relpath(std::string_view s) {
  if (s.empty() || s.size() > 512) return false;
  if (s.front() == '/' || s.back() == '/' || s.front() == '\\' || s.front() == '-') return false;
  if (s.find('\\') != std::string_view::npos) return false;
  if (s.find(':') != std::string_view::npos) return false;
  if (s.find('?') != std::string_view::npos || s.find('#') != std::string_view::npos) return false;
  for (unsigned char c : s) {
    if (c < 0x20 || c == 0x7f) return false;
  }
  int depth = 0;
  size_t pos = 0;
  while (pos <= s.size()) {
    const size_t slash = s.find('/', pos);
    const std::string_view seg = (slash == std::string_view::npos) ? s.substr(pos) : s.substr(pos, slash - pos);
    if (seg.empty() || seg == "." || seg == ".." || seg.front() == '-') return false;
    if (++depth > 8) return false;
    if (slash == std::string_view::npos) break;
    pos = slash + 1;
  }
  return true;
}

std::string_view remote_leaf_name(std::string_view rel) {
  const size_t slash = rel.rfind('/');
  return (slash == std::string_view::npos) ? rel : rel.substr(slash + 1);
}

std::string infer_quant_hint_from_name(std::string_view fname_lower) {
  static constexpr std::array<std::pair<const char*, const char*>, 33> kHints = {{
      {"win16g-dflash", "Win16G-DFlash"},
      {"win12g-dflash", "Win12G-DFlash"},
      {"win32g", "Win32G-NVFP4-VTQ"},
      {"win16g", "Win16G-NVFP4-VTQ"},
      {"win12g", "Win12G-NVFP4-VTQ"},
      {"fitq_t5", "FITQ_T5"},
      {"fitq_t4", "FITQ_T4"},
      {"fitq_t3p5", "FITQ_T3P5"},
      {"fitq_t3", "FITQ_T3"},
      {"fitq_t2p5", "FITQ_T2P5"},
      {"fitq_t2", "FITQ_T2"},
      {"fitq", "FITQ"},
      {"vtq_t5", "VTQ_T5"},
      {"vtq_t4", "VTQ_T4"},
      {"vtq-t4", "VTQ_T4"},
      {"vtq_t3p5", "VTQ_T3P5"},
      {"vtq_t3", "VTQ_T3"},
      {"vtq-t3", "VTQ_T3"},
      {"vtq", "VTQ"},
      {"nvfp4", "NVFP4"},
      {"mxfp4", "MXFP4"},
      {"mxfp8", "MXFP8"},
      {"q8_0", "Q8_0"},
      {"q6_k", "Q6_K"},
      {"q5_k_m", "Q5_K_M"},
      {"q5_k_s", "Q5_K_S"},
      {"q4_k_m", "Q4_K_M"},
      {"q4_k_s", "Q4_K_S"},
      {"q4_0", "Q4_0"},
      {"iq4_xs", "IQ4_XS"},
      {"bf16", "BF16"},
      {"f16", "F16"},
      {"f32", "F32"},
  }};
  for (const auto& [needle, label] : kHints) {
    if (fname_lower.find(needle) != std::string_view::npos) return label;
  }
  return ends_with_ci(fname_lower, ".fitq") ? "FITQ" : "GGUF";
}

struct SplitNameInfo {
  bool is_split = false;
  std::string base_stem;
  int shard_no = 1;
  int shard_total = 1;
  int digit_width = 5;
};

SplitNameInfo parse_split_gguf_name(const std::string& filename) {
  static const std::regex kSplitRe(R"(^(.+)-(\d{4,6})-of-(\d{4,6})\.gguf$)", std::regex::icase);
  std::smatch m;
  if (std::regex_match(filename, m, kSplitRe)) {
    if (m[2].length() != m[3].length()) return {};
    const int total = std::atoi(m[3].str().c_str());
    if (total <= 0) return {};
    SplitNameInfo info;
    info.is_split = true;
    info.base_stem = m[1].str();
    info.shard_no = std::atoi(m[2].str().c_str());
    info.shard_total = total;
    info.digit_width = static_cast<int>(m[2].length());
    return info;
  }
  return {};
}

// Pure C++20 FIPS 180-4 SHA-256 implementation (zero external deps).
class Sha256Ctx {
 public:
  void update(const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
      buf_[buf_len_++] = data[i];
      if (buf_len_ == 64) {
        compress(buf_);
        total_bits_ += 512;
        buf_len_ = 0;
      }
    }
  }

  std::string finish_hex() {
    total_bits_ += static_cast<uint64_t>(buf_len_) * 8ull;
    buf_[buf_len_++] = 0x80u;
    if (buf_len_ > 56) {
      while (buf_len_ < 64) buf_[buf_len_++] = 0;
      compress(buf_);
      buf_len_ = 0;
    }
    while (buf_len_ < 56) buf_[buf_len_++] = 0;
    for (int i = 7; i >= 0; --i) {
      buf_[buf_len_++] = static_cast<uint8_t>((total_bits_ >> (i * 8)) & 0xFFu);
    }
    compress(buf_);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint32_t w : h_) {
      for (int s = 28; s >= 0; s -= 4) {
        out.push_back(kHex[(w >> s) & 0xFu]);
      }
    }
    return out;
  }

 private:
  static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

  void compress(const uint8_t blk[64]) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(blk[i * 4]) << 24) |
             (static_cast<uint32_t>(blk[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(blk[i * 4 + 2]) << 8) |
             static_cast<uint32_t>(blk[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      h = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
  }

  uint32_t h_[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint8_t buf_[64]{};
  size_t buf_len_ = 0;
  uint64_t total_bits_ = 0;
};

// Argv-safe curl execution (no shell invocation; `-K -` stdin auth keeps HF_TOKEN out of argv/ps,
// and `!inherit_stderr` redirects stderr to `NUL` on Windows and `/dev/null` on POSIX).
int run_curl_process(const std::vector<std::string>& args,
                     std::string_view stdin_config,
                     std::string* stdout_capture,
                     bool inherit_stderr) {
#if defined(_WIN32)
  auto quote_win_arg = [](const std::string& a) -> std::string {
    if (!a.empty() && a.find_first_of(" \t\n\v\"") == std::string::npos) return a;
    std::string out = "\"";
    size_t bs = 0;
    for (char c : a) {
      if (c == '\\') {
        ++bs;
      } else if (c == '"') {
        out.append(bs * 2 + 1, '\\');
        out.push_back('"');
        bs = 0;
      } else {
        out.append(bs, '\\');
        out.push_back(c);
        bs = 0;
      }
    }
    out.append(bs * 2, '\\');
    out.push_back('"');
    return out;
  };
  std::string cmd = "curl.exe";
  for (const auto& a : args) {
    cmd += ' ';
    cmd += quote_win_arg(a);
  }
  const int wlen = MultiByteToWideChar(CP_UTF8, 0, cmd.c_str(), -1, nullptr, 0);
  if (wlen <= 0) return -1;
  std::wstring wcmd(static_cast<size_t>(wlen), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, cmd.c_str(), -1, wcmd.data(), wlen);

  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof(sa);
  sa.bInheritHandle = TRUE;

  HANDLE in_rd = nullptr, in_wr = nullptr;
  HANDLE out_rd = nullptr, out_wr = nullptr;
  HANDLE nul_err = INVALID_HANDLE_VALUE;
  if (!stdin_config.empty()) {
    if (!CreatePipe(&in_rd, &in_wr, &sa, 0)) return -1;
    SetHandleInformation(in_wr, HANDLE_FLAG_INHERIT, 0);
  }
  if (stdout_capture) {
    if (!CreatePipe(&out_rd, &out_wr, &sa, 0)) {
      if (in_rd) CloseHandle(in_rd);
      if (in_wr) CloseHandle(in_wr);
      return -1;
    }
    SetHandleInformation(out_rd, HANDLE_FLAG_INHERIT, 0);
  }
  if (!inherit_stderr) {
    nul_err = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                          &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  }

  STARTUPINFOW si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdInput = in_rd ? in_rd : GetStdHandle(STD_INPUT_HANDLE);
  si.hStdOutput = out_wr ? out_wr : GetStdHandle(STD_OUTPUT_HANDLE);
  si.hStdError = (!inherit_stderr && nul_err != INVALID_HANDLE_VALUE) ? nul_err : GetStdHandle(STD_ERROR_HANDLE);

  PROCESS_INFORMATION pi{};
  const BOOL ok = CreateProcessW(nullptr, wcmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);
  if (in_rd) CloseHandle(in_rd);
  if (out_wr) CloseHandle(out_wr);
  if (nul_err != INVALID_HANDLE_VALUE) CloseHandle(nul_err);
  if (!ok) {
    if (in_wr) CloseHandle(in_wr);
    if (out_rd) CloseHandle(out_rd);
    return -1;
  }
  if (in_wr) {
    DWORD written = 0;
    size_t off = 0;
    while (off < stdin_config.size()) {
      const DWORD chunk = static_cast<DWORD>(std::min<size_t>(stdin_config.size() - off, 65536));
      if (!WriteFile(in_wr, stdin_config.data() + off, chunk, &written, nullptr) || written == 0) break;
      off += written;
    }
    CloseHandle(in_wr);
  }
  if (out_rd) {
    char buf[8192];
    DWORD nread = 0;
    while (ReadFile(out_rd, buf, sizeof(buf), &nread, nullptr) && nread > 0) {
      stdout_capture->append(buf, nread);
    }
    CloseHandle(out_rd);
  }
  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD code = 1;
  GetExitCodeProcess(pi.hProcess, &code);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  return static_cast<int>(code);
#else
  int in_pipe[2] = {-1, -1};
  int out_pipe[2] = {-1, -1};
  if (!stdin_config.empty() && ::pipe(in_pipe) != 0) return -1;
  if (stdout_capture && ::pipe(out_pipe) != 0) {
    if (in_pipe[0] >= 0) { ::close(in_pipe[0]); ::close(in_pipe[1]); }
    return -1;
  }
  const pid_t pid = ::fork();
  if (pid < 0) {
    if (in_pipe[0] >= 0) { ::close(in_pipe[0]); ::close(in_pipe[1]); }
    if (out_pipe[0] >= 0) { ::close(out_pipe[0]); ::close(out_pipe[1]); }
    return -1;
  }
  if (pid == 0) {
    if (in_pipe[0] >= 0) {
      ::dup2(in_pipe[0], STDIN_FILENO);
      ::close(in_pipe[0]);
      ::close(in_pipe[1]);
    }
    if (out_pipe[1] >= 0) {
      ::dup2(out_pipe[1], STDOUT_FILENO);
      ::close(out_pipe[0]);
      ::close(out_pipe[1]);
    }
    if (!inherit_stderr) {
      int devnull = ::open("/dev/null", O_WRONLY);
      if (devnull >= 0) {
        ::dup2(devnull, STDERR_FILENO);
        ::close(devnull);
      }
    }
    std::vector<char*> argv;
    argv.reserve(args.size() + 2);
    std::string prog = "curl";
    argv.push_back(prog.data());
    std::vector<std::string> copy_args = args;
    for (auto& a : copy_args) argv.push_back(a.data());
    argv.push_back(nullptr);
    ::execvp("curl", argv.data());
    ::_exit(127);
  }
  if (in_pipe[0] >= 0) ::close(in_pipe[0]);
  if (out_pipe[1] >= 0) ::close(out_pipe[1]);
  if (in_pipe[1] >= 0) {
    size_t off = 0;
    while (off < stdin_config.size()) {
      const ssize_t w = ::write(in_pipe[1], stdin_config.data() + off, stdin_config.size() - off);
      if (w <= 0) break;
      off += static_cast<size_t>(w);
    }
    ::close(in_pipe[1]);
  }
  if (out_pipe[0] >= 0) {
    char buf[8192];
    while (true) {
      const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
      if (n <= 0) break;
      stdout_capture->append(buf, static_cast<size_t>(n));
    }
    ::close(out_pipe[0]);
  }
  int status = 0;
  ::waitpid(pid, &status, 0);
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  return 1;
#endif
}

std::string build_curl_auth_stdin(std::string_view token) {
  if (token.empty()) return {};
  std::string clean;
  clean.reserve(token.size());
  for (char c : token) {
    if (c != '\r' && c != '\n' && c != '"') clean.push_back(c);
  }
  if (clean.empty()) return {};
  return "header = \"Authorization: Bearer " + clean + "\"\n";
}

struct ScannedEntry {
  fs::path path;  // Primary shard path (shard 1 for split GGUF) or .fitq file
  std::string base_name;
  GgufRole role = GgufRole::Unknown;
  std::string arch;
  std::string quant_hint;
  std::string norm_family;
  int n_embd = 0;
  int n_layer = 0;
  int64_t min_target_layer = 0;
  int64_t max_target_layer = -1;
  bool has_canonical_target_layers = false;
  int text_hidden_size = 0;
  uint64_t total_bytes = 0;
  int num_shards = 1;
  int digit_width = 5;
  std::vector<fs::path> shard_paths;
  bool is_split = false;
  bool is_fitq = false;
  bool is_fitq2 = false;
  bool has_embedded_vision = false;
};

std::string normalize_family_token(std::string_view arch, std::string_view name_or_stem) {
  auto check = [](const std::string& s) -> std::string {
    if (s.find("muse_glimmer") != std::string::npos || s.find("muse-glimmer") != std::string::npos ||
        s.find("muse_") != std::string::npos || s.find("muse-") != std::string::npos || s == "muse") {
      return "muse_glimmer";
    }
    if (s.find("gemma4") != std::string::npos || s.find("gemma-4") != std::string::npos ||
        s.find("gemma_4") != std::string::npos) {
      return "gemma4";
    }
    if (s.find("gemma3") != std::string::npos || s.find("gemma-3") != std::string::npos) return "gemma3";
    if (s.find("gemma2") != std::string::npos || s.find("gemma-2") != std::string::npos) return "gemma2";
    if (s.find("qwen4") != std::string::npos || s.find("qwen-4") != std::string::npos) return "qwen4";
    if (s.find("qwen3") != std::string::npos || s.find("qwen-3") != std::string::npos) return "qwen3";
    if (s.find("qwen2") != std::string::npos || s.find("qwen-2") != std::string::npos) return "qwen2";
    if (s.find("qwen") != std::string::npos) return "qwen";
    if (s.find("llama") != std::string::npos) return "llama";
    if (s.find("mistral") != std::string::npos || s.find("ministral") != std::string::npos ||
        s.find("devstral") != std::string::npos || s.find("codestral") != std::string::npos) {
      return "mistral";
    }
    if (s.find("phi") != std::string::npos) return "phi";
    if (s.find("exaone") != std::string::npos) return "exaone";
    return {};
  };
  const std::string al = to_lower_ascii(arch);
  if (auto f = check(al); !f.empty()) return f;
  const std::string nl = to_lower_ascii(name_or_stem);
  return check(nl);
}

void populate_compat_metadata(ScannedEntry& e) {
  std::string gen_name;
  if (!e.is_fitq) {
    try {
      const auto sh = vx::gguf::read_shard(e.path, 0);
      auto find_kv = [&](std::string_view k) -> const vx::gguf::Value* {
        for (const auto& [kk, vv] : sh.kv) {
          if (kk == k) return &vv;
        }
        return nullptr;
      };
      auto kv_int = [&](std::string_view k) -> int {
        const auto* v = find_kv(k);
        return (v && v->is_int()) ? static_cast<int>(v->as_int()) : 0;
      };
      if (const auto* nv = find_kv("general.name"); nv && nv->type == vx::gguf::ValueType::STRING) {
        gen_name = nv->s;
      }
      if (e.role == GgufRole::MainModel && !e.arch.empty()) {
        e.n_embd = kv_int(e.arch + ".embedding_length");
        e.n_layer = kv_int(e.arch + ".block_count");
      } else if (e.role == GgufRole::DFlashDrafter) {
        e.n_embd = kv_int("dflash.embedding_length");
        // Community drafters may use target_layers. Prefer nonempty canonical IDs.
        const auto* tids = find_kv("dflash.target_layer_ids");
        e.has_canonical_target_layers = tids && !tids->ints.empty();
        if (!e.has_canonical_target_layers) tids = find_kv("dflash.target_layers");
        if (tids && !tids->ints.empty()) {
          const auto bounds = std::minmax_element(tids->ints.begin(), tids->ints.end());
          e.min_target_layer = *bounds.first;
          e.max_target_layer = *bounds.second;
        }
      } else if (e.role == GgufRole::VisionMmproj) {
        const std::string al = to_lower_ascii(e.arch);
        if (!e.arch.empty()) {
          e.text_hidden_size = kv_int(e.arch + ".text_hidden_size");
        }
        if (e.text_hidden_size <= 0) e.text_hidden_size = kv_int("clip.vision.projection_dim");
        if (e.text_hidden_size <= 0) {
          if (al == "gemma4_vision") e.text_hidden_size = 5376;
          else if (al == "muse_glimmer_vision") e.text_hidden_size = 6656;
        }
      }
    } catch (const std::exception&) {
    }
  }
  e.norm_family = normalize_family_token(e.arch, gen_name + " " + e.base_name);
}

std::vector<ScannedEntry> scan_entries_from_paths(const std::vector<fs::path>& paths) {
  std::vector<ScannedEntry> out;
  std::error_code ec;

  struct SplitGroup {
    fs::path shard1_path;
    uint64_t total_bytes = 0;
    std::map<int, fs::path> shard_paths;
    bool inconsistent = false;
  };
  // Key split groups by `(parent_dir, base_stem, shard_total, digit_width)` so coexisting V1 (e.g. 2 shards),
  // V2 (e.g. 3 shards), different shard digit widths (4/5/6), and quant subdirectories remain independent!
  std::map<std::tuple<std::string, std::string, int, int>, SplitGroup> split_groups;
  std::vector<fs::path> single_files;

  for (const auto& p : paths) {
    if (!fs::is_regular_file(p, ec)) continue;
    const std::string fn = vx::platform::path_to_utf8(p.filename());
    const std::string low = to_lower_ascii(fn);
    if (low.ends_with(".fitq")) {
      single_files.push_back(p);
      continue;
    }
    if (low.ends_with(".vxd")) {
      single_files.push_back(p);
      continue;
    }
    if (low.size() < 6 || !low.ends_with(".gguf")) continue;
    const SplitNameInfo si = parse_split_gguf_name(fn);
    const uint64_t fsz = fs::file_size(p, ec);
    if (si.is_split) {
      const std::string pdir = vx::platform::path_to_utf8(p.parent_path());
      auto& g = split_groups[{pdir, si.base_stem, si.shard_total, si.digit_width}];
      if (si.shard_no < 1 || si.shard_no > si.shard_total || si.shard_total < 1) {
        g.inconsistent = true;
      } else {
        auto [it, inserted] = g.shard_paths.emplace(si.shard_no, p);
        (void)it;
        if (!inserted) {
          g.inconsistent = true;  // Duplicate shard index in split group!
        }
      }
      g.total_bytes += ec ? 0ull : fsz;
      if (si.shard_no == 1) g.shard1_path = p;
    } else {
      single_files.push_back(p);
    }
  }

  std::sort(single_files.begin(), single_files.end());
  for (const auto& p : single_files) {
    const std::string fn = vx::platform::path_to_utf8(p.filename());
    const std::string low = to_lower_ascii(fn);
    ScannedEntry e;
    e.path = p;
    e.base_name = vx::platform::path_to_utf8(p.stem());
    const uint64_t fsz = fs::file_size(p, ec);
    e.total_bytes = ec ? 0ull : fsz;
    e.num_shards = 1;
    e.is_split = false;
    if (low.ends_with(".fitq")) {
      e.is_fitq = true;
      e.role = GgufRole::Unknown;
      e.quant_hint = infer_quant_hint_from_name(low);
      // Inspect FITQ 1.0 metadata + records and reject MoE checkpoints from Dense main-model discovery.
      auto json_has_moe = [](const std::string& js) -> bool {
        if (js.empty()) return false;
        auto skip_cv = [&](size_t pos) -> size_t {
          while (pos < js.size() && std::isspace(static_cast<unsigned char>(js[pos]))) ++pos;
          if (pos >= js.size() || js[pos] != ':') return std::string::npos;
          ++pos;
          while (pos < js.size() && std::isspace(static_cast<unsigned char>(js[pos]))) ++pos;
          return (pos < js.size()) ? pos : std::string::npos;
        };
        for (const char* bk : {"\"moe\"", "\"enable_moe_block\""}) {
          const size_t klen = std::strlen(bk);
          size_t pos = 0;
          while ((pos = js.find(bk, pos)) != std::string::npos) {
            const size_t vp = skip_cv(pos + klen);
            if (vp != std::string::npos) {
              if (js.compare(vp, 4, "true") == 0) return true;
              if (std::isdigit(static_cast<unsigned char>(js[vp])) &&
                  std::strtol(js.c_str() + vp, nullptr, 10) != 0) {
                return true;
              }
            }
            pos += klen;
          }
        }
        for (const char* ek : {"\"num_local_experts\"", "\"num_experts\"", "\"n_routed_experts\""}) {
          const size_t klen = std::strlen(ek);
          size_t pos = 0;
          while ((pos = js.find(ek, pos)) != std::string::npos) {
            const size_t vp = skip_cv(pos + klen);
            if (vp != std::string::npos && std::isdigit(static_cast<unsigned char>(js[vp]))) {
              if (std::strtol(js.c_str() + vp, nullptr, 10) > 1) return true;
            }
            pos += klen;
          }
        }
        return false;
      };
      try {
        const auto ff = vx::fitq::FitqFile::open(p);
        std::string cfg_json;
        {
          const fs::path cfg_p = ff.folder() / "config.json";
          std::ifstream fin(cfg_p, std::ios::binary);
          if (fin) {
            std::ostringstream ss;
            ss << fin.rdbuf();
            cfg_json = ss.str();
          }
        }
        bool is_moe = json_has_moe(ff.meta_model_json()) || json_has_moe(cfg_json);
        if (!is_moe) {
          std::string mt = to_lower_ascii(ff.model_type());
          if (mt.find("moe") != std::string::npos || mt.find("deepseek") != std::string::npos ||
              mt.find("qwen4") != std::string::npos || mt.find("nemochonk") != std::string::npos ||
              mt.find("mistral5") != std::string::npos || mt.find("hy_v4") != std::string::npos ||
              mt.find("hy4") != std::string::npos) {
            is_moe = true;
          }
        }
        if (!is_moe) {
          const std::string& exp_key = ff.names().experts;
          for (const auto& rec : ff.records()) {
            const bool matches_named_experts =
                !exp_key.empty() &&
                (rec.name.find("." + exp_key + ".") != std::string::npos ||
                 rec.name.find("." + exp_key + "_") != std::string::npos ||
                 rec.name.rfind(exp_key + ".", 0) == 0);
            if (rec.role == "experts" || matches_named_experts ||
                rec.name.find(".experts.") != std::string::npos ||
                rec.name.find("experts.") != std::string::npos ||
                rec.name.find(".router.") != std::string::npos ||
                rec.name.find("ffn_gate_exps") != std::string::npos ||
                rec.name.find("ffn_up_exps") != std::string::npos ||
                rec.name.find("ffn_down_exps") != std::string::npos ||
                rec.name.find("ffn_gate_up_exps") != std::string::npos ||
                rec.name.find("block_sparse_moe") != std::string::npos ||
                rec.name.find(".moe.") != std::string::npos) {
              is_moe = true;
              break;
            }
          }
        }
        if (!is_moe) {
          e.role = GgufRole::MainModel;
          if (!ff.model_type().empty()) e.arch = ff.model_type();
        }
      } catch (const std::exception&) {
        // Fallback for synthetic/placeholder .fitq test stubs (matching classify_gguf_role),
        // unless a sibling config.json explicitly marks this directory as MoE.
        bool cfg_moe = false;
        std::ifstream fin(p.parent_path() / "config.json", std::ios::binary);
        if (fin) {
          std::ostringstream ss;
          ss << fin.rdbuf();
          cfg_moe = json_has_moe(ss.str());
        }
        e.role = cfg_moe ? GgufRole::Unknown : GgufRole::MainModel;
      }
    } else if (low.ends_with(".vxd")) {
      e.role = GgufRole::DFlashDrafter;
      e.quant_hint = "VXD";
    } else {
      e.role = classify_gguf_role(p, &e.arch, &e.quant_hint);
    }
    populate_compat_metadata(e);
    out.push_back(std::move(e));
  }

  for (const auto& [key, g] : split_groups) {
    const auto& [pdir, stem, shard_total, digit_width] = key;
    (void)pdir;
    // Reject incomplete or duplicate-shard split GGUF groups (must have exact 1-per-index shards `1..shard_total`!).
    if (g.inconsistent || shard_total < 1 || g.shard1_path.empty()) continue;
    if (static_cast<int>(g.shard_paths.size()) != shard_total ||
        g.shard_paths.begin()->first != 1 || g.shard_paths.rbegin()->first != shard_total) {
      continue;
    }
    ScannedEntry e;
    e.path = g.shard1_path;
    e.base_name = stem;
    e.total_bytes = g.total_bytes;
    e.num_shards = shard_total;
    e.digit_width = digit_width;
    e.shard_paths.reserve(static_cast<size_t>(shard_total));
    for (const auto& [sidx, sp] : g.shard_paths) {
      (void)sidx;
      e.shard_paths.push_back(sp);
    }
    e.is_split = true;
    e.is_fitq = false;
    e.role = classify_gguf_role(g.shard1_path, &e.arch, &e.quant_hint);
    populate_compat_metadata(e);
    out.push_back(std::move(e));
  }
  return out;
}

bool json_extract_int_simple(const std::string& json, const char* key, int& out_val) {
  const std::string pat = std::string("\"") + key + "\"";
  const size_t kp = json.find(pat);
  if (kp == std::string::npos) return false;
  size_t p = json.find(':', kp + pat.size());
  if (p == std::string::npos) return false;
  ++p;
  while (p < json.size() && std::isspace(static_cast<unsigned char>(json[p]))) ++p;
  if (p >= json.size() || (!std::isdigit(static_cast<unsigned char>(json[p])) && json[p] != '-')) return false;
  char* end = nullptr;
  const long v = std::strtol(json.c_str() + p, &end, 10);
  if (end == json.c_str() + p) return false;
  out_val = static_cast<int>(v);
  return true;
}

bool json_extract_int_array_simple(const std::string& json, const char* key, std::vector<int64_t>& out_vals) {
  out_vals.clear();
  const std::string pat = std::string("\"") + key + "\"";
  const size_t kp = json.find(pat);
  if (kp == std::string::npos) return false;
  size_t lb = json.find('[', kp + pat.size());
  if (lb == std::string::npos) return false;
  size_t rb = json.find(']', lb + 1);
  if (rb == std::string::npos) return false;
  size_t p = lb + 1;
  while (p < rb) {
    while (p < rb && !std::isdigit(static_cast<unsigned char>(json[p])) && json[p] != '-') ++p;
    if (p >= rb) break;
    char* end = nullptr;
    const long long v = std::strtoll(json.c_str() + p, &end, 10);
    if (end == json.c_str() + p) break;
    out_vals.push_back(static_cast<int64_t>(v));
    p = static_cast<size_t>(end - json.c_str());
  }
  return !out_vals.empty();
}

ScannedEntry make_fitq2_scanned_entry(const fs::path& dir) {
  ScannedEntry e{};
  std::error_code ec;
  const fs::path clean = dir.has_filename() ? dir : dir.parent_path();
  e.path = clean;
  e.base_name = vx::platform::path_to_utf8(clean.filename());
  if (e.base_name.empty() || e.base_name == "." || e.base_name == "..") e.base_name = "fitq2_model";
  e.is_fitq = true;
  e.is_fitq2 = true;
  e.quant_hint = "FITQ-2.0";
  e.role = GgufRole::Unknown;

  // Sum safetensors shard sizes inside the FITQ 2.0 directory.
  int n_shards = 0;
  uint64_t tot = 0;
  for (const auto& ent : fs::directory_iterator(dir, ec)) {
    std::error_code iec;
    if (!ent.is_regular_file(iec)) continue;
    const std::string low = to_lower_ascii(vx::platform::path_to_utf8(ent.path().filename()));
    if (low.ends_with(".safetensors")) {
      const uint64_t fsz = fs::file_size(ent.path(), iec);
      if (!iec) tot += fsz;
      e.shard_paths.push_back(ent.path());
      ++n_shards;
    }
  }
  std::sort(e.shard_paths.begin(), e.shard_paths.end());
  e.total_bytes = tot;
  e.num_shards = std::max(1, n_shards);

  try {
    const auto fm = vx::fitq2::Fitq2Model::open(dir);
    e.arch = fm.model_type();
    const std::string& mjson = fm.meta_model_json();
    const std::string& djson = fm.meta_drafter_json();
    std::string cfg_json;
    {
      const fs::path cfg_p = dir / "config.json";
      std::ifstream fin(cfg_p, std::ios::binary);
      if (fin) {
        std::ostringstream ss;
        ss << fin.rdbuf();
        cfg_json = ss.str();
      }
    }
    const std::string& meta_src = !cfg_json.empty() ? cfg_json : mjson;

    if (axd::fitq::is_fitq2_drafter_path(dir)) {
      e.role = GgufRole::DFlashDrafter;
      int hs = 0;
      if (json_extract_int_simple(djson, "hidden_size", hs) || json_extract_int_simple(meta_src, "hidden_size", hs)) {
        e.n_embd = hs;
      }
      std::vector<int64_t> tids;
      if (json_extract_int_array_simple(djson, "target_layer_ids", tids) ||
          json_extract_int_array_simple(meta_src, "target_layer_ids", tids)) {
        e.has_canonical_target_layers = true;
        const auto bounds = std::minmax_element(tids.begin(), tids.end());
        e.min_target_layer = *bounds.first;
        e.max_target_layer = *bounds.second;
      }
      e.norm_family = normalize_family_token(e.arch, e.base_name);
      return e;
    }

    // Reject MoE FITQ 2.0 checkpoints from Dense discovery.
    int n_exp = 0;
    if ((json_extract_int_simple(meta_src, "num_local_experts", n_exp) && n_exp > 1) ||
        (json_extract_int_simple(meta_src, "num_experts", n_exp) && n_exp > 1) ||
        (json_extract_int_simple(meta_src, "n_routed_experts", n_exp) && n_exp > 1)) {
      return e;
    }
    for (const auto& t : fm.records()) {
      if (t.name.find(".experts.") != std::string::npos ||
          t.name.find("block_sparse_moe") != std::string::npos ||
          t.name.find(".moe.") != std::string::npos) {
        return e;
      }
    }

    e.role = GgufRole::MainModel;
    (void)json_extract_int_simple(meta_src, "hidden_size", e.n_embd);
    (void)json_extract_int_simple(meta_src, "num_hidden_layers", e.n_layer);
    e.has_embedded_vision = axd::fitq::is_fitq2_vision_path(dir);
    e.norm_family = normalize_family_token(e.arch, e.base_name);
  } catch (const std::exception&) {
    e.role = GgufRole::Unknown;
  }
  return e;
}

std::vector<ScannedEntry> scan_entries_in_dir(const fs::path& dir, bool include_subdirs = false) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return {};
  std::vector<fs::path> paths;
  std::vector<fs::path> fitq2_dirs;
  if (vx::fitq2::is_fitq2_dir(dir)) {
    fitq2_dirs.push_back(dir);
  }
  std::vector<std::pair<fs::path, int>> stack;
  stack.emplace_back(dir, 0);
  while (!stack.empty()) {
    const auto [cur_dir, depth] = std::move(stack.back());
    stack.pop_back();
    std::error_code dec;
    for (const auto& ent : fs::directory_iterator(cur_dir, dec)) {
      std::error_code iec;
      if (ent.is_regular_file(iec)) {
        paths.push_back(ent.path());
      } else if (ent.is_directory(iec) && !ent.is_symlink(iec)) {
        const std::string dname = vx::platform::path_to_utf8(ent.path().filename());
        if (dname.empty() || dname.front() == '.') continue;
        if (vx::fitq2::is_fitq2_dir(ent.path())) {
          if (include_subdirs || depth == 0) fitq2_dirs.push_back(ent.path());
        } else if (include_subdirs && depth < 8) {
          stack.emplace_back(ent.path(), depth + 1);
        }
      }
    }
  }
  auto out = scan_entries_from_paths(paths);
  std::sort(fitq2_dirs.begin(), fitq2_dirs.end());
  for (const auto& fdir : fitq2_dirs) {
    ScannedEntry fe = make_fitq2_scanned_entry(fdir);
    if (fe.role != GgufRole::Unknown) out.push_back(std::move(fe));
  }
  return out;
}

bool dir_has_mixed_main_models(const std::vector<ScannedEntry>& entries) {
  std::set<std::string> families;
  std::set<int> embds;
  for (const auto& e : entries) {
    if (e.role != GgufRole::MainModel) continue;
    if (!e.norm_family.empty()) families.insert(e.norm_family);
    if (e.n_embd > 0) embds.insert(e.n_embd);
  }
  return families.size() > 1 || embds.size() > 1;
}

bool is_companion_compatible(const ScannedEntry& comp,
                             const ScannedEntry& main_e,
                             bool mixed_dir,
                             int* out_affinity_score = nullptr) {
  int score = 0;
  if (!comp.norm_family.empty() && !main_e.norm_family.empty()) {
    if (comp.norm_family != main_e.norm_family) return false;
    score += 50;
  }
  if (comp.role == GgufRole::VisionMmproj) {
    // CUDAXceed Dense VisionEncoder strictly supports `general.architecture == "muse_glimmer_vision"`.
    // Reject unsupported vision projectors (e.g., generic `clip`, `gemma4_vision`, or unreadable files)
    // so auto-discovery never attaches an incompatible mmproj that would crash startup!
    if (to_lower_ascii(comp.arch) != "muse_glimmer_vision") {
      return false;
    }
    if (!main_e.norm_family.empty() && main_e.norm_family != "muse_glimmer") {
      return false;
    }
    if (comp.text_hidden_size > 0 && main_e.n_embd > 0) {
      if (comp.text_hidden_size != main_e.n_embd) return false;
      score += 100;
    }
  } else if (comp.role == GgufRole::DFlashDrafter) {
    if (comp.min_target_layer < 0) return false;
    if (comp.n_embd > 0 && main_e.n_embd > 0) {
      if (comp.n_embd != main_e.n_embd) return false;
      score += 100;
    }
    if (comp.max_target_layer >= 0 && main_e.n_layer > 0) {
      if (comp.max_target_layer >= main_e.n_layer) return false;
      // Validate either spelling, but preserve the existing ranking for loaders
      // that require the canonical target_layer_ids field.
      if (comp.has_canonical_target_layers) score += 20;
    }
  }
  if (mixed_dir && score == 0) return false;
  if (out_affinity_score) *out_affinity_score = score;
  return true;
}

const ScannedEntry* pick_best_drafter(const std::vector<ScannedEntry>& entries, const ScannedEntry& main_e) {
  const bool mixed_dir = dir_has_mixed_main_models(entries);
  std::vector<std::pair<const ScannedEntry*, int>> cands;
  for (const auto& e : entries) {
    if (e.role != GgufRole::DFlashDrafter || e.path == main_e.path) continue;
    int aff = 0;
    if (is_companion_compatible(e, main_e, mixed_dir, &aff)) {
      cands.emplace_back(&e, aff);
    }
  }
  if (cands.empty()) return nullptr;
  if (cands.size() == 1) return cands[0].first;
  std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
    if (a.second != b.second) return a.second > b.second;
    if (a.first->total_bytes != b.first->total_bytes) return a.first->total_bytes < b.first->total_bytes;
    return a.first->path < b.first->path;
  });
  return cands[0].first;
}

const ScannedEntry* pick_best_vision(const std::vector<ScannedEntry>& entries, const ScannedEntry& main_e) {
  const bool mixed_dir = dir_has_mixed_main_models(entries);
  const ScannedEntry* best = nullptr;
  int best_aff = -1;
  for (const auto& e : entries) {
    if (e.role != GgufRole::VisionMmproj || e.path == main_e.path) continue;
    int aff = 0;
    if (!is_companion_compatible(e, main_e, mixed_dir, &aff)) continue;
    if (!best || aff > best_aff) {
      best = &e;
      best_aff = aff;
      continue;
    }
    if (aff == best_aff) {
      const std::string lb = to_lower_ascii(best->base_name);
      const std::string lc = to_lower_ascii(e.base_name);
      if (lc.find("f16") != std::string::npos && lb.find("f16") == std::string::npos) {
        best = &e;
      }
    }
  }
  return best;
}

// Strip ONLY trailing empty filename components from trailing `/` or `\` while preserving
// filesystem roots (`/` or `C:\`) — NEVER collapses `..` lexically before OS symlink resolution!
fs::path strip_trailing_separators(const fs::path& p) {
  fs::path out = p;
  while (!out.has_filename() && out.has_parent_path() && out.parent_path() != out) {
    out = out.parent_path();
  }
  return out;
}

std::string normalize_slashes(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    if (c == '\\') c = '/';
  }
  return out;
}

std::string dir_label_for_model_id(const fs::path& dir) {
  const fs::path clean = strip_trailing_separators(dir);
  const std::string fn = vx::platform::path_to_utf8(clean.filename());
  if (fn.empty() || fn == "." || fn == "..") return {};
  return fn;
}

// Forward-slash relative parent directory under `canon_root` ("" when `dir == canon_root`).
std::string relative_dir_label(const fs::path& dir, const fs::path& canon_root) {
  const fs::path d = strip_trailing_separators(dir);
  const fs::path r = strip_trailing_separators(canon_root);
  if (d.empty() || r.empty()) return {};
  std::error_code ec;
  if (d == r || (fs::equivalent(d, r, ec) && !ec)) return {};
  ec.clear();
  fs::path rel = fs::relative(d, r, ec);
  if (ec || rel.empty()) {
    const fs::path dc = fs::weakly_canonical(d, ec);
    ec.clear();
    const fs::path rc = fs::weakly_canonical(r, ec);
    if (!ec) rel = fs::relative(dc, rc, ec);
  }
  if (ec || rel.empty()) return {};
  std::string out;
  for (const auto& part : rel) {
    const std::string s = vx::platform::path_to_utf8(part);
    if (s.empty() || s == ".") continue;
    if (s == "..") return {};
    if (!out.empty()) out.push_back('/');
    out += s;
  }
  return out;
}

std::string first_path_segment(std::string_view rel) {
  const size_t sl = rel.find('/');
  return (sl == std::string_view::npos) ? std::string(rel) : std::string(rel.substr(0, sl));
}

const ScannedEntry* pick_best_main_model(const std::vector<ScannedEntry>& entries,
                                         std::string_view preferred_filter,
                                         const fs::path& base_dir = {}) {
  std::vector<const ScannedEntry*> mains;
  for (const auto& e : entries) {
    if (e.role == GgufRole::MainModel) mains.push_back(&e);
  }
  if (mains.empty()) return nullptr;

  if (!preferred_filter.empty()) {
    std::string norm_filter = normalize_slashes(trim_ws(preferred_filter));
    while (norm_filter.starts_with("./")) norm_filter.erase(0, 2);
    while (!norm_filter.empty() && norm_filter.front() == '/') norm_filter.erase(0, 1);

    const SplitNameInfo fsi = parse_split_gguf_name(norm_filter);
    std::vector<const ScannedEntry*> matched;
    if (fsi.is_split) {
      const std::string stem_low = to_lower_ascii(fsi.base_stem);
      const bool filter_has_dir = (stem_low.find('/') != std::string::npos);
      for (const auto* e : mains) {
        if (!e->is_split || e->num_shards != fsi.shard_total || e->digit_width != fsi.digit_width) continue;
        if (filter_has_dir) {
          const std::string rel_dir = base_dir.empty() ? std::string() : relative_dir_label(e->path.parent_path(), base_dir);
          if (!rel_dir.empty()) {
            const std::string rel_stem_low = to_lower_ascii(rel_dir + "/" + e->base_name);
            if (rel_stem_low == stem_low) matched.push_back(e);
          } else {
            const std::string pdir = normalize_slashes(vx::platform::path_to_utf8(strip_trailing_separators(e->path.parent_path())));
            const std::string full_stem_low = to_lower_ascii(pdir + "/" + e->base_name);
            if (full_stem_low == stem_low || full_stem_low.ends_with("/" + stem_low)) {
              matched.push_back(e);
            }
          }
        } else if (to_lower_ascii(e->base_name) == stem_low) {
          matched.push_back(e);
        }
      }
    } else {
      const std::string fl = to_lower_ascii(norm_filter);
      for (const auto* e : mains) {
        const std::string fn_low = to_lower_ascii(vx::platform::path_to_utf8(e->path.filename()));
        const std::string rel_dir = base_dir.empty() ? std::string() : relative_dir_label(e->path.parent_path(), base_dir);
        const std::string rel_file_low = rel_dir.empty() ? fn_low : to_lower_ascii(rel_dir + "/" + vx::platform::path_to_utf8(e->path.filename()));
        const std::string rel_stem_low = rel_dir.empty() ? to_lower_ascii(e->base_name) : to_lower_ascii(rel_dir + "/" + e->base_name);
        if (rel_file_low == fl || rel_stem_low == fl || to_lower_ascii(e->base_name) == fl || fn_low == fl) {
          matched.push_back(e);
        }
      }
      if (matched.empty()) {
        for (const auto* e : mains) {
          const std::string fn_low = to_lower_ascii(vx::platform::path_to_utf8(e->path.filename()));
          const std::string rel_dir = base_dir.empty() ? std::string() : relative_dir_label(e->path.parent_path(), base_dir);
          const std::string rel_file_low = rel_dir.empty() ? fn_low : to_lower_ascii(rel_dir + "/" + vx::platform::path_to_utf8(e->path.filename()));
          const std::string full_low = to_lower_ascii(normalize_slashes(vx::platform::path_to_utf8(e->path)));
          if (rel_file_low.find(fl) != std::string::npos ||
              to_lower_ascii(e->base_name).find(fl) != std::string::npos ||
              fn_low.find(fl) != std::string::npos ||
              full_low.find(fl) != std::string::npos) {
            matched.push_back(e);
          }
        }
      }
    }
    if (matched.empty()) return nullptr;  // Never silently pick an unrelated model when explicit filter given!
    mains = std::move(matched);
  }
  if (mains.size() == 1) return mains[0];
  std::sort(mains.begin(), mains.end(), [](const ScannedEntry* a, const ScannedEntry* b) {
    if (a->total_bytes != b->total_bytes) return a->total_bytes > b->total_bytes;
    return a->path < b->path;
  });
  return mains[0];
}

fs::path resolve_existing_dir_canonical(const fs::path& raw, bool fail_on_error, std::string_view op_label) {
  std::error_code ec;
  if (!fs::is_directory(raw, ec)) return {};
  const fs::path canon = fs::canonical(raw, ec);
  if (ec || canon.empty()) {
    if (fail_on_error) {
      vx::fail("{}: cannot resolve canonical directory '{}': {}",
               op_label, vx::platform::path_to_utf8(raw), ec.message());
    }
    return strip_trailing_separators(raw);
  }
  return strip_trailing_separators(canon);
}

bool is_direct_child_of_canonical_root(const fs::path& child, const fs::path& canon_root) {
  const fs::path c = strip_trailing_separators(child);
  const fs::path r = strip_trailing_separators(canon_root);
  if (c.empty() || r.empty()) return false;
  std::error_code ec;
  if (fs::equivalent(c, r, ec) && !ec) return false;
  if (!c.has_parent_path()) return false;
  ec.clear();
  if (fs::equivalent(c.parent_path(), r, ec) && !ec) return true;
  return c.parent_path() == r;
}

bool is_symlink_or_reparse_point(const fs::path& p) {
  std::error_code ec;
  const fs::file_status st = fs::symlink_status(p, ec);
  if (ec) return true;  // Fail closed when status cannot be inspected
  if (fs::is_symlink(st)) return true;
#if defined(_WIN32)
  const DWORD attr = GetFileAttributesW(p.c_str());
  if (attr == INVALID_FILE_ATTRIBUTES) return true;
  if ((attr & FILE_ATTRIBUTE_REPARSE_POINT) != 0) return true;
#endif
  return false;
}

bool canonical_has_prefix(const fs::path& cand_canon, const fs::path& root_canon, bool strict_child) {
  const fs::path c = strip_trailing_separators(cand_canon);
  const fs::path r = strip_trailing_separators(root_canon);
  if (c.empty() || r.empty()) return false;
  std::error_code ec;
  if (fs::equivalent(c, r, ec) && !ec) return !strict_child;
  fs::path cur = c;
  for (int depth = 0; depth < 256 && cur.has_parent_path() && cur.parent_path() != cur; ++depth) {
    cur = cur.parent_path();
    ec.clear();
    if ((fs::equivalent(cur, r, ec) && !ec) || cur == r) return true;
  }
  return false;
}

// Strict symlink/junction containment guard:
// 1) Inspects `symlink_status` (+ Win32 FILE_ATTRIBUTE_REPARSE_POINT) on EVERY directory component
//    from `target.parent_path()` up to `canon_root`, rejecting any symlink/junction.
// 2) Canonicalizes `target.parent_path()` and verifies it is equal to or strictly inside `canon_root`.
// 3) Rejects `target` itself if it is a symlink/junction (or if its canonical location escapes `canon_root`).
bool is_safe_delete_target(const fs::path& raw_target, const fs::path& canon_root, bool expect_dir) {
  const fs::path target = strip_trailing_separators(raw_target);
  const fs::path root = strip_trailing_separators(canon_root);
  if (target.empty() || root.empty() || !target.has_parent_path()) return false;

  std::error_code ec;
  if (fs::equivalent(target, root, ec) && !ec) return false;  // Never delete cache root itself

  // Walk every ancestor directory component from target.parent_path() up to canon_root.
  fs::path cur = strip_trailing_separators(target.parent_path());
  bool reached_root = false;
  for (int depth = 0; depth < 256; ++depth) {
    ec.clear();
    if (fs::equivalent(cur, root, ec) && !ec) {
      reached_root = true;
      break;
    }
    if (is_symlink_or_reparse_point(cur)) return false;
    if (!cur.has_parent_path() || cur.parent_path() == cur) break;
    cur = strip_trailing_separators(cur.parent_path());
  }
  if (!reached_root) return false;

  ec.clear();
  const fs::path canon_parent = fs::canonical(target.parent_path(), ec);
  if (ec || !canonical_has_prefix(canon_parent, root, /*strict_child=*/false)) return false;

  ec.clear();
  const fs::file_status tst = fs::symlink_status(target, ec);
  if (ec) return false;
  if (!fs::exists(tst)) return false;
  if (is_symlink_or_reparse_point(target)) return false;
  if (expect_dir && !fs::is_directory(tst)) return false;
  if (!expect_dir && !fs::is_regular_file(tst)) return false;

  ec.clear();
  const fs::path canon_target = fs::canonical(target, ec);
  if (ec || !canonical_has_prefix(canon_target, root, /*strict_child=*/true)) return false;
  return true;
}

bool collect_dir_tree_strict(const fs::path& raw_dir,
                             const fs::path& canon_root,
                             std::vector<fs::path>& files_out,
                             std::vector<fs::path>& dirs_postorder_out,
                             std::string& err_out) {
  const fs::path dir = strip_trailing_separators(raw_dir);
  if (!is_safe_delete_target(dir, canon_root, /*expect_dir=*/true)) {
    err_out = "refusing to delete symlink/junction or path outside cache directory: '" +
              vx::platform::path_to_utf8(dir) + "'";
    return false;
  }
  std::error_code ec;
  std::vector<fs::path> children;
  for (const auto& ent : fs::directory_iterator(dir, ec)) {
    children.push_back(dir / ent.path().filename());
  }
  if (ec) {
    err_out = "failed enumerating directory '" + vx::platform::path_to_utf8(dir) + "': " + ec.message();
    return false;
  }
  for (const auto& ch : children) {
    if (is_symlink_or_reparse_point(ch)) {
      err_out = "refusing to delete symlink/junction inside cache directory: '" +
                vx::platform::path_to_utf8(ch) + "'";
      return false;
    }
    const fs::file_status st = fs::symlink_status(ch, ec);
    if (ec) {
      err_out = "cannot inspect '" + vx::platform::path_to_utf8(ch) + "': " + ec.message();
      return false;
    }
    if (fs::is_directory(st)) {
      if (!collect_dir_tree_strict(ch, canon_root, files_out, dirs_postorder_out, err_out)) return false;
    } else if (fs::is_regular_file(st)) {
      if (!is_safe_delete_target(ch, canon_root, /*expect_dir=*/false)) {
        err_out = "refusing to delete file outside cache directory: '" + vx::platform::path_to_utf8(ch) + "'";
        return false;
      }
      files_out.push_back(ch);
    } else {
      err_out = "refusing to delete non-regular entry '" + vx::platform::path_to_utf8(ch) + "'";
      return false;
    }
  }
  dirs_postorder_out.push_back(dir);
  return true;
}

bool remove_dir_tree_strict(const fs::path& raw_dir, const fs::path& canon_root, std::string& err_out) {
  std::vector<fs::path> files;
  std::vector<fs::path> dirs_postorder;
  if (!collect_dir_tree_strict(raw_dir, canon_root, files, dirs_postorder, err_out)) return false;
  std::error_code ec;
  for (const auto& f : files) {
    if (!is_safe_delete_target(f, canon_root, /*expect_dir=*/false)) {
      err_out = "refusing to delete file outside cache directory: '" + vx::platform::path_to_utf8(f) + "'";
      return false;
    }
    if (!fs::remove(f, ec) || ec) {
      err_out = "failed removing '" + vx::platform::path_to_utf8(f) + "': " + ec.message();
      return false;
    }
  }
  for (const auto& d : dirs_postorder) {
    if (!is_safe_delete_target(d, canon_root, /*expect_dir=*/true)) {
      err_out = "refusing to delete directory outside cache directory: '" + vx::platform::path_to_utf8(d) + "'";
      return false;
    }
    if (!fs::remove(d, ec) || ec) {
      err_out = "failed removing directory '" + vx::platform::path_to_utf8(d) + "': " + ec.message();
      return false;
    }
  }
  return true;
}

bool dir_has_duplicate_split_group(const fs::path& dir, std::string_view base_stem, int shard_total, int digit_width = 0) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return false;
  std::set<int> seen;
  for (const auto& ent : fs::directory_iterator(dir, ec)) {
    if (!ent.is_regular_file(ec)) continue;
    const SplitNameInfo si = parse_split_gguf_name(vx::platform::path_to_utf8(ent.path().filename()));
    if (!si.is_split || si.base_stem != base_stem || si.shard_total != shard_total) continue;
    if (digit_width > 0 && si.digit_width != digit_width) continue;
    if (si.shard_no < 1 || si.shard_no > si.shard_total || !seen.insert(si.shard_no).second) return true;
  }
  return false;
}

bool dir_has_duplicate_split_matching_query(const fs::path& dir, const fs::path& canon_root, std::string_view q) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return false;
  const bool in_subdir = is_direct_child_of_canonical_root(dir, canon_root);
  const std::string dir_lbl = in_subdir ? dir_label_for_model_id(dir) : std::string();
  const std::string q_low = to_lower_ascii(q);

  struct G {
    std::set<int> seen;
    bool dup = false;
    std::string shard1_stem;
  };
  std::map<std::pair<std::string, int>, G> groups;
  for (const auto& ent : fs::directory_iterator(dir, ec)) {
    if (!ent.is_regular_file(ec)) continue;
    const SplitNameInfo si = parse_split_gguf_name(vx::platform::path_to_utf8(ent.path().filename()));
    if (!si.is_split) continue;
    auto& g = groups[{si.base_stem, si.shard_total}];
    if (si.shard_no == 1 && g.shard1_stem.empty()) g.shard1_stem = vx::platform::path_to_utf8(ent.path().stem());
    if (si.shard_no < 1 || si.shard_no > si.shard_total || !g.seen.insert(si.shard_no).second) g.dup = true;
  }
  for (const auto& [key, g] : groups) {
    if (!g.dup) continue;
    const std::string& stem = key.first;
    std::vector<std::string> ids = {stem};
    if (!g.shard1_stem.empty()) ids.push_back(g.shard1_stem);
    if (!dir_lbl.empty()) {
      ids.push_back(dir_lbl + "/" + stem);
      if (!g.shard1_stem.empty()) ids.push_back(dir_lbl + "/" + g.shard1_stem);
    }
    for (const auto& id : ids) {
      if (to_lower_ascii(id) == q_low) return true;
    }
  }
  return false;
}

int64_t file_mtime_unix(const fs::path& p) {
  std::error_code ec;
  const auto ft = fs::last_write_time(p, ec);
  if (ec) return 0;
  const auto sctp = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
      ft - fs::file_time_type::clock::now() + std::chrono::system_clock::now());
  return std::chrono::duration_cast<std::chrono::seconds>(sctp.time_since_epoch()).count();
}

class RepoPullLock {
 public:
  explicit RepoPullLock(const fs::path& repo_dir) {
    const fs::path lock_path = repo_dir / ".vx_pull.lock";
#if defined(_WIN32)
    h_ = CreateFileW(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                     FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                     FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h_ == INVALID_HANDLE_VALUE) {
      vx::fail("vx dense pull: failed opening repo lock '{}'", vx::platform::path_to_utf8(lock_path));
    }
    OVERLAPPED ov{};
    if (!LockFileEx(h_, LOCKFILE_EXCLUSIVE_LOCK, 0, MAXDWORD, MAXDWORD, &ov)) {
      CloseHandle(h_);
      h_ = INVALID_HANDLE_VALUE;
      vx::fail("vx dense pull: failed acquiring repo lock '{}'", vx::platform::path_to_utf8(lock_path));
    }
#else
    fd_ = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
    if (fd_ < 0) {
      vx::fail("vx dense pull: failed opening repo lock '{}'", vx::platform::path_to_utf8(lock_path));
    }
    while (::flock(fd_, LOCK_EX) != 0) {
      if (errno == EINTR) continue;
      ::close(fd_);
      fd_ = -1;
      vx::fail("vx dense pull: failed acquiring repo lock '{}'", vx::platform::path_to_utf8(lock_path));
    }
#endif
  }

  ~RepoPullLock() {
#if defined(_WIN32)
    if (h_ != INVALID_HANDLE_VALUE) {
      OVERLAPPED ov{};
      (void)UnlockFileEx(h_, 0, MAXDWORD, MAXDWORD, &ov);
      CloseHandle(h_);
    }
#else
    if (fd_ >= 0) {
      (void)::flock(fd_, LOCK_UN);
      ::close(fd_);
    }
#endif
  }

  RepoPullLock(const RepoPullLock&) = delete;
  RepoPullLock& operator=(const RepoPullLock&) = delete;

 private:
#if defined(_WIN32)
  HANDLE h_ = INVALID_HANDLE_VALUE;
#else
  int fd_ = -1;
#endif
};

bool replace_file_no_predelete(const fs::path& src, const fs::path& dst, std::string& err_msg) {
#if defined(_WIN32)
  if (MoveFileExW(src.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0) {
    return true;
  }
  err_msg = "MoveFileExW error " + std::to_string(GetLastError());
  return false;
#else
  if (::rename(src.c_str(), dst.c_str()) == 0) return true;
  err_msg = std::strerror(errno);
  return false;
#endif
}

DiscoveredBundle discover_bundle_from_paths(const fs::path& dir,
                                            const std::vector<fs::path>& verified_paths,
                                            std::string_view preferred_filter,
                                            bool disable_drafter,
                                            bool disable_vision) {
  const auto entries = scan_entries_from_paths(verified_paths);
  const ScannedEntry* main_e = pick_best_main_model(entries, preferred_filter, dir);
  if (!main_e) return {};
  DiscoveredBundle b;
  b.model_path = main_e->path;
  b.model_id = main_e->base_name;
  b.display_name = main_e->base_name;
  b.quant_tag = main_e->quant_hint;
  b.architecture = main_e->arch;
  b.source_dir = vx::platform::path_to_utf8(strip_trailing_separators(dir));
  b.total_bytes = main_e->total_bytes;
  b.shard_count = main_e->num_shards;
  b.shard_paths = main_e->shard_paths;
  b.is_fitq = main_e->is_fitq;
  if (!disable_drafter) {
    if (const auto* df = pick_best_drafter(entries, *main_e)) b.drafter_path = df->path;
  }
  if (!disable_vision) {
    if (const auto* vi = pick_best_vision(entries, *main_e)) b.vision_path = vi->path;
  }
  return b;
}

std::string normalize_cfg_key(std::string_view k) {
  std::string out = to_lower_ascii(trim_ws(k));
  for (char& c : out) {
    if (c == '_') c = '-';
  }
  return out;
}

}  // namespace

std::filesystem::path resolve_cache_dir(const std::filesystem::path& override_dir) {
  if (!override_dir.empty()) return override_dir;
  for (const char* var : {"VX_CACHE_DIR", "AXD_CACHE_DIR", "BXD_CACHE_DIR"}) {
    if (const std::string env = getenv_str(var); !env.empty()) {
      return vx::platform::utf8_path(env);
    }
  }
#if defined(_WIN32)
  if (const std::string la = getenv_str("LOCALAPPDATA"); !la.empty()) {
    return vx::platform::utf8_path(la) / "CUDAXceed" / "models";
  }
  if (const std::string up = getenv_str("USERPROFILE"); !up.empty()) {
    return vx::platform::utf8_path(up) / ".cache" / "cudaxceed" / "models";
  }
  return fs::temp_directory_path() / "cudaxceed" / "models";
#else
  if (const std::string xdg = getenv_str("XDG_CACHE_HOME"); !xdg.empty()) {
    return vx::platform::utf8_path(xdg) / "cudaxceed" / "models";
  }
  if (const std::string home = getenv_str("HOME"); !home.empty()) {
    return vx::platform::utf8_path(home) / ".cache" / "cudaxceed" / "models";
  }
  return fs::temp_directory_path() / "cudaxceed" / "models";
#endif
}

HfSpec parse_hf_spec(std::string_view raw) {
  HfSpec out{};
  std::string s = trim_ws(raw);
  if (s.empty()) return out;

  bool explicit_hf = false;
  if (s.starts_with("hf://")) {
    s = s.substr(5);
    explicit_hf = true;
  } else if (s.starts_with("hf:")) {
    s = s.substr(3);
    explicit_hf = true;
  } else if (s.starts_with("https://huggingface.co/")) {
    s = s.substr(std::strlen("https://huggingface.co/"));
    explicit_hf = true;
  } else if (s.starts_with("http://huggingface.co/")) {
    s = s.substr(std::strlen("http://huggingface.co/"));
    explicit_hf = true;
  }

  if (!explicit_hf) {
    // Reject drive letters (`C:/...`), backslashes, leading dot/slash, model file extensions, or existing local paths.
    if (s.size() >= 2 && std::isalpha(static_cast<unsigned char>(s[0])) && s[1] == ':') return out;
    if (s.find('\\') != std::string::npos || s.starts_with(".") || s.starts_with("/") ||
        ends_with_ci(s, ".gguf") || ends_with_ci(s, ".fitq") ||
        ends_with_ci(s, ".json") || ends_with_ci(s, ".safetensors")) {
      return out;
    }
    std::error_code ec;
    if (fs::exists(vx::platform::utf8_path(s), ec)) return out;
  }

  while (!s.empty() && s.back() == '/') s.pop_back();
  if (const size_t q = s.find('?'); q != std::string::npos) s.resize(q);
  if (const size_t t = s.find("/tree/"); t != std::string::npos) s.resize(t);

  std::string filter;
  if (const size_t colon = s.find(':'); colon != std::string::npos) {
    filter = s.substr(colon + 1);
    s.resize(colon);
  }
  if (const size_t at = s.find('@'); at != std::string::npos) {
    const std::string rev = trim_ws(s.substr(at + 1));
    if (rev.empty() || !is_safe_hf_revision(rev)) return out;
    out.revision = rev;
    out.explicit_revision = true;
    s.resize(at);
  }
  const size_t slash = s.find('/');
  if (slash == std::string::npos || s.find('/', slash + 1) != std::string::npos) {
    return out;
  }
  const std::string org = s.substr(0, slash);
  const std::string repo = s.substr(slash + 1);
  if (!is_safe_hf_component(org) || !is_safe_hf_component(repo)) return out;
  if (!filter.empty() && !is_safe_remote_relpath(filter)) return out;

  out.repo = org + "/" + repo;
  out.quant_filter = filter;
  out.valid = true;
  return out;
}

GgufRole classify_gguf_role(const std::filesystem::path& path,
                            std::string* out_arch,
                            std::string* out_quant_hint) {
  std::string fn_low = to_lower_ascii(vx::platform::path_to_utf8(path.filename()));
  if (fn_low.ends_with(".vx_dl")) fn_low.resize(fn_low.size() - 6);
  else if (fn_low.ends_with(".bxd_dl")) fn_low.resize(fn_low.size() - 7);
  if (out_quant_hint) *out_quant_hint = infer_quant_hint_from_name(fn_low);

  if (fn_low.ends_with(".fitq")) return GgufRole::MainModel;
  if (fn_low.ends_with(".vxd")) return GgufRole::DFlashDrafter;

  try {
    const auto sh = vx::gguf::read_shard(path, 0);
    auto find_kv = [&](std::string_view k) -> const vx::gguf::Value* {
      for (const auto& [kk, vv] : sh.kv) {
        if (kk == k) return &vv;
      }
      return nullptr;
    };
    std::string arch;
    if (const auto* av = find_kv("general.architecture"); av && av->type == vx::gguf::ValueType::STRING) {
      arch = av->s;
    }
    if (out_arch) *out_arch = arch;
    const std::string arch_low = to_lower_ascii(arch);

    if (const auto* gt = find_kv("general.type"); gt && gt->type == vx::gguf::ValueType::STRING) {
      if (to_lower_ascii(gt->s) == "adapter") return GgufRole::LoraAdapter;
    }
    if (find_kv("adapter.type") != nullptr || find_kv("adapter.lora.alpha") != nullptr) {
      return GgufRole::LoraAdapter;
    }
    if (arch_low == "clip" || arch_low.find("vision") != std::string::npos ||
        find_kv("clip.has_vision_encoder") != nullptr || find_kv("vision.block_count") != nullptr ||
        find_kv("clip.vision.block_count") != nullptr || find_kv("gemma4.vision.block_count") != nullptr ||
        find_kv("muse.vision.block_count") != nullptr) {
      return GgufRole::VisionMmproj;
    }
    if (arch_low.find("dflash") != std::string::npos ||
        find_kv("dflash.block_count") != nullptr || find_kv("dflash.target_layer_ids") != nullptr ||
        find_kv("dflash.target_layers") != nullptr || find_kv("dflash.mask_token_id") != nullptr) {
      return GgufRole::DFlashDrafter;
    }
    if (!arch.empty()) {
      const std::string blk_key = arch + ".block_count";
      if (find_kv(blk_key) != nullptr || find_kv("tokenizer.ggml.tokens") != nullptr) {
        if (find_kv("tokenizer.ggml.tokens") == nullptr &&
            (fn_low.find("mmproj") != std::string::npos || fn_low.find("vision") != std::string::npos)) {
          return GgufRole::VisionMmproj;
        }
        return GgufRole::MainModel;
      }
    }
    if (find_kv("tokenizer.ggml.tokens") != nullptr) {
      return GgufRole::MainModel;
    }
  } catch (const std::exception&) {
  }

  if (fn_low.find("lora") != std::string::npos) return GgufRole::LoraAdapter;
  if (fn_low.find("mmproj") != std::string::npos || fn_low.find("vision") != std::string::npos) {
    return GgufRole::VisionMmproj;
  }
  const bool is_main_dflash_preset =
      (fn_low.find("win16g-dflash") != std::string::npos || fn_low.find("win12g-dflash") != std::string::npos ||
       fn_low.find("win16g_dflash") != std::string::npos || fn_low.find("win12g_dflash") != std::string::npos);
  if (!is_main_dflash_preset &&
      (fn_low.find("dflash") != std::string::npos || fn_low.find("drafter") != std::string::npos ||
       fn_low.find("-draft") != std::string::npos || fn_low.find("_draft") != std::string::npos)) {
    return GgufRole::DFlashDrafter;
  }
  if (fn_low.ends_with(".gguf")) return GgufRole::MainModel;
  return GgufRole::Unknown;
}

DiscoveredBundle discover_local_bundle(const std::filesystem::path& input_path,
                                       bool disable_drafter,
                                       bool disable_vision,
                                       const std::filesystem::path& cache_dir,
                                       std::string_view preferred_filter) {
  DiscoveredBundle b{};
  std::error_code ec;
  if (input_path.empty()) return b;

  if (!fs::exists(input_path, ec)) {
    // Fallback: look up cached bundle by exact ID (or strictly unique short / case-insensitive ID) inside cache_dir
    const std::string q = normalize_slashes(trim_ws(vx::platform::path_to_utf8(input_path)));
    if (q.empty()) return b;
    const auto cached = list_cached_bundles(cache_dir);
    for (const auto& c : cached) {
      if (c.id == q) {
        b = c.bundle;
        if (disable_drafter) b.drafter_path.clear();
        if (disable_vision) b.vision_path.clear();
        return b;
      }
    }
    const std::string q_low = to_lower_ascii(q);
    const CachedBundleInfo* ci_hit = nullptr;
    size_t ci_cnt = 0;
    for (const auto& c : cached) {
      const std::string top = first_path_segment(c.id);
      const std::string raw_stem = vx::platform::path_to_utf8(c.bundle.model_path.stem());
      const bool short_top_hit =
          (!top.empty() && c.id.find('/', top.size() + 1) != std::string::npos) &&
          (to_lower_ascii(top + "/" + raw_stem) == q_low || to_lower_ascii(top + "/" + c.bundle.display_name) == q_low);
      if (to_lower_ascii(c.id) == q_low || to_lower_ascii(c.bundle.display_name) == q_low || short_top_hit) {
        ci_hit = &c;
        ++ci_cnt;
      }
    }
    if (ci_cnt == 1 && ci_hit) {
      b = ci_hit->bundle;
      if (disable_drafter) b.drafter_path.clear();
      if (disable_vision) b.vision_path.clear();
      return b;
    }
    return b;
  }

  if (fs::is_regular_file(input_path, ec)) {
    if (axd::fitq::is_fitq2_path(input_path)) {
      const fs::path parent = input_path.has_parent_path() ? input_path.parent_path() : fs::path(".");
      return discover_local_bundle(parent, disable_drafter, disable_vision, cache_dir, preferred_filter);
    }
    const std::string fn = vx::platform::path_to_utf8(input_path.filename());
    if (!ends_with_ci(fn, ".gguf") && !ends_with_ci(fn, ".fitq")) return b;
    const fs::path parent = input_path.has_parent_path() ? input_path.parent_path() : fs::path(".");
    const fs::path expected_path = parent / input_path.filename();
    const auto siblings = scan_entries_in_dir(parent);
    const SplitNameInfo si = parse_split_gguf_name(fn);
    b.model_path = input_path;
    b.is_fitq = ends_with_ci(fn, ".fitq");
    b.model_id = si.is_split ? si.base_stem : vx::platform::path_to_utf8(input_path.stem());
    b.display_name = b.model_id;
    b.source_dir = vx::platform::path_to_utf8(strip_trailing_separators(parent));
    const uint64_t fsz = fs::file_size(input_path, ec);
    b.total_bytes = ec ? 0ull : fsz;
    b.shard_count = si.is_split ? si.shard_total : 1;
    (void)classify_gguf_role(input_path, &b.architecture, &b.quant_tag);

    ScannedEntry self_entry{};
    self_entry.path = input_path;
    self_entry.base_name = b.display_name;
    self_entry.role = GgufRole::MainModel;
    self_entry.arch = b.architecture;
    self_entry.quant_hint = b.quant_tag;
    self_entry.total_bytes = b.total_bytes;
    self_entry.num_shards = b.shard_count;
    self_entry.is_split = si.is_split;
    self_entry.is_fitq = b.is_fitq;
    populate_compat_metadata(self_entry);

    bool matched_sibling = false;
    for (const auto& s : siblings) {
      if (s.role != GgufRole::MainModel) continue;
      const bool same = si.is_split
                            ? (s.is_split && s.base_name == si.base_stem && s.num_shards == si.shard_total &&
                               std::find(s.shard_paths.begin(), s.shard_paths.end(), expected_path) != s.shard_paths.end())
                            : (!s.is_split && s.path == expected_path);
      if (same) {
        b.model_path = s.path;
        b.total_bytes = s.total_bytes;
        b.shard_count = s.num_shards;
        b.shard_paths = s.shard_paths;
        self_entry = s;
        matched_sibling = true;
        break;
      }
    }
    if (si.is_split && !matched_sibling) {
      // Incomplete or duplicate-shard split group rejected!
      return DiscoveredBundle{};
    }
    if (!disable_drafter) {
      if (const auto* df = pick_best_drafter(siblings, self_entry)) b.drafter_path = df->path;
    }
    if (!disable_vision) {
      if (const auto* vi = pick_best_vision(siblings, self_entry)) b.vision_path = vi->path;
    }
    return b;
  }

  if (fs::is_directory(input_path, ec)) {
    auto entries = scan_entries_in_dir(input_path, /*include_subdirs=*/false);
    const ScannedEntry* main_ent = pick_best_main_model(entries, preferred_filter, input_path);
    if (!main_ent) {
      entries = scan_entries_in_dir(input_path, /*include_subdirs=*/true);
      main_ent = pick_best_main_model(entries, preferred_filter, input_path);
    }
    if (!main_ent) return b;

    b.model_path = main_ent->path;
    b.model_id = main_ent->base_name;
    b.display_name = main_ent->base_name;
    b.total_bytes = main_ent->total_bytes;
    b.shard_count = main_ent->num_shards;
    b.shard_paths = main_ent->shard_paths;
    b.architecture = main_ent->arch;
    b.quant_tag = main_ent->quant_hint;
    b.is_fitq = main_ent->is_fitq;
    b.is_fitq2 = main_ent->is_fitq2;
    b.source_dir = vx::platform::path_to_utf8(
        strip_trailing_separators(main_ent->is_fitq2 ? main_ent->path : main_ent->path.parent_path()));

    // Search companions in the chosen main model's own directory first (plus parent/top-level root).
    const fs::path comp_dir = main_ent->is_fitq2 ? main_ent->path : main_ent->path.parent_path();
    auto comp_entries = scan_entries_in_dir(comp_dir, /*include_subdirs=*/false);
    if (main_ent->is_fitq2 && main_ent->path.has_parent_path()) {
      const auto parent_entries = scan_entries_in_dir(main_ent->path.parent_path(), /*include_subdirs=*/false);
      for (const auto& pe : parent_entries) {
        if (pe.role != GgufRole::MainModel) comp_entries.push_back(pe);
      }
    }
    if (strip_trailing_separators(comp_dir) != strip_trailing_separators(input_path)) {
      const auto root_entries = scan_entries_in_dir(input_path, /*include_subdirs=*/false);
      for (const auto& re : root_entries) {
        if (re.role != GgufRole::MainModel) comp_entries.push_back(re);
      }
    }
    if (!disable_drafter) {
      if (const auto* df = pick_best_drafter(comp_entries, *main_ent)) b.drafter_path = df->path;
    }
    if (!disable_vision) {
      if (main_ent->is_fitq2 && main_ent->has_embedded_vision) {
        b.vision_path = main_ent->path;
      } else if (const auto* vi = pick_best_vision(comp_entries, *main_ent)) {
        b.vision_path = vi->path;
      }
    }
    return b;
  }

  return b;
}

std::vector<DiscoveredBundle> scan_models_dir(const std::filesystem::path& dir,
                                              bool disable_drafter,
                                              bool disable_vision) {
  std::vector<DiscoveredBundle> result;
  std::set<std::string> seen_main_paths;
  std::set<std::string> used_ids;
  std::error_code ec;

  const fs::path root = resolve_existing_dir_canonical(dir, /*fail_on_error=*/false, "vx dense list");
  if (root.empty()) return result;

  auto collect_dir = [&](const fs::path& raw_d, bool is_root_dir) {
    const fs::path d = strip_trailing_separators(raw_d);
    const auto entries = scan_entries_in_dir(d, /*include_subdirs=*/!is_root_dir);
    // Key same-directory duplicate-extension detection strictly by `(relative_parent_dir, raw_stem)`
    // so sibling quant folders (`Q8_0/M.gguf` and `Q4_K_M/M.gguf`) remain completely independent!
    std::map<std::pair<std::string, std::string>, int> single_stem_counts;
    for (const auto& e : entries) {
      if (e.role == GgufRole::MainModel && !e.is_split) {
        const std::string rdir = relative_dir_label(e.path.parent_path(), root);
        single_stem_counts[{rdir, vx::platform::path_to_utf8(e.path.stem())}]++;
      }
    }
    for (const auto& e : entries) {
      if (e.role != GgufRole::MainModel) continue;
      const fs::path canon = fs::weakly_canonical(e.path, ec);
      const std::string key = vx::platform::path_to_utf8(ec ? e.path : canon);
      if (!seen_main_paths.insert(key).second) continue;

      const fs::path model_dir = strip_trailing_separators(e.path.parent_path());
      const std::string rel_dir = relative_dir_label(model_dir, root);

      DiscoveredBundle b{};
      b.model_path = e.path;
      b.total_bytes = e.total_bytes;
      b.shard_count = e.num_shards;
      b.shard_paths = e.shard_paths;
      b.architecture = e.arch;
      b.quant_tag = e.quant_hint;
      b.is_fitq = e.is_fitq;
      b.is_fitq2 = e.is_fitq2;
      b.source_dir = vx::platform::path_to_utf8(e.is_fitq2 ? e.path : model_dir);
      b.display_name = e.base_name;

      // Immutable relative-path canonical IDs (P0-1 / AXD P0-2):
      // - Root models: `<raw_stem>` (or `<raw_filename>` on same-dir dup-ext; `<shard1_stem>` for split).
      // - Subdirectory models ALWAYS derive their canonical ID from the full normalized relative parent
      //   path under `cache_dir` + stem (`org__repo/m` or `org__repo/Q8_0/M-00001-of-00002`), so adding
      //   another repo or quant subfolder (`Q4_K_M/`) NEVER shifts any existing cached bundle's ID!
      const std::string raw_filename = vx::platform::path_to_utf8(e.path.filename());
      const std::string raw_stem = e.is_fitq2 ? raw_filename : vx::platform::path_to_utf8(e.path.stem());
      const bool dup_ext_single = (!e.is_split && !e.is_fitq2 && single_stem_counts[{rel_dir, raw_stem}] > 1);
      std::string intrinsic_name = dup_ext_single ? raw_filename : raw_stem;
      if (!rel_dir.empty()) {
        intrinsic_name = rel_dir + "/" + intrinsic_name;
      }

      std::string id = intrinsic_name;
      if (!used_ids.insert(id).second) {
        int suffix = 2;
        id = intrinsic_name + "-" + std::to_string(suffix++);
        while (!used_ids.insert(id).second) {
          id = intrinsic_name + "-" + std::to_string(suffix++);
        }
      }
      if (!e.is_split) {
        used_ids.insert(rel_dir.empty() ? raw_filename : (rel_dir + "/" + raw_filename));
        if (dup_ext_single) {
          used_ids.insert(rel_dir.empty() ? raw_stem : (rel_dir + "/" + raw_stem));
        }
      }
      b.model_id = id;

      // Restrict companion matching to the model's own directory + non-main companions at repo root `d`.
      std::vector<ScannedEntry> comp_pool;
      for (const auto& ce : entries) {
        const fs::path cdir = strip_trailing_separators(ce.path.parent_path());
        if (cdir == model_dir || (cdir == d && ce.role != GgufRole::MainModel)) {
          comp_pool.push_back(ce);
        }
      }
      if (!disable_drafter) {
        if (const auto* df = pick_best_drafter(comp_pool, e)) b.drafter_path = df->path;
      }
      if (!disable_vision) {
        if (e.is_fitq2 && e.has_embedded_vision) {
          b.vision_path = e.path;
        } else if (const auto* vi = pick_best_vision(comp_pool, e)) {
          b.vision_path = vi->path;
        }
      }
      result.push_back(std::move(b));
    }
  };

  collect_dir(root, /*is_root_dir=*/true);
  std::vector<fs::path> subdirs;
  for (const auto& ent : fs::directory_iterator(root, ec)) {
    if (ent.is_directory(ec)) subdirs.push_back(root / ent.path().filename());
  }
  std::sort(subdirs.begin(), subdirs.end());
  for (const auto& sd : subdirs) collect_dir(sd, /*is_root_dir=*/false);

  return result;
}

std::vector<CachedBundleInfo> list_cached_bundles(const std::filesystem::path& cache_dir) {
  const fs::path raw_root = resolve_cache_dir(cache_dir);
  const fs::path root = resolve_existing_dir_canonical(raw_root, /*fail_on_error=*/false, "vx dense list");
  if (root.empty()) return {};

  const auto bundles = scan_models_dir(root, false, false);
  std::vector<CachedBundleInfo> out;
  out.reserve(bundles.size());
  for (const auto& b : bundles) {
    CachedBundleInfo info;
    info.id = b.model_id;
    info.dir = vx::platform::utf8_path(b.source_dir);
    info.bundle = b;
    info.modified_unix = file_mtime_unix(b.model_path);
    out.push_back(std::move(info));
  }
  std::sort(out.begin(), out.end(), [](const CachedBundleInfo& a, const CachedBundleInfo& b) {
    if (a.modified_unix != b.modified_unix) return a.modified_unix > b.modified_unix;
    return a.id < b.id;
  });
  return out;
}

bool remove_cached_bundle(std::string_view query,
                          std::string& removed_id_out,
                          std::string& err_out,
                          const std::filesystem::path& cache_dir) {
  removed_id_out.clear();
  err_out.clear();

  const fs::path raw_root = resolve_cache_dir(cache_dir);
  std::error_code ec;
  if (!fs::is_directory(raw_root, ec)) {
    err_out = "cache directory does not exist: " + vx::platform::path_to_utf8(raw_root);
    return false;
  }
  fs::path root;
  try {
    root = resolve_existing_dir_canonical(raw_root, /*fail_on_error=*/true, "vx dense rm");
  } catch (const std::exception& e) {
    err_out = e.what();
    return false;
  }
  if (root.empty()) {
    err_out = "cache directory does not exist";
    return false;
  }

  std::string q = normalize_slashes(trim_ws(query));
  if (q.empty()) {
    err_out = "model ID or repo name is required";
    return false;
  }
  bool is_hf_prefix = false;
  if (q.starts_with("hf://")) {
    q = q.substr(5);
    is_hf_prefix = true;
  } else if (q.starts_with("hf:")) {
    q = q.substr(3);
    is_hf_prefix = true;
  }

  std::string q_slug = q;
  if (const size_t sl = q_slug.find('/'); sl != std::string::npos) {
    q_slug.replace(sl, 1, "__");
  }
  const std::string q_low = to_lower_ascii(q);
  const std::string q_slug_low = to_lower_ascii(q_slug);

  std::vector<fs::path> repo_exact_matches;
  std::vector<fs::path> repo_ci_matches;
  if (is_hf_prefix || q.find('/') != std::string::npos || q.find("__") != std::string::npos) {
    for (const auto& ent : fs::directory_iterator(root, ec)) {
      if (!ent.is_directory(ec)) continue;
      const std::string dn_exact = vx::platform::path_to_utf8(ent.path().filename());
      const std::string dn_low = to_lower_ascii(dn_exact);
      if (dn_exact == q || dn_exact == q_slug) repo_exact_matches.push_back(ent.path());
      if (dn_low == q_low || dn_low == q_slug_low) repo_ci_matches.push_back(ent.path());
    }
  }
  auto resolve_unique_repo_dir = [&](std::string& rerr) -> fs::path {
    if (repo_exact_matches.size() == 1) return repo_exact_matches[0];
    if (repo_exact_matches.size() > 1) {
      rerr = "ambiguous repository specifier '" + std::string(query) + "' matches multiple directories";
      return {};
    }
    if (repo_ci_matches.size() == 1) return repo_ci_matches[0];
    if (repo_ci_matches.size() > 1) {
      rerr = "ambiguous repository specifier '" + std::string(query) + "' matches " +
             std::to_string(repo_ci_matches.size()) + " directories with different casing; specify exact case";
      return {};
    }
    return {};
  };

  // ONLY explicit `hf:` / `hf://` unambiguously targets entire repository directory deletion!
  if (is_hf_prefix) {
    const fs::path rd = resolve_unique_repo_dir(err_out);
    if (!err_out.empty()) return false;
    if (rd.empty()) {
      err_out = "no cached repository matched '" + std::string(query) + "'";
      return false;
    }
    if (!remove_dir_tree_strict(rd, root, err_out)) {
      return false;
    }
    removed_id_out = vx::platform::path_to_utf8(rd.filename());
    return true;
  }

  const auto bundles = scan_models_dir(root, false, false);

  // Two-pass ID/alias resolution: Pass 1 finalizes ALL display IDs and global/per-dir stem/filename counts.
  std::set<std::string> all_display_ids_exact;
  std::set<std::string> all_display_ids_ci;
  std::unordered_map<std::string, int> global_stem_counts_exact;
  std::unordered_map<std::string, int> global_stem_counts_ci;
  std::unordered_map<std::string, int> global_raw_stem_counts_exact;
  std::unordered_map<std::string, int> global_raw_stem_counts_ci;
  std::unordered_map<std::string, int> single_filename_counts_exact;
  std::unordered_map<std::string, int> single_filename_counts_ci;
  std::map<std::pair<std::string, std::string>, int> dir_stem_counts;
  for (const auto& b : bundles) {
    const std::string raw_stem = vx::platform::path_to_utf8(b.model_path.stem());
    all_display_ids_exact.insert(b.model_id);
    all_display_ids_ci.insert(to_lower_ascii(b.model_id));
    global_stem_counts_exact[b.display_name]++;
    global_stem_counts_ci[to_lower_ascii(b.display_name)]++;
    global_raw_stem_counts_exact[raw_stem]++;
    global_raw_stem_counts_ci[to_lower_ascii(raw_stem)]++;
    if (b.shard_count == 1) {
      const std::string fn = vx::platform::path_to_utf8(b.model_path.filename());
      single_filename_counts_exact[fn]++;
      single_filename_counts_ci[to_lower_ascii(fn)]++;
    }
    dir_stem_counts[{b.source_dir, b.display_name}]++;
  }

  std::vector<const DiscoveredBundle*> display_exact_matches;
  std::vector<const DiscoveredBundle*> alias_exact_matches;
  std::vector<const DiscoveredBundle*> combined_ci_matches;
  bool has_repo_conflict_model = false;

  for (const auto& b : bundles) {
    const fs::path sd = strip_trailing_separators(vx::platform::utf8_path(b.source_dir));
    const std::string rel_dir = relative_dir_label(sd, root);
    const std::string top_dir = first_path_segment(rel_dir);
    const bool in_subdir = !rel_dir.empty();
    const bool in_nested_subdir = (in_subdir && !top_dir.empty() && top_dir != rel_dir);
    const std::string shard1_stem = vx::platform::path_to_utf8(b.model_path.stem());
    const std::string raw_filename = vx::platform::path_to_utf8(b.model_path.filename());
    const bool stem_unique_in_dir = (dir_stem_counts[{b.source_dir, b.display_name}] == 1);

    if (b.model_id == q) display_exact_matches.push_back(&b);

    std::set<std::string> exact_aliases;
    std::set<std::string> exact_only_aliases;
    std::set<std::string> ci_aliases;
    auto add_alias = [&](const std::string& a, bool allow_exact, bool allow_ci) {
      if (a.empty() || a == b.model_id) return;
      if (allow_exact && all_display_ids_exact.count(a) == 0) exact_aliases.insert(a);
      const std::string al = to_lower_ascii(a);
      if (allow_ci && all_display_ids_ci.count(al) == 0) ci_aliases.insert(al);
    };
    auto add_exact_only_alias = [&](const std::string& a) {
      if (a.empty() || a == b.model_id) return;
      if (all_display_ids_exact.count(a) == 0) exact_only_aliases.insert(a);
    };

    if (in_subdir) {
      add_alias(rel_dir + "/" + shard1_stem, true, true);
      if (stem_unique_in_dir) {
        add_alias(rel_dir + "/" + b.display_name, true, true);
      }
      if (b.shard_count == 1) {
        add_exact_only_alias(rel_dir + "/" + raw_filename);
        // Allow bare short name `m` or `m.gguf` ONLY when no exact root display ID matches
        // and the name is strictly unique across the entire cache (checked below too).
        if (stem_unique_in_dir) {
          add_alias(shard1_stem, true, true);
        }
        if (single_filename_counts_exact[raw_filename] == 1) {
          add_exact_only_alias(raw_filename);
        }
      } else {
        // Subdir split model: allow bare shard-1 stem if globally unique and not shadowing a root ID
        add_alias(shard1_stem, true, true);
      }
      // Backward-compatible short ID (`org__repo/<stem>` omitting nested quant subfolder):
      // allowed ONLY when strictly unique across all cached bundles (fails closed with full ID list when >1 match!).
      if (in_nested_subdir) {
        add_alias(top_dir + "/" + shard1_stem, true, true);
        add_alias(top_dir + "/" + b.display_name, true, true);
        if (b.shard_count == 1) {
          add_exact_only_alias(top_dir + "/" + raw_filename);
        }
      }
    } else if (b.shard_count == 1) {
      add_exact_only_alias(raw_filename);
    }

    if (b.shard_count > 1) {
      const std::string low_dn = to_lower_ascii(b.display_name);
      const bool glob_exact = (global_stem_counts_exact[b.display_name] == 1) &&
                              (single_filename_counts_exact.count(b.display_name) == 0);
      const bool glob_ci = (global_stem_counts_ci[low_dn] == 1) &&
                           (single_filename_counts_ci.count(low_dn) == 0);
      add_alias(b.display_name, glob_exact, glob_ci);
    }

    if (exact_aliases.count(q) > 0 || exact_only_aliases.count(q) > 0) {
      alias_exact_matches.push_back(&b);
    }

    bool hit_ci = (to_lower_ascii(b.model_id) == q_low) || (ci_aliases.count(q_low) > 0);
    if (!hit_ci) {
      for (const auto& ea : exact_aliases) {
        if (to_lower_ascii(ea) == q_low) {
          hit_ci = true;
          break;
        }
      }
    }
    if (hit_ci) combined_ci_matches.push_back(&b);

    // Unified root/subdir repo-conflict protection so bare `org__demo` or `org/m` NEVER wipes a repo directory
    // when any colliding model exists!
    if (!has_repo_conflict_model) {
      if (exact_aliases.count(q) > 0 || exact_only_aliases.count(q) > 0 || ci_aliases.count(q_low) > 0) {
        has_repo_conflict_model = true;
      } else {
        std::set<std::string> conflict_ids;
        conflict_ids.insert(b.model_id);
        conflict_ids.insert(b.display_name);
        conflict_ids.insert(shard1_stem);
        if (b.shard_count == 1) conflict_ids.insert(raw_filename);
        if (!rel_dir.empty()) {
          conflict_ids.insert(rel_dir + "/" + shard1_stem);
          conflict_ids.insert(rel_dir + "/" + b.display_name);
          if (b.shard_count == 1) conflict_ids.insert(rel_dir + "/" + raw_filename);
        }
        if (in_nested_subdir) {
          conflict_ids.insert(top_dir + "/" + shard1_stem);
          conflict_ids.insert(top_dir + "/" + b.display_name);
          if (b.shard_count == 1) conflict_ids.insert(top_dir + "/" + raw_filename);
        }
        for (const auto& cid : conflict_ids) {
          if (cid == q || to_lower_ascii(cid) == q_low) {
            has_repo_conflict_model = true;
            break;
          }
        }
      }
    }
  }

  const bool has_repo_candidate = (!repo_exact_matches.empty() || !repo_ci_matches.empty());
  if (has_repo_candidate && has_repo_conflict_model) {
    err_out = "'" + std::string(query) +
              "' matches both a cached repository directory and a model ID; "
              "use explicit 'hf:org/repo' to delete the entire repository";
    return false;
  }

  auto format_id_list = [](const std::vector<const DiscoveredBundle*>& ms) -> std::string {
    std::vector<std::string> ids;
    ids.reserve(ms.size());
    for (const auto* m : ms) ids.push_back(m->model_id);
    std::sort(ids.begin(), ids.end());
    std::string out;
    for (size_t i = 0; i < ids.size(); ++i) {
      if (i > 0) out += ", ";
      out += ids[i];
    }
    return out;
  };

  const DiscoveredBundle* target = nullptr;
  if (display_exact_matches.size() == 1) {
    target = display_exact_matches[0];
  } else if (display_exact_matches.size() > 1) {
    err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
              std::to_string(display_exact_matches.size()) + " cached models (" +
              format_id_list(display_exact_matches) + "); use the exact listed ID or 'hf:org/repo'";
    return false;
  } else if (alias_exact_matches.size() == 1) {
    const DiscoveredBundle* cand = alias_exact_matches[0];
    std::vector<const DiscoveredBundle*> conflicts = {cand};
    for (const auto& other : bundles) {
      if (&other == cand) continue;
      const fs::path osd = strip_trailing_separators(vx::platform::utf8_path(other.source_dir));
      const std::string orel = relative_dir_label(osd, root);
      const std::string otop = first_path_segment(orel);
      const std::string other_stem = vx::platform::path_to_utf8(other.model_path.stem());
      const std::string other_fn = vx::platform::path_to_utf8(other.model_path.filename());
      bool collides = false;
      if (q.find('/') == std::string::npos) {
        collides = (other.display_name == q || other_stem == q || (other.shard_count == 1 && other_fn == q));
      } else if (!otop.empty()) {
        collides = (otop + "/" + other_stem == q) || (otop + "/" + other.display_name == q) ||
                   (other.shard_count == 1 && otop + "/" + other_fn == q) ||
                   (orel + "/" + other_stem == q) || (orel + "/" + other.display_name == q) ||
                   (other.shard_count == 1 && orel + "/" + other_fn == q);
      }
      if (collides) conflicts.push_back(&other);
    }
    if (conflicts.size() > 1) {
      err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
                std::to_string(conflicts.size()) + " cached models (" + format_id_list(conflicts) +
                "); use the exact listed ID or 'hf:org/repo'";
      return false;
    }
    target = cand;
  } else if (alias_exact_matches.size() > 1) {
    err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
              std::to_string(alias_exact_matches.size()) + " cached models (" +
              format_id_list(alias_exact_matches) + "); use the exact listed ID or 'hf:org/repo'";
    return false;
  } else if (combined_ci_matches.size() == 1) {
    const DiscoveredBundle* cand = combined_ci_matches[0];
    std::vector<const DiscoveredBundle*> ci_conflicts = {cand};
    for (const auto& other : bundles) {
      if (&other == cand) continue;
      const fs::path osd = strip_trailing_separators(vx::platform::utf8_path(other.source_dir));
      const std::string orel = relative_dir_label(osd, root);
      const std::string otop = first_path_segment(orel);
      const std::string ostem = vx::platform::path_to_utf8(other.model_path.stem());
      const std::string ofn = vx::platform::path_to_utf8(other.model_path.filename());
      bool collides = (to_lower_ascii(other.display_name) == q_low) || (to_lower_ascii(ostem) == q_low) ||
                      (to_lower_ascii(ofn) == q_low);
      if (!collides && !orel.empty()) {
        collides = (to_lower_ascii(orel + "/" + other.display_name) == q_low) ||
                   (to_lower_ascii(orel + "/" + ostem) == q_low) ||
                   (to_lower_ascii(orel + "/" + ofn) == q_low);
      }
      if (!collides && !otop.empty() && otop != orel) {
        collides = (to_lower_ascii(otop + "/" + other.display_name) == q_low) ||
                   (to_lower_ascii(otop + "/" + ostem) == q_low) ||
                   (to_lower_ascii(otop + "/" + ofn) == q_low);
      }
      if (collides) ci_conflicts.push_back(&other);
    }
    if (ci_conflicts.size() > 1) {
      err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
                std::to_string(ci_conflicts.size()) + " cached models (" + format_id_list(ci_conflicts) +
                "); specify exact ID or 'hf:org/repo'";
      return false;
    }
    target = cand;
  } else if (combined_ci_matches.size() > 1) {
    err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
              std::to_string(combined_ci_matches.size()) + " cached models (" +
              format_id_list(combined_ci_matches) + "); specify exact ID or 'hf:org/repo'";
    return false;
  }

  if (target != nullptr) {
    const fs::path sd = strip_trailing_separators(vx::platform::utf8_path(target->source_dir));
    const std::string main_fn = vx::platform::path_to_utf8(target->model_path.filename());
    const SplitNameInfo target_si = parse_split_gguf_name(main_fn);

    // P0-1: Strict containment & symlink/junction verification BEFORE deleting ANY file or sidecar!
    std::vector<fs::path> files_to_delete;
    if (target_si.is_split) {
      if (dir_has_duplicate_split_group(sd, target_si.base_stem, target_si.shard_total, target_si.digit_width)) {
        err_out = "refusing to remove split bundle '" + target->model_id + "': duplicate shard index detected";
        return false;
      }
      if (static_cast<int>(target->shard_paths.size()) != target->shard_count) {
        err_out = "refusing to remove split bundle '" + target->model_id + "': incomplete verified shard list";
        return false;
      }
      files_to_delete = target->shard_paths;
    } else {
      files_to_delete.push_back(target->model_path);
    }
    for (const auto& fp : files_to_delete) {
      if (!is_safe_delete_target(fp, root, /*expect_dir=*/false)) {
        err_out = "refusing to delete symlink/junction or path outside cache directory: '" +
                  vx::platform::path_to_utf8(fp) + "'";
        return false;
      }
    }

    bool removed_any = false;
    auto remove_sidecars_safe = [&](const fs::path& p) {
      std::error_code rec;
      for (const char* ext : {".vx_rev", ".axd_rev", ".bxd_rev"}) {
        fs::path sp = p;
        sp += ext;
        if (is_safe_delete_target(sp, root, /*expect_dir=*/false)) {
          (void)fs::remove(sp, rec);
        }
      }
    };
    for (const auto& fp : files_to_delete) {
      std::error_code rec;
      if (fs::remove(fp, rec) && !rec) {
        removed_any = true;
        remove_sidecars_safe(fp);
      }
    }
    if (removed_any) {
      // Prune empty subdirectory chain up to (but never including) canonical cache `root`.
      fs::path prune_dir = sd;
      for (int depth = 0; depth < 16 && !prune_dir.empty(); ++depth) {
        if (!is_safe_delete_target(prune_dir, root, /*expect_dir=*/true)) break;
        std::error_code eec;
        if (!fs::is_empty(prune_dir, eec) || eec) break;
        if (!fs::remove(prune_dir, eec) || eec) break;
        prune_dir = strip_trailing_separators(prune_dir.parent_path());
      }
      removed_id_out = target->model_id;
      return true;
    }
    err_out = "failed removing files for '" + target->model_id + "'";
    return false;
  }

  // Detect duplicate split shard groups rejected during scan so `rm` reports the exact reason clearly!
  if (dir_has_duplicate_split_matching_query(root, root, q)) {
    err_out = "refusing to remove split bundle '" + std::string(query) + "': duplicate shard index detected";
    return false;
  }
  for (const auto& ent : fs::directory_iterator(root, ec)) {
    if (!ent.is_directory(ec) || is_symlink_or_reparse_point(ent.path())) continue;
    if (dir_has_duplicate_split_matching_query(root / ent.path().filename(), root, q)) {
      err_out = "refusing to remove split bundle '" + std::string(query) + "': duplicate shard index detected";
      return false;
    }
  }

  if (has_repo_candidate) {
    const fs::path rd = resolve_unique_repo_dir(err_out);
    if (!err_out.empty()) return false;
    if (rd.empty()) {
      err_out = "no cached bundle matched '" + std::string(query) + "'";
      return false;
    }
    if (!remove_dir_tree_strict(rd, root, err_out)) {
      return false;
    }
    removed_id_out = vx::platform::path_to_utf8(rd.filename());
    return true;
  }

  err_out = "no cached bundle matched '" + std::string(query) + "'";
  return false;
}

std::vector<std::string> expand_and_validate_split_selection(
    const std::vector<std::string>& all_repo_files,
    const std::vector<std::string>& initial_selected) {
  auto format_shard_pair = [](int idx, int total, int width) -> std::string {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%0*d-of-%0*d", width, idx, width, total);
    return std::string(buf);
  };
  using SplitKey = std::tuple<std::string, int, int>;  // (base_stem, shard_total, digit_width)
  std::set<SplitKey> wanted_groups;
  std::set<std::string> result_set(initial_selected.begin(), initial_selected.end());
  for (const auto& fn : initial_selected) {
    const SplitNameInfo si = parse_split_gguf_name(fn);
    if (si.is_split) wanted_groups.insert({si.base_stem, si.shard_total, si.digit_width});
  }
  if (!wanted_groups.empty()) {
    std::map<SplitKey, std::set<int>> groups;
    for (const auto& fn : all_repo_files) {
      const SplitNameInfo si = parse_split_gguf_name(fn);
      const SplitKey gk{si.base_stem, si.shard_total, si.digit_width};
      if (!si.is_split || wanted_groups.count(gk) == 0) continue;
      result_set.insert(fn);
      if (!groups[gk].insert(si.shard_no).second) {
        vx::fail("vx dense pull: split GGUF '{}' has duplicate shard index {} in repository",
                 si.base_stem, format_shard_pair(si.shard_no, si.shard_total, si.digit_width));
      }
    }
    for (const auto& gk : wanted_groups) {
      const auto& [stem, shard_total, digit_width] = gk;
      const auto it = groups.find(gk);
      if (it == groups.end() || shard_total <= 0) {
        vx::fail("vx dense pull: split GGUF group '{}' ({} shards) has no valid shards", stem, shard_total);
      }
      for (int s = 1; s <= shard_total; ++s) {
        if (it->second.count(s) == 0) {
          vx::fail("vx dense pull: split GGUF '{}' is incomplete in repository (missing shard {})",
                   stem, format_shard_pair(s, shard_total, digit_width));
        }
      }
    }
  }
  std::vector<std::string> out;
  out.reserve(result_set.size());
  for (const auto& fn : all_repo_files) {
    if (result_set.count(fn) > 0) out.push_back(fn);
  }
  return out;
}

std::string resolve_verified_expected_sha(std::string_view sha256sums_hex,
                                          std::string_view lfs_oid_hex,
                                          bool verify_enabled,
                                          std::string_view filename) {
  if (!verify_enabled) return {};
  const std::string s_hex = is_hex_str_of_len(sha256sums_hex, 64) ? to_lower_ascii(sha256sums_hex) : std::string();
  const std::string l_hex = is_hex_str_of_len(lfs_oid_hex, 64) ? to_lower_ascii(lfs_oid_hex) : std::string();
  if (!s_hex.empty() && !l_hex.empty() && s_hex != l_hex) {
    vx::fail("vx dense pull: checksum conflict for '{}' (SHA256SUMS.txt={} != HuggingFace LFS OID={}); refusing mixed revision",
             filename, s_hex, l_hex);
  }
  return !s_hex.empty() ? s_hex : l_hex;
}

void require_verifiable_pull_identity(std::string_view expected_sha_hex,
                                      std::string_view provenance_token,
                                      std::string_view filename) {
  if (!is_hex_str_of_len(expected_sha_hex, 64) && trim_ws(provenance_token).empty()) {
    vx::fail("vx dense pull: refusing to install '{}' without a verifiable 64-hex SHA-256 checksum or immutable HuggingFace commit revision",
             filename);
  }
}

void commit_staged_files_atomic(
    const std::vector<std::pair<std::filesystem::path, std::filesystem::path>>& swaps,
    const std::vector<std::filesystem::path>& removals) {
  if (swaps.empty() && removals.empty()) return;
  std::error_code ec;
  auto dedup_path_key = [](const fs::path& p) {
    std::error_code kec;
    if (p.has_parent_path()) {
      const fs::path cp = fs::canonical(p.parent_path(), kec);
      if (!kec && !cp.empty()) return vx::platform::path_to_utf8(cp / p.filename());
    }
    return vx::platform::path_to_utf8(p);
  };

  std::set<std::string> swap_dst_keys;
  for (const auto& [tmp_p, dst_p] : swaps) {
    if (!fs::is_regular_file(tmp_p, ec)) {
      vx::fail("vx dense pull: staged file '{}' missing before atomic commit", vx::platform::path_to_utf8(tmp_p));
    }
    swap_dst_keys.insert(dedup_path_key(dst_p));
  }

  std::vector<fs::path> dedup_removals;
  std::set<std::string> seen_rem_keys;
  for (const auto& rem_p : removals) {
    const std::string rk = dedup_path_key(rem_p);
    if (swap_dst_keys.count(rk) > 0 || !seen_rem_keys.insert(rk).second) continue;
    dedup_removals.push_back(rem_p);
  }

  if (swaps.size() == 1 && dedup_removals.empty()) {
    std::string err;
    if (!replace_file_no_predelete(swaps[0].first, swaps[0].second, err)) {
      vx::fail("vx dense pull: failed committing '{}' -> '{}': {}",
               vx::platform::path_to_utf8(swaps[0].first), vx::platform::path_to_utf8(swaps[0].second), err);
    }
    return;
  }

  std::vector<std::pair<fs::path, fs::path>> backups;
  std::vector<std::pair<fs::path, fs::path>> committed;

  auto rollback_all = [&]() {
    std::string ign;
    for (auto it = committed.rbegin(); it != committed.rend(); ++it) {
      (void)replace_file_no_predelete(it->second, it->first, ign);
    }
    for (auto it = backups.rbegin(); it != backups.rend(); ++it) {
      (void)replace_file_no_predelete(it->second, it->first, ign);
    }
  };

  auto backup_if_exists = [&](const fs::path& dst_p) {
    if (fs::exists(dst_p, ec)) {
      fs::path bak_p = dst_p;
      bak_p += ".vx_bak";
      std::string err;
      if (!replace_file_no_predelete(dst_p, bak_p, err)) {
        rollback_all();
        vx::fail("vx dense pull: failed backing up '{}' before multi-file commit: {}",
                 vx::platform::path_to_utf8(dst_p), err);
      }
      backups.emplace_back(dst_p, bak_p);
    }
  };

  for (const auto& [tmp_p, dst_p] : swaps) {
    (void)tmp_p;
    backup_if_exists(dst_p);
  }
  for (const auto& rem_p : dedup_removals) {
    backup_if_exists(rem_p);
  }

  for (const auto& [tmp_p, dst_p] : swaps) {
    std::string err;
    if (!replace_file_no_predelete(tmp_p, dst_p, err)) {
      rollback_all();
      vx::fail("vx dense pull: failed committing '{}' -> '{}' (rolled back previous cached files): {}",
               vx::platform::path_to_utf8(tmp_p), vx::platform::path_to_utf8(dst_p), err);
    }
    committed.emplace_back(tmp_p, dst_p);
  }

  for (const auto& [dst_p, bak_p] : backups) {
    (void)dst_p;
    fs::remove(bak_p, ec);
  }
}

PullResult pull_hf_model(std::string_view spec_raw, const PullOptions& opts) {
  PullResult res;
  try {
    const HfSpec spec = parse_hf_spec(spec_raw);
    if (!spec.valid) {
      res.error = "invalid HuggingFace spec '" + std::string(spec_raw) + "' (expected hf:<org>/<repo>[:quant])";
      return res;
    }

    std::string slug = spec.repo;
    std::replace(slug.begin(), slug.end(), '/', '_');
    // Match `org__repo` convention used by `remove_cached_bundle` (`/` -> `__`)
    if (const size_t sl = spec.repo.find('/'); sl != std::string::npos) {
      slug = spec.repo.substr(0, sl) + "__" + spec.repo.substr(sl + 1);
    }

    const fs::path cache_root = resolve_cache_dir(opts.cache_dir);
    const fs::path repo_dir = cache_root / vx::platform::utf8_path(slug);
    res.bundle_dir = repo_dir;
    std::error_code ec;

    std::string api_base = opts.api_base;
    while (!api_base.empty() && api_base.back() == '/') api_base.pop_back();
    if (api_base.empty()) api_base = "https://huggingface.co";

    std::string token = opts.hf_token;
    if (token.empty()) token = getenv_str("HF_TOKEN");
    if (token.empty()) token = getenv_str("HUGGING_FACE_HUB_TOKEN");
    const std::string auth_cfg = build_curl_auth_stdin(token);

    const std::string ua_str = std::string("CUDAXceed-Dense/") + VX_VERSION_STR;
    auto run_hf_get = [&](const std::string& url, std::string& out_body) -> int {
      std::vector<std::string> args = {"-fsSL", "--retry", "3", "--connect-timeout", "15", "-A", ua_str};
      if (!auth_cfg.empty()) {
        args.push_back("-K");
        args.push_back("-");
      }
      args.push_back(url);
      out_body.clear();
      return run_curl_process(args, auth_cfg, &out_body, /*inherit_stderr=*/false);
    };

    auto read_sidecar_commit_sha = [&](const fs::path& file_p) -> std::string {
      for (const char* ext : {".vx_rev", ".axd_rev", ".bxd_rev"}) {
        fs::path sp = file_p;
        sp += ext;
        if (!fs::is_regular_file(sp, ec)) continue;
        std::ifstream mf(sp);
        std::string line1;
        if (std::getline(mf, line1)) {
          line1 = trim_ws(line1);
          const size_t bar = line1.find('|');
          const std::string saved_rev = (bar == std::string::npos) ? line1 : line1.substr(0, bar);
          if (is_hex_str_of_len(saved_rev, 40)) {
            return to_lower_ascii(saved_rev);
          }
        }
      }
      return {};
    };

    auto sidecar_matches_requested_rev = [&](const fs::path& file_p, std::string_view req_rev, bool require_exact_sha) -> bool {
      const std::string want_low = to_lower_ascii(req_rev);
      const std::string want_exact(req_rev);
      for (const char* ext : {".vx_rev", ".axd_rev", ".bxd_rev"}) {
        fs::path sp = file_p;
        sp += ext;
        if (!fs::is_regular_file(sp, ec)) continue;
        std::ifstream mf(sp);
        std::string line1, line2;
        if (std::getline(mf, line1)) {
          line1 = trim_ws(line1);
          const size_t bar = line1.find('|');
          const std::string saved_rev = (bar == std::string::npos) ? line1 : line1.substr(0, bar);
          if (!saved_rev.empty() && (saved_rev == want_exact || to_lower_ascii(saved_rev) == want_low)) {
            return true;
          }
        }
        // When an immutable 40-hex commit SHA is known (`require_exact_sha == true`), NEVER accept a
        // stale file solely because its mutable `ref=<branch>` string matched!
        if (!require_exact_sha) {
          while (std::getline(mf, line2)) {
            line2 = trim_ws(line2);
            if (line2.starts_with("ref=")) {
              const std::string saved_ref = line2.substr(4);
              if (saved_ref == want_exact) return true;
            }
          }
        }
      }
      return false;
    };

    auto try_offline_fallback = [&](std::string_view verify_rev, bool require_exact_sha) -> bool {
      if (opts.force_redownload || !fs::is_directory(repo_dir, ec)) return false;
      const auto b = discover_local_bundle(repo_dir, false, false, cache_root, spec.quant_filter);
      if (b.model_path.empty()) return false;
      if (b.is_fitq && !fs::is_regular_file(repo_dir / "tokenizer.json", ec)) {
        return false;
      }
      std::vector<fs::path> check_files;
      auto push_file_or_shards = [&](const fs::path& fp) {
        if (fp.empty()) return;
        const std::string fn = vx::platform::path_to_utf8(fp.filename());
        const SplitNameInfo si = parse_split_gguf_name(fn);
        if (si.is_split && si.shard_total > 1) {
          std::error_code sec;
          for (const auto& ent : fs::directory_iterator(fp.parent_path(), sec)) {
            if (!ent.is_regular_file(sec)) continue;
            const SplitNameInfo osi = parse_split_gguf_name(vx::platform::path_to_utf8(ent.path().filename()));
            if (osi.is_split && osi.base_stem == si.base_stem && osi.shard_total == si.shard_total &&
                osi.digit_width == si.digit_width) {
              check_files.push_back(ent.path());
            }
          }
        } else {
          check_files.push_back(fp);
        }
      };
      if (b.shard_count > 1 && !b.shard_paths.empty()) {
        check_files = b.shard_paths;
      } else {
        push_file_or_shards(b.model_path);
      }
      if (b.is_fitq) check_files.push_back(repo_dir / "tokenizer.json");
      if (!b.drafter_path.empty()) push_file_or_shards(b.drafter_path);
      if (!b.vision_path.empty()) push_file_or_shards(b.vision_path);

      if (spec.explicit_revision || require_exact_sha) {
        for (const auto& cf : check_files) {
          if (!sidecar_matches_requested_rev(cf, verify_rev, require_exact_sha)) {
            return false;
          }
        }
      }
      // Enforce single-commit consistency across ALL selected files (main shards + FITQ tokenizer +
      // auto-selected drafter/vision companions) even when `/revision/<rev>` failed offline!
      std::string bundle_sha = require_exact_sha ? to_lower_ascii(verify_rev) : std::string{};
      if (bundle_sha.empty()) {
        for (const auto& cf : check_files) {
          const std::string fsha = read_sidecar_commit_sha(cf);
          if (!fsha.empty()) {
            bundle_sha = fsha;
            break;
          }
        }
      }
      if (!bundle_sha.empty()) {
        for (const auto& cf : check_files) {
          if (read_sidecar_commit_sha(cf) != bundle_sha) {
            return false;
          }
        }
      }
      if (!opts.quiet) {
        std::fprintf(stderr, "[HUB] Offline fallback: using cached bundle in '%s'\n",
                     vx::platform::path_to_utf8(repo_dir).c_str());
      }
      res.bundle = b;
      res.ok = true;
      return true;
    };

    // Pin immutable 40-hex commit SHA for the EXACT requested `@revision` / `@tag` before listing or fetching ANY shard!
    const std::string requested_rev = spec.revision.empty() ? "main" : spec.revision;
    std::string pinned_rev = requested_rev;
    bool has_immutable_rev = is_hex_str_of_len(pinned_rev, 40);
    if (!has_immutable_rev) {
      const std::string rev_url = api_base + "/api/models/" + spec.repo + "/revision/" + url_encode_hf_revision(requested_rev);
      std::string meta_json;
      int mrc = run_hf_get(rev_url, meta_json);
      if ((mrc != 0 || meta_json.empty()) && !spec.explicit_revision) {
        // Fallback for legacy/default-branch metadata endpoint ONLY when no explicit `@revision` was requested!
        const std::string meta_url = api_base + "/api/models/" + spec.repo;
        mrc = run_hf_get(meta_url, meta_json);
      }
      if (mrc == 0 && !meta_json.empty()) {
        try {
          const auto mobj = axd::server::JsonValue::parse(meta_json);
          if (mobj.is_object()) {
            if (const auto* sv = mobj.find("sha"); sv && sv->is_string() && is_hex_str_of_len(sv->str, 40)) {
              pinned_rev = to_lower_ascii(sv->str);
              has_immutable_rev = true;
            }
          }
        } catch (const std::exception&) {
        }
      }
      if (spec.explicit_revision && !has_immutable_rev) {
        if (try_offline_fallback(requested_rev, /*require_exact_sha=*/false)) return res;
        res.error = "failed resolving HuggingFace revision '@" + requested_rev + "' via '" + rev_url +
                    "' (curl rc=" + std::to_string(mrc) + ")";
        return res;
      }
    }

    const std::string api_url =
        api_base + "/api/models/" + spec.repo + "/tree/" + url_encode_hf_revision(pinned_rev) + "?recursive=1";
    std::string api_json;
    const int rc = run_hf_get(api_url, api_json);
    if (rc != 0 || api_json.empty()) {
      // Read-only safe offline fallback: when `/revision/<rev>` already resolved an immutable SHA `pinned_rev`,
      // require EVERY selected file (main + FITQ tokenizer + companions) to match `pinned_rev` exactly!
      if (try_offline_fallback(has_immutable_rev ? std::string_view(pinned_rev) : std::string_view(requested_rev),
                               /*require_exact_sha=*/has_immutable_rev)) {
        return res;
      }
      res.error = "failed querying HuggingFace API '" + api_url + "' (curl rc=" + std::to_string(rc) +
                  "). Set HF_TOKEN for gated repos or check network.";
      return res;
    }

    const auto tree = axd::server::JsonValue::parse(api_json);
    if (!tree.is_array()) {
      res.error = "unexpected response from HuggingFace API '" + api_url + "'";
      return res;
    }

    struct RemoteFile {
      std::string rpath;
      std::string local_name;
      uint64_t size = 0;
      std::string lfs_sha256;
      std::string git_oid;
    };
    std::vector<RemoteFile> model_files;
    std::vector<RemoteFile> fitq_companions;
    bool has_tokenizer_json = false;
    bool has_sha_file = false;
    RemoteFile sha_file{};

    for (const auto& item : tree.arr) {
      if (!item.is_object()) continue;
      const auto* tp = item.find("type");
      if (!tp || tp->as_string() != "file") continue;
      const auto* pp = item.find("path");
      if (!pp || !pp->is_string()) continue;
      const std::string rp = pp->str;
      if (!is_safe_remote_relpath(rp)) continue;

      uint64_t sz = 0;
      std::string lfs_sha;
      std::string git_oid;
      if (const auto* ov = item.find("oid"); ov && ov->is_string()) {
        git_oid = to_lower_ascii(ov->str);
      }
      if (const auto* lfs = item.find("lfs"); lfs && lfs->is_object()) {
        if (const auto* lsz = lfs->find("size"); lsz && lsz->is_number()) {
          sz = static_cast<uint64_t>(std::max<int64_t>(0, lsz->as_int64()));
        }
        if (const auto* loid = lfs->find("oid"); loid && loid->is_string() && is_hex_str_of_len(loid->str, 64)) {
          lfs_sha = to_lower_ascii(loid->str);
        }
      }
      if (sz == 0) {
        if (const auto* s = item.find("size"); s && s->is_number()) {
          sz = static_cast<uint64_t>(std::max<int64_t>(0, s->as_int64()));
        }
      }

      const std::string low = to_lower_ascii(rp);
      const std::string leaf_low = to_lower_ascii(remote_leaf_name(rp));
      if (low == "sha256sums.txt") {
        has_sha_file = true;
        sha_file = {rp, rp, sz, lfs_sha, git_oid};
      } else if (leaf_low.ends_with(".gguf") || leaf_low.ends_with(".fitq") || leaf_low.ends_with(".vxd")) {
        model_files.push_back({rp, rp, sz, lfs_sha, git_oid});
      } else if (low == "tokenizer.json") {
        has_tokenizer_json = true;
        fitq_companions.push_back({rp, rp, sz, lfs_sha, git_oid});
      } else if (low == "tokenizer_config.json" || low == "generation_config.json" || low == "config.json") {
        fitq_companions.push_back({rp, rp, sz, lfs_sha, git_oid});
      }
    }

    if (model_files.empty()) {
      res.error = "repository '" + spec.repo + "' contains no .gguf or .fitq files";
      return res;
    }

    std::vector<std::string> all_names;
    all_names.reserve(model_files.size());
    std::unordered_map<std::string, RemoteFile> by_name;
    for (const auto& rf : model_files) {
      all_names.push_back(rf.local_name);
      by_name[rf.local_name] = rf;
    }

    std::vector<std::string> initial_sel_names;
    std::set<std::string> filter_matched_names;
    if (!spec.quant_filter.empty()) {
      const SplitNameInfo fsi = parse_split_gguf_name(spec.quant_filter);
      const std::string fl = to_lower_ascii(spec.quant_filter);
      const std::string fstem_low = to_lower_ascii(fsi.base_stem);
      std::string avail_files;
      for (const auto& rf : model_files) {
        if (!avail_files.empty()) avail_files += ", ";
        avail_files += rf.local_name;
        const std::string low = to_lower_ascii(rf.local_name);
        bool matches_filter = false;
        if (fsi.is_split) {
          const SplitNameInfo rsi = parse_split_gguf_name(rf.local_name);
          const SplitNameInfo leaf_rsi = parse_split_gguf_name(std::string(remote_leaf_name(rf.local_name)));
          matches_filter =
              (rsi.is_split && to_lower_ascii(rsi.base_stem) == fstem_low &&
               rsi.shard_total == fsi.shard_total && rsi.digit_width == fsi.digit_width) ||
              (leaf_rsi.is_split && to_lower_ascii(leaf_rsi.base_stem) == fstem_low &&
               leaf_rsi.shard_total == fsi.shard_total && leaf_rsi.digit_width == fsi.digit_width);
        } else {
          matches_filter = (low.find(fl) != std::string::npos);
        }
        const bool is_main_preset =
            (low.find("win16g-dflash") != std::string::npos || low.find("win12g-dflash") != std::string::npos ||
             low.find("win16g_dflash") != std::string::npos || low.find("win12g_dflash") != std::string::npos);
        const bool likely_comp = ((!is_main_preset && (low.find("dflash") != std::string::npos ||
                                                       low.find("drafter") != std::string::npos)) ||
                                  low.find("mmproj") != std::string::npos ||
                                  low.find("vision") != std::string::npos || low.ends_with(".vxd"));
        if (matches_filter) {
          initial_sel_names.push_back(rf.local_name);
          filter_matched_names.insert(rf.local_name);
        } else if (likely_comp) {
          initial_sel_names.push_back(rf.local_name);
        }
      }
      if (filter_matched_names.empty()) {
        res.error = "no model file matching ':" + spec.quant_filter + "' in '" + spec.repo +
                    "' (available: " + (avail_files.empty() ? "none" : avail_files) + ")";
        return res;
      }
    } else {
      initial_sel_names = all_names;
    }

    const std::vector<std::string> expanded_names = expand_and_validate_split_selection(all_names, initial_sel_names);
    std::vector<RemoteFile> selected;
    selected.reserve(expanded_names.size() + fitq_companions.size());
    bool has_fitq_selected = false;
    for (const auto& fn : expanded_names) {
      if (ends_with_ci(fn, ".fitq")) has_fitq_selected = true;
      selected.push_back(by_name.at(fn));
    }
    // P1-4: FITQ pulls MUST include & verify `tokenizer.json` (plus optional companion JSONs) from the SAME pinned revision!
    if (has_fitq_selected) {
      if (!has_tokenizer_json) {
        res.error = "FITQ repository '" + spec.repo + "' at revision '" + pinned_rev +
                    "' is missing required 'tokenizer.json'";
        return res;
      }
      for (const auto& cf : fitq_companions) {
        selected.push_back(cf);
      }
    }

    if (!filter_matched_names.empty()) {
      std::set<std::tuple<std::string, int, int>> matched_groups;
      for (const auto& fn : filter_matched_names) {
        const SplitNameInfo si = parse_split_gguf_name(fn);
        if (si.is_split) matched_groups.insert({si.base_stem, si.shard_total, si.digit_width});
      }
      for (const auto& fn : expanded_names) {
        const SplitNameInfo si = parse_split_gguf_name(fn);
        if (si.is_split && matched_groups.count({si.base_stem, si.shard_total, si.digit_width}) > 0) {
          filter_matched_names.insert(fn);
        }
      }
    }

    std::string sha_text;
    std::unordered_map<std::string, std::string> expected_sha;
    if (has_sha_file) {
      const std::string sha_url = api_base + "/" + spec.repo + "/resolve/" + pinned_rev + "/" + sha_file.rpath;
      const int src = run_hf_get(sha_url, sha_text);
      if (src != 0) {
        res.error = "failed downloading '" + sha_url + "' (curl rc=" + std::to_string(src) + ")";
        return res;
      }
      std::istringstream sf(sha_text);
      std::string line;
      while (std::getline(sf, line)) {
        const std::string t = trim_ws(line);
        if (t.size() < 66) continue;
        const std::string hex = to_lower_ascii(t.substr(0, 64));
        if (!is_hex_str_of_len(hex, 64)) continue;
        std::string fname = trim_ws(t.substr(64));
        if (!fname.empty() && fname.front() == '*') fname.erase(fname.begin());
        if (fname.starts_with("./")) fname = fname.substr(2);
        expected_sha[fname] = hex;
      }
    }

    std::unordered_map<std::string, std::string> resolved_sha_by_name;
    for (const auto& rf : selected) {
      const auto it = expected_sha.find(rf.local_name);
      const std::string_view sum_hex = (it != expected_sha.end()) ? std::string_view(it->second) : std::string_view();
      resolved_sha_by_name[rf.local_name] =
          resolve_verified_expected_sha(sum_hex, rf.lfs_sha256, opts.verify_sha256, rf.local_name);
    }

    auto expected_sha_for = [&](const RemoteFile& rf) -> std::string {
      const auto it = resolved_sha_by_name.find(rf.local_name);
      return (it != resolved_sha_by_name.end()) ? it->second : std::string();
    };

    auto provenance_token_for = [&](const RemoteFile& rf, const std::string& exp_sha) -> std::string {
      const std::string content_id = !exp_sha.empty() ? exp_sha : (!rf.lfs_sha256.empty() ? rf.lfs_sha256 : rf.git_oid);
      if (!has_immutable_rev || content_id.empty() || rf.size == 0) return {};
      return pinned_rev + "|" + content_id + "|" + std::to_string(rf.size);
    };

    auto read_sidecar_token = [&](const fs::path& meta_p) -> std::string {
      if (!fs::is_regular_file(meta_p, ec)) return {};
      std::ifstream mf(meta_p);
      std::string saved;
      std::getline(mf, saved);
      return trim_ws(saved);
    };

    auto is_live_file_valid = [&](const RemoteFile& rf, bool announce) -> bool {
      if (opts.force_redownload) return false;
      const fs::path dst = repo_dir / vx::platform::utf8_path(rf.local_name);
      if (!fs::is_regular_file(dst, ec) || rf.size == 0 || fs::file_size(dst, ec) != rf.size) return false;
      const std::string exp = expected_sha_for(rf);
      if (!exp.empty()) {
        if (announce && !opts.quiet) {
          std::printf("[HUB] Verifying cached SHA-256: %s...\n", rf.local_name.c_str());
          std::fflush(stdout);
        }
        return sha256_file_hex(dst) == exp;
      }
      const std::string want_prov = provenance_token_for(rf, exp);
      if (want_prov.empty()) return false;
      const fs::path prov_p = repo_dir / vx::platform::utf8_path(rf.local_name + ".vx_rev");
      return read_sidecar_token(prov_p) == want_prov;
    };

    auto check_filter_main_model = [&](const std::unordered_map<std::string, fs::path>& paths_map) -> bool {
      if (spec.quant_filter.empty()) return true;
      for (const auto& fn : filter_matched_names) {
        const auto it = paths_map.find(fn);
        if (it == paths_map.end()) continue;
        if (classify_gguf_role(it->second) == GgufRole::MainModel) return true;
      }
      return false;
    };

    std::vector<fs::path> verified_selected_paths;
    verified_selected_paths.reserve(selected.size());
    for (const auto& rf : selected) {
      verified_selected_paths.push_back(repo_dir / vx::platform::utf8_path(rf.local_name));
    }

    // Pure read-only check: does `.vx_rev` already match both commit/blob token (line 1) AND ref?
    auto provenance_already_current = [&](const RemoteFile& rf) -> bool {
      const std::string exp_sha = expected_sha_for(rf);
      const std::string want_id = provenance_token_for(rf, exp_sha);
      if (want_id.empty()) return true;
      const fs::path dst = repo_dir / vx::platform::utf8_path(rf.local_name);
      const fs::path prov_dst = repo_dir / vx::platform::utf8_path(rf.local_name + ".vx_rev");
      const bool need_ref = (spec.explicit_revision && requested_rev != pinned_rev);
      const bool token_ok = (read_sidecar_token(prov_dst) == want_id);
      const bool ref_ok = !need_ref || sidecar_matches_requested_rev(dst, requested_rev, /*require_exact_sha=*/false);
      return token_ok && ref_ok;
    };

    // Build refreshed `.vx_rev` body for a file verified INSIDE RepoPullLock (never written directly —
    // always staged into `staged_swaps` and committed atomically with the entire bundle!).
    auto build_refreshed_provenance_body = [&](const RemoteFile& rf) -> std::string {
      const std::string exp_sha = expected_sha_for(rf);
      const std::string want_id = provenance_token_for(rf, exp_sha);
      if (want_id.empty()) return {};
      const fs::path prov_dst = repo_dir / vx::platform::utf8_path(rf.local_name + ".vx_rev");
      const bool need_ref = (spec.explicit_revision && requested_rev != pinned_rev);
      const bool token_ok = (read_sidecar_token(prov_dst) == want_id);
      std::vector<std::string> extra_refs;
      if (token_ok && fs::is_regular_file(prov_dst, ec)) {
        // Only preserve prior `ref=` aliases when commit SHA (line 1) stayed identical;
        // if commit moved (SHA_A -> SHA_B with same blob), discard stale aliases from SHA_A!
        std::ifstream mf(prov_dst);
        std::string l;
        bool first = true;
        while (std::getline(mf, l)) {
          l = trim_ws(l);
          if (first) { first = false; continue; }
          if (l.starts_with("ref=") && (!need_ref || l.substr(4) != requested_rev)) extra_refs.push_back(l);
        }
      }
      std::string body = want_id + "\n";
      for (const auto& er : extra_refs) body += er + "\n";
      if (need_ref) body += "ref=" + requested_rev + "\n";
      return body;
    };

    // Strict read-only fast path: zero lockfile or disk mutation ONLY when BOTH files AND provenance
    // are already current on disk. If ANY provenance refresh or download is needed, acquire
    // RepoPullLock first and re-validate ALL selected files inside the lock (P1-5 & P1-6)!
    bool fast_all_cached = false;
    bool fast_all_prov_current = true;
    std::unordered_map<std::string, fs::path> fast_cached_paths;
    if (!opts.force_redownload && fs::is_directory(repo_dir, ec)) {
      fast_all_cached = true;
      for (const auto& rf : selected) {
        if (!is_live_file_valid(rf, /*announce=*/true)) {
          fast_all_cached = false;
          break;
        }
        if (!provenance_already_current(rf)) fast_all_prov_current = false;
        fast_cached_paths[rf.local_name] = repo_dir / vx::platform::utf8_path(rf.local_name);
      }
      if (fast_all_cached && fast_all_prov_current) {
        if (!check_filter_main_model(fast_cached_paths)) {
          res.error = "files matching ':" + spec.quant_filter + "' in '" + spec.repo +
                      "' do not include a main model";
          return res;
        }
        for (const auto& rf : selected) {
          res.skipped_files.push_back(rf.local_name);
          if (!opts.quiet) {
            std::printf("[HUB] Cached: %s (%.2f MiB)\n", rf.local_name.c_str(), static_cast<double>(rf.size) / 1048576.0);
          }
        }
        res.bundle = discover_bundle_from_paths(repo_dir, verified_selected_paths, spec.quant_filter, false, false);
        res.ok = !res.bundle.model_path.empty();
        if (!res.ok) res.error = "no runnable model found in verified cached files";
        return res;
      }
    }

    // Acquire repo-wide lock BEFORE any provenance write or download. When all files were already
    // verified on disk and only provenance refresh was needed, degrade gracefully on read-only mounts.
    std::unique_ptr<RepoPullLock> repo_lock;
    if (fast_all_cached && !fast_all_prov_current) {
      try {
        repo_lock = std::make_unique<RepoPullLock>(repo_dir);
      } catch (const std::exception&) {
        if (!opts.quiet) {
          std::fprintf(stderr, "[HUB] Warning: cache appears read-only; skipped provenance refresh\n");
        }
        if (!check_filter_main_model(fast_cached_paths)) {
          res.error = "files matching ':" + spec.quant_filter + "' in '" + spec.repo +
                      "' do not include a main model";
          return res;
        }
        for (const auto& rf : selected) {
          res.skipped_files.push_back(rf.local_name);
          if (!opts.quiet) {
            std::printf("[HUB] Cached: %s (%.2f MiB)\n", rf.local_name.c_str(), static_cast<double>(rf.size) / 1048576.0);
          }
        }
        res.bundle = discover_bundle_from_paths(repo_dir, verified_selected_paths, spec.quant_filter, false, false);
        res.ok = !res.bundle.model_path.empty();
        if (!res.ok) res.error = "no runnable model found in verified cached files";
        return res;
      }
    } else {
      fs::create_directories(repo_dir, ec);
      if (ec) {
        res.error = "cannot create cache directory '" + vx::platform::path_to_utf8(repo_dir) + "': " + ec.message();
        return res;
      }
      repo_lock = std::make_unique<RepoPullLock>(repo_dir);
    }

    auto fetch_to_temp = [&](const RemoteFile& rf, const fs::path& dl_tmp, bool allow_resume) {
      fs::create_directories(dl_tmp.parent_path(), ec);
      if (!allow_resume && fs::exists(dl_tmp, ec)) fs::remove(dl_tmp, ec);
      const std::string url = api_base + "/" + spec.repo + "/resolve/" + pinned_rev + "/" + url_encode_hf_revision(rf.rpath);
      if (!opts.quiet) {
        std::printf("[HUB] Downloading %s (%.2f MiB)...\n", rf.local_name.c_str(), static_cast<double>(rf.size) / 1048576.0);
        std::fflush(stdout);
      }
      std::vector<std::string> dargs = {"-fL", "--retry", "3", "--connect-timeout", "20", "-A", ua_str};
      if (allow_resume) {
        dargs.push_back("-C");
        dargs.push_back("-");
      }
      dargs.push_back(opts.quiet ? "-sS" : "--progress-bar");
      if (!auth_cfg.empty()) {
        dargs.push_back("-K");
        dargs.push_back("-");
      }
      dargs.push_back("-o");
      dargs.push_back(vx::platform::path_to_utf8(dl_tmp));
      dargs.push_back(url);

      const int drc = run_curl_process(dargs, auth_cfg, nullptr, /*inherit_stderr=*/!opts.quiet);
      if (drc != 0) {
        vx::fail("vx dense pull: download failed for '{}' (curl rc={})", url, drc);
      }
    };

    // P1-6: ALWAYS (re-)validate ALL selected files INSIDE RepoPullLock before deciding cache hits
    // vs downloads so a concurrent pull replacing files while we waited for the lock can NEVER be
    // stamped with stale provenance!
    std::unordered_map<std::string, bool> file_valid;
    std::set<std::tuple<std::string, int, int>> split_groups_needing_update;
    std::set<std::tuple<std::string, int, int>> split_groups_missing_sha;
    for (const auto& rf : selected) {
      const bool ok = !opts.force_redownload && is_live_file_valid(rf, /*announce=*/true);
      file_valid[rf.local_name] = ok;
      const SplitNameInfo si = parse_split_gguf_name(rf.local_name);
      if (si.is_split) {
        const std::tuple<std::string, int, int> gk{si.base_stem, si.shard_total, si.digit_width};
        if (!ok) split_groups_needing_update.insert(gk);
        if (expected_sha_for(rf).empty()) split_groups_missing_sha.insert(gk);
      }
    }
    for (const auto& rf : selected) {
      const SplitNameInfo si = parse_split_gguf_name(rf.local_name);
      const std::tuple<std::string, int, int> gk{si.base_stem, si.shard_total, si.digit_width};
      if (si.is_split && split_groups_needing_update.count(gk) > 0 && split_groups_missing_sha.count(gk) > 0) {
        file_valid[rf.local_name] = false;
      }
    }

    bool any_download_needed = false;
    for (const auto& rf : selected) {
      if (!file_valid[rf.local_name]) {
        any_download_needed = true;
        const std::string exp_sha = expected_sha_for(rf);
        const std::string want_id = provenance_token_for(rf, exp_sha);
        require_verifiable_pull_identity(exp_sha, want_id, rf.local_name);
      }
    }

    auto write_staged_text_strict = [](const fs::path& tmp_p, std::string_view content, std::string_view label) {
      std::error_code dir_ec;
      if (tmp_p.has_parent_path()) fs::create_directories(tmp_p.parent_path(), dir_ec);
      std::ofstream out(tmp_p, std::ios::binary | std::ios::trunc);
      if (!out) {
        vx::fail("vx dense pull: failed creating staged {} '{}'", label, vx::platform::path_to_utf8(tmp_p));
      }
      out.write(content.data(), static_cast<std::streamsize>(content.size()));
      out.flush();
      out.close();
      if (!out) {
        std::error_code rec;
        fs::remove(tmp_p, rec);
        vx::fail("vx dense pull: failed writing staged {} '{}'", label, vx::platform::path_to_utf8(tmp_p));
      }
    };

    // RAII guard ensures staged metadata temp files (`.vx_rev.vx_dl`, `SHA256SUMS.txt.vx_dl`) are
    // removed if any later download or verification fails, leaving live cache files untouched!
    struct StagedMetaGuard {
      std::vector<fs::path> temps;
      bool committed = false;
      ~StagedMetaGuard() {
        if (committed) return;
        std::error_code rec;
        for (const auto& p : temps) fs::remove(p, rec);
      }
    } meta_guard;

    std::vector<std::pair<fs::path, fs::path>> staged_swaps;
    std::vector<fs::path> staged_removals;
    std::vector<fs::path> temp_meta_files;
    std::unordered_map<std::string, fs::path> staged_or_live_path;

    // Provenance-only refresh path (all selected files re-verified valid inside RepoPullLock!):
    // Stage ALL `.vx_rev` refreshes together and commit atomically (degrading gracefully if read-only).
    if (!any_download_needed) {
      for (const auto& rf : selected) {
        staged_or_live_path[rf.local_name] = repo_dir / vx::platform::utf8_path(rf.local_name);
      }
      if (!check_filter_main_model(staged_or_live_path)) {
        res.error = "files matching ':" + spec.quant_filter + "' in '" + spec.repo +
                    "' do not include a main model (header check failed)";
        return res;
      }
      try {
        for (const auto& rf : selected) {
          if (provenance_already_current(rf)) continue;
          const std::string body = build_refreshed_provenance_body(rf);
          if (body.empty()) continue;
          const fs::path prov_dst = repo_dir / vx::platform::utf8_path(rf.local_name + ".vx_rev");
          const fs::path prov_tmp = repo_dir / vx::platform::utf8_path(rf.local_name + ".vx_rev.vx_dl");
          write_staged_text_strict(prov_tmp, body, "provenance sidecar");
          meta_guard.temps.push_back(prov_tmp);
          staged_swaps.emplace_back(prov_tmp, prov_dst);
        }
        if (!staged_swaps.empty()) {
          commit_staged_files_atomic(staged_swaps, {});
          meta_guard.committed = true;
        }
      } catch (const std::exception&) {
        if (!opts.quiet) {
          std::fprintf(stderr, "[HUB] Warning: cache appears read-only; skipped provenance refresh\n");
        }
      }
      for (const auto& rf : selected) {
        res.skipped_files.push_back(rf.local_name);
        if (!opts.quiet) {
          std::printf("[HUB] Cached: %s (%.2f MiB)\n", rf.local_name.c_str(), static_cast<double>(rf.size) / 1048576.0);
        }
      }
      res.bundle = discover_bundle_from_paths(repo_dir, verified_selected_paths, spec.quant_filter, false, false);
      res.ok = !res.bundle.model_path.empty();
      if (!res.ok) res.error = "no runnable model found in verified cached files";
      return res;
    }

    if (has_sha_file) {
      const fs::path sha_dst = repo_dir / vx::platform::utf8_path(sha_file.local_name);
      const fs::path sha_tmp = repo_dir / vx::platform::utf8_path(sha_file.local_name + ".vx_dl");
      write_staged_text_strict(sha_tmp, sha_text, "SHA256SUMS.txt");
      meta_guard.temps.push_back(sha_tmp);
      staged_swaps.emplace_back(sha_tmp, sha_dst);
    }

    for (const auto& rf : selected) {
      const fs::path dst = repo_dir / vx::platform::utf8_path(rf.local_name);
      const std::string exp_sha = expected_sha_for(rf);
      const bool has_expected_sha = !exp_sha.empty();

      if (file_valid[rf.local_name]) {
        // P1-5: Stage cache-hit `.vx_rev` refresh into `staged_swaps` instead of mutating live
        // `.vx_rev` early, so a later file download failure leaves the existing cache 100% intact!
        if (!provenance_already_current(rf)) {
          const std::string body = build_refreshed_provenance_body(rf);
          if (!body.empty()) {
            const fs::path prov_dst = repo_dir / vx::platform::utf8_path(rf.local_name + ".vx_rev");
            const fs::path prov_tmp = repo_dir / vx::platform::utf8_path(rf.local_name + ".vx_rev.vx_dl");
            write_staged_text_strict(prov_tmp, body, "provenance sidecar");
            meta_guard.temps.push_back(prov_tmp);
            staged_swaps.emplace_back(prov_tmp, prov_dst);
          }
        }
        res.skipped_files.push_back(rf.local_name);
        if (!opts.quiet) {
          std::printf("[HUB] Cached: %s (%.2f MiB)\n", rf.local_name.c_str(), static_cast<double>(rf.size) / 1048576.0);
        }
        staged_or_live_path[rf.local_name] = dst;
        continue;
      }

      const fs::path dl_tmp = repo_dir / vx::platform::utf8_path(rf.local_name + ".vx_dl");
      const fs::path dl_meta = repo_dir / vx::platform::utf8_path(rf.local_name + ".vx_dl.meta");
      if (dl_tmp.has_parent_path()) fs::create_directories(dl_tmp.parent_path(), ec);
      const std::string want_id = provenance_token_for(rf, exp_sha);
      const bool meta_matches = !want_id.empty() && (read_sidecar_token(dl_meta) == want_id);

      bool already_staged_ok = false;
      bool can_resume = false;
      if (fs::is_regular_file(dl_tmp, ec)) {
        const uint64_t tmp_sz = fs::file_size(dl_tmp, ec);
        if (rf.size > 0 && tmp_sz == rf.size && has_expected_sha && sha256_file_hex(dl_tmp) == exp_sha) {
          already_staged_ok = true;
        } else if (meta_matches && has_expected_sha && rf.size > 0 && tmp_sz > 0 && tmp_sz < rf.size) {
          can_resume = true;
        } else {
          fs::remove(dl_tmp, ec);
          fs::remove(dl_meta, ec);
        }
      }

      if (!already_staged_ok) {
        if (!want_id.empty()) {
          std::ofstream mf(dl_meta, std::ios::binary | std::ios::trunc);
          if (mf) {
            mf << want_id << "\n";
            mf.flush();
            mf.close();
          }
          if (!mf) fs::remove(dl_meta, ec);
        } else {
          fs::remove(dl_meta, ec);
        }
        fetch_to_temp(rf, dl_tmp, /*allow_resume=*/can_resume);
        if (rf.size > 0) {
          const uint64_t got_sz = fs::file_size(dl_tmp, ec);
          if (ec || got_sz != rf.size) {
            fs::remove(dl_tmp, ec);
            fs::remove(dl_meta, ec);
            vx::fail("vx dense pull: size mismatch on '{}' (expected {} bytes, got {}); previous cached files preserved",
                     rf.local_name, rf.size, got_sz);
          }
        }
        if (has_expected_sha) {
          if (!opts.quiet) {
            std::printf("[HUB] Verifying SHA-256: %s...\n", rf.local_name.c_str());
            std::fflush(stdout);
          }
          const std::string got = sha256_file_hex(dl_tmp);
          if (got != exp_sha) {
            fs::remove(dl_tmp, ec);
            fs::remove(dl_meta, ec);
            vx::fail("vx dense pull: SHA-256 mismatch on '{}' (expected {}, got {}); previous cached files preserved",
                     rf.local_name, exp_sha, got);
          }
        }
      }

      res.downloaded_files.push_back(rf.local_name);
      staged_swaps.emplace_back(dl_tmp, dst);
      const fs::path prov_dst = repo_dir / vx::platform::utf8_path(rf.local_name + ".vx_rev");
      if (!want_id.empty()) {
        const fs::path prov_tmp = repo_dir / vx::platform::utf8_path(rf.local_name + ".vx_rev.vx_dl");
        std::string prov_body = want_id + "\n";
        if (spec.explicit_revision && requested_rev != pinned_rev) {
          prov_body += "ref=" + requested_rev + "\n";
        }
        write_staged_text_strict(prov_tmp, prov_body, "provenance sidecar");
        meta_guard.temps.push_back(prov_tmp);
        staged_swaps.emplace_back(prov_tmp, prov_dst);
      } else {
        staged_removals.push_back(prov_dst);
      }
      temp_meta_files.push_back(dl_meta);
      staged_or_live_path[rf.local_name] = dl_tmp;
    }

    if (!check_filter_main_model(staged_or_live_path)) {
      for (const auto& [tmp_p, dst_p] : staged_swaps) {
        (void)dst_p;
        fs::remove(tmp_p, ec);
      }
      for (const auto& mp : temp_meta_files) fs::remove(mp, ec);
      res.error = "files matching ':" + spec.quant_filter + "' in '" + spec.repo +
                  "' do not include a main model (header check failed)";
      return res;
    }

    commit_staged_files_atomic(staged_swaps, staged_removals);
    meta_guard.committed = true;
    for (const auto& mp : temp_meta_files) fs::remove(mp, ec);

    res.bundle = discover_bundle_from_paths(repo_dir, verified_selected_paths, spec.quant_filter, false, false);
    res.ok = !res.bundle.model_path.empty();
    if (!res.ok) res.error = "no runnable model found after pull";
    return res;
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
    return res;
  }
}

std::string sha256_file_hex(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  Sha256Ctx ctx;
  std::vector<uint8_t> buf(1u << 20);
  while (in) {
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    const auto got = in.gcount();
    if (got > 0) ctx.update(buf.data(), static_cast<size_t>(got));
  }
  return ctx.finish_hex();
}

bool load_config_file(const std::filesystem::path& path,
                      std::map<std::string, std::string>& out_kv,
                      std::string& err_out) {
  out_kv.clear();
  err_out.clear();
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    err_out = "cannot open config file '" + vx::platform::path_to_utf8(path) + "'";
    return false;
  }
  std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const std::string trimmed = trim_ws(content);
  if (trimmed.empty()) return true;

  const std::string ext = to_lower_ascii(vx::platform::path_to_utf8(path.extension()));
  const bool is_json = (ext == ".json") || (trimmed.front() == '{');
  if (is_json) {
    try {
      const auto jv = axd::server::JsonValue::parse(trimmed);
      if (!jv.is_object()) {
        err_out = "JSON config root must be an object";
        return false;
      }
      auto ingest_obj = [&](const axd::server::JsonValue& obj, auto&& self) -> void {
        for (const auto& [k, v] : obj.obj) {
          if (v.is_object()) {
            self(v, self);
            continue;
          }
          const std::string nk = normalize_cfg_key(k);
          if (v.is_string()) out_kv[nk] = v.str;
          else if (v.is_bool()) out_kv[nk] = v.b ? "true" : "false";
          else if (v.is_number()) out_kv[nk] = v.is_int ? std::to_string(v.i64) : std::to_string(v.num);
          else if (v.is_array()) {
            std::string joined;
            for (size_t i = 0; i < v.arr.size(); ++i) {
              if (i > 0) joined += ",";
              const auto& el = v.arr[i];
              if (el.is_string()) joined += el.str;
              else if (el.is_number()) joined += el.is_int ? std::to_string(el.i64) : std::to_string(el.num);
              else if (el.is_bool()) joined += el.b ? "true" : "false";
            }
            out_kv[nk] = joined;
          }
        }
      };
      ingest_obj(jv, ingest_obj);
      return true;
    } catch (const std::exception& e) {
      err_out = std::string("invalid JSON config: ") + e.what();
      return false;
    }
  }

  // TOML / INI (`key = value`, `[section]`, `# comment`, flat arrays)
  size_t pos = 0;
  int line_no = 0;
  while (pos < content.size()) {
    size_t nl = content.find('\n', pos);
    if (nl == std::string::npos) nl = content.size();
    std::string line = content.substr(pos, nl - pos);
    pos = (nl < content.size()) ? (nl + 1) : content.size();
    ++line_no;
    if (!line.empty() && line.back() == '\r') line.pop_back();

    bool in_dq = false, in_sq = false, esc = false;
    for (size_t i = 0; i < line.size(); ++i) {
      if (esc) { esc = false; continue; }
      if (in_dq && line[i] == '\\') { esc = true; continue; }
      if (line[i] == '"' && !in_sq) in_dq = !in_dq;
      else if (line[i] == '\'' && !in_dq) in_sq = !in_sq;
      else if (line[i] == '#' && !in_dq && !in_sq) {
        line.resize(i);
        break;
      }
    }
    line = trim_ws(line);
    if (line.empty()) continue;
    if (line.front() == '[' && line.back() == ']') continue;
    const size_t eq = line.find('=');
    if (eq == std::string::npos) {
      err_out = "TOML syntax error at line " + std::to_string(line_no) + ": expected 'key = value'";
      return false;
    }
    const std::string k = normalize_cfg_key(line.substr(0, eq));
    std::string v = trim_ws(line.substr(eq + 1));
    if (k.empty()) {
      err_out = "TOML syntax error at line " + std::to_string(line_no) + ": empty key";
      return false;
    }
    auto unquote = [](std::string_view sv) -> std::string {
      std::string s = trim_ws(sv);
      if (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
        std::string res;
        res.reserve(s.size() - 2);
        for (size_t i = 1; i + 1 < s.size(); ++i) {
          if (s[i] == '\\' && i + 2 < s.size()) {
            const char nx = s[++i];
            if (nx == 'n') res.push_back('\n');
            else if (nx == 't') res.push_back('\t');
            else if (nx == 'r') res.push_back('\r');
            else res.push_back(nx);
          } else {
            res.push_back(s[i]);
          }
        }
        return res;
      }
      if (s.size() >= 2 && s.front() == '\'' && s.back() == '\'') {
        return s.substr(1, s.size() - 2);
      }
      return s;
    };
    if (v.size() >= 2 && v.front() == '[' && v.back() == ']') {
      std::string inner = v.substr(1, v.size() - 2);
      std::string joined;
      size_t p = 0;
      while (p < inner.size()) {
        size_t cm = inner.find(',', p);
        if (cm == std::string::npos) cm = inner.size();
        const std::string tok = unquote(std::string_view(inner).substr(p, cm - p));
        if (!tok.empty()) {
          if (!joined.empty()) joined += ",";
          joined += tok;
        }
        p = (cm < inner.size()) ? (cm + 1) : inner.size();
      }
      v = joined;
    } else {
      v = unquote(v);
    }
    out_kv[k] = v;
  }
  return true;
}

int parse_strict_int_flag(std::string_view raw, const char* flag_name) {
  const std::string s = trim_ws(raw);
  if (s.empty()) throw std::runtime_error(std::string(flag_name) + ": empty integer value");
  size_t parsed = 0;
  long long v = 0;
  try {
    v = std::stoll(s, &parsed);
  } catch (const std::exception&) {
    throw std::runtime_error(std::string(flag_name) + ": invalid integer '" + std::string(raw) + "'");
  }
  if (parsed != s.size()) {
    throw std::runtime_error(std::string(flag_name) + ": invalid integer '" + std::string(raw) + "'");
  }
  if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
    throw std::runtime_error(std::string(flag_name) + ": integer out of range '" + std::string(raw) + "'");
  }
  return static_cast<int>(v);
}

double parse_strict_double_flag(std::string_view raw, const char* flag_name) {
  const std::string s = trim_ws(raw);
  if (s.empty()) throw std::runtime_error(std::string(flag_name) + ": empty numeric value");
  size_t parsed = 0;
  double v = 0.0;
  try {
    v = std::stod(s, &parsed);
  } catch (const std::exception&) {
    throw std::runtime_error(std::string(flag_name) + ": invalid number '" + std::string(raw) + "'");
  }
  if (parsed != s.size() || !std::isfinite(v)) {
    throw std::runtime_error(std::string(flag_name) + ": invalid number '" + std::string(raw) + "'");
  }
  return v;
}

bool parse_ctx_flag(std::string_view raw, int& out_ctx, bool& out_auto, std::string& err_out) {
  err_out.clear();
  const std::string low = to_lower_ascii(trim_ws(raw));
  if (low == "auto") {
    out_auto = true;
    out_ctx = 32768;
    return true;
  }
  out_auto = false;
  try {
    const int v = parse_strict_int_flag(raw, "--ctx");
    if (v < 128 || v > 4194304) {
      err_out = "--ctx must be 'auto' or in [128, 4194304] (got " + std::to_string(v) + ")";
      return false;
    }
    out_ctx = v;
    return true;
  } catch (const std::exception& e) {
    err_out = e.what();
    return false;
  }
}

bool parse_tensor_split_flag(std::string_view raw,
                             std::vector<double>& out_weights,
                             bool& out_auto,
                             std::string& err_out) {
  out_weights.clear();
  err_out.clear();
  const std::string low = to_lower_ascii(trim_ws(raw));
  if (low.empty() || low == "auto") {
    out_auto = true;
    return true;
  }
  out_auto = false;
  std::vector<double> vals;
  size_t pos = 0;
  while (pos <= low.size()) {
    size_t sep = low.find_first_of(",:", pos);
    if (sep == std::string::npos) sep = low.size();
    const std::string tok = trim_ws(low.substr(pos, sep - pos));
    if (tok.empty()) {
      err_out = "--tensor-split: empty ratio entry in '" + std::string(raw) + "'";
      return false;
    }
    try {
      const double w = parse_strict_double_flag(tok, "--tensor-split");
      if (w <= 0.0) {
        err_out = "--tensor-split weights must be positive";
        return false;
      }
      vals.push_back(w);
    } catch (const std::exception& e) {
      err_out = e.what();
      return false;
    }
    if (sep == low.size()) break;
    pos = sep + 1;
  }
  if (vals.size() < 2) {
    err_out = "--tensor-split: expected 'auto' or at least 2 positive weights (e.g. '75,25' or '70:30')";
    return false;
  }
  double sum = 0.0;
  for (double v : vals) sum += v;
  out_weights.reserve(vals.size());
  for (double v : vals) out_weights.push_back(v / sum);
  return true;
}

size_t levenshtein_distance(std::string_view a, std::string_view b) {
  const size_t n = a.size();
  const size_t m = b.size();
  if (n == 0) return m;
  if (m == 0) return n;
  // Optimal String Alignment (Damerau-Levenshtein) so adjacent transpositions (`--prot` -> `--port`) cost 1.
  std::vector<size_t> prev2(m + 1, 0), prev(m + 1, 0), cur(m + 1, 0);
  for (size_t j = 0; j <= m; ++j) prev[j] = j;
  for (size_t i = 1; i <= n; ++i) {
    cur[0] = i;
    for (size_t j = 1; j <= m; ++j) {
      const size_t cost = (a[i - 1] == b[j - 1]) ? 0u : 1u;
      size_t best = std::min({prev[j] + 1u, cur[j - 1] + 1u, prev[j - 1] + cost});
      if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]) {
        best = std::min(best, prev2[j - 2] + 1u);
      }
      cur[j] = best;
    }
    prev2.swap(prev);
    prev.swap(cur);
  }
  return prev[m];
}

std::string suggest_closest_flag(std::string_view unknown,
                                 const std::vector<std::string>& known,
                                 size_t max_dist) {
  std::string best;
  size_t best_d = max_dist + 1u;
  const std::string unk_lo = to_lower_ascii(unknown);
  for (const auto& cand : known) {
    const size_t d = levenshtein_distance(unk_lo, to_lower_ascii(cand));
    if (d < best_d) {
      best_d = d;
      best = cand;
    }
  }
  return (best_d <= max_dist) ? best : std::string();
}

std::string format_bytes(uint64_t bytes) {
  char buf[64];
  constexpr double kKiB = 1024.0;
  constexpr double kMiB = kKiB * 1024.0;
  constexpr double kGiB = kMiB * 1024.0;
  if (bytes >= static_cast<uint64_t>(kGiB)) {
    std::snprintf(buf, sizeof(buf), "%.2f GB", static_cast<double>(bytes) / kGiB);
  } else if (bytes >= static_cast<uint64_t>(kMiB)) {
    std::snprintf(buf, sizeof(buf), "%.1f MB", static_cast<double>(bytes) / kMiB);
  } else if (bytes >= static_cast<uint64_t>(kKiB)) {
    std::snprintf(buf, sizeof(buf), "%.1f KB", static_cast<double>(bytes) / kKiB);
  } else {
    std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
  }
  return buf;
}

}  // namespace axd::cli
