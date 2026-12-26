#include "serve/bundle_discovery.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <nlohmann/json.hpp>

#include "ds41/ds41_sidecar_select.h"
#include "gguf/gguf.h"
#include "platform/platform.h"
#include "spec/dmtp_policy.h"
#if defined(CX_ENABLE_DS41)
#include "ds41/vxds_format.h"
#endif

#ifndef CX_BRAND_NAME
#define CX_BRAND_NAME "CUDAXceed"
#endif
#ifndef CX_BRAND_SLUG
#define CX_BRAND_SLUG "cudaxceed"
#endif

namespace vx::serve {

namespace fs = std::filesystem;

namespace {

std::string to_lower_ascii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    out.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c));
  }
  return out;
}

// P0-1 (R13): Platform-consistent same-directory stem/ID collision key (case-insensitive on Windows NTFS/FAT,
// case-preserving on POSIX) so `M.gguf` (blocked) + `m.fitq` (runnable) collide cleanly on Windows!
std::string stem_collision_key(std::string_view s) {
#if defined(_WIN32)
  return to_lower_ascii(s);
#else
  return std::string(s);
#endif
}

std::string trim_ws(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  return std::string(s);
}

std::string normalize_key(std::string_view key) {
  std::string out;
  out.reserve(key.size());
  for (unsigned char c : key) {
    if (c == '_') out.push_back('-');
    else if (c >= 'A' && c <= 'Z') out.push_back(static_cast<char>(c - 'A' + 'a'));
    else out.push_back(static_cast<char>(c));
  }
  return out;
}

bool ends_with_ci(std::string_view s, std::string_view suf) {
  if (s.size() < suf.size()) return false;
  return to_lower_ascii(s.substr(s.size() - suf.size())) == to_lower_ascii(suf);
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

fs::path resolve_existing_dir_canonical(const fs::path& raw, std::string* err_out = nullptr) {
  std::error_code ec;
  if (raw.empty() || !fs::is_directory(raw, ec)) return {};
  const fs::path canon = fs::canonical(raw, ec);
  if (ec || canon.empty()) {
    if (err_out) {
      *err_out = "cannot resolve canonical directory '" + vx::platform::path_to_utf8(raw) + "': " + ec.message();
      return {};
    }
    return strip_trailing_separators(raw);
  }
  return strip_trailing_separators(canon);
}

std::string dir_label_for_model_id(const fs::path& dir) {
  const fs::path clean = strip_trailing_separators(dir);
  const std::string fn = vx::platform::path_to_utf8(clean.filename());
  if (fn.empty() || fn == "." || fn == "..") return {};
  return fn;
}

// Relative directory label under canonical root using forward slashes ("" when `dir == canon_root`).
std::string relative_dir_label(const fs::path& dir, const fs::path& canon_root) {
  const fs::path d = strip_trailing_separators(dir);
  const fs::path r = strip_trailing_separators(canon_root);
  if (d.empty() || r.empty()) return {};
  std::error_code ec;
  if (d == r || (fs::equivalent(d, r, ec) && !ec)) return {};
  ec.clear();
  const fs::path rel = fs::relative(d, r, ec);
  if (ec || rel.empty()) return dir_label_for_model_id(d);
  std::string out;
  for (const auto& part : rel) {
    const std::string s = vx::platform::path_to_utf8(part);
    if (s.empty() || s == "." || s == "..") continue;
    if (!out.empty()) out.push_back('/');
    out += s;
  }
  return out;
}

// Fail-closed check for POSIX symlinks and Windows symlinks / NTFS directory junctions / reparse points.
bool is_symlink_or_reparse_point(const fs::path& p) {
  std::error_code ec;
  const fs::file_status st = fs::symlink_status(p, ec);
  if (ec) return true;
  if (fs::is_symlink(st)) return true;
#if defined(_WIN32)
  const DWORD attrs = GetFileAttributesW(p.c_str());
  if (attrs == INVALID_FILE_ATTRIBUTES) return true;
  if ((attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) return true;
#endif
  return false;
}

// Path-component prefix check on canonicalized paths (`canon_cand` strictly inside `canon_root`, or equal if `allow_equal`).
bool is_canonical_within_root(const fs::path& canon_cand, const fs::path& canon_root, bool allow_equal = false) {
  const fs::path c = strip_trailing_separators(canon_cand);
  const fs::path r = strip_trailing_separators(canon_root);
  if (c.empty() || r.empty()) return false;
  std::error_code ec;
  if (c == r || (fs::equivalent(c, r, ec) && !ec)) return allow_equal;

  size_t r_len = 0;
  for (auto it = r.begin(); it != r.end(); ++it) ++r_len;
  size_t c_len = 0;
  fs::path prefix;
  for (auto it = c.begin(); it != c.end(); ++it) {
    ++c_len;
    if (c_len <= r_len) prefix /= *it;
  }
  if (c_len < r_len) return false;
  if (c_len == r_len) {
    ec.clear();
    return allow_equal && (c == r || (fs::equivalent(c, r, ec) && !ec));
  }
  ec.clear();
  return prefix == r || (fs::equivalent(prefix, r, ec) && !ec);
}

// Strict cache containment guard (P0-1):
// 1. Inspects `symlink_status` (+ Win32 FILE_ATTRIBUTE_REPARSE_POINT) on `cand` AND EVERY ancestor
//    directory component from `cand.parent_path()` up to `canon_root`.
// 2. Canonicalizes `cand.parent_path()` and verifies component-prefix containment within `canon_root`.
// 3. Canonicalizes `cand` and verifies strict component-prefix containment within `canon_root`.
bool is_strictly_inside_canonical_root(const fs::path& cand, const fs::path& canon_root) {
  const fs::path r = strip_trailing_separators(canon_root);
  const fs::path clean_cand = strip_trailing_separators(cand);
  if (clean_cand.empty() || r.empty()) return false;
  if (is_symlink_or_reparse_point(clean_cand)) return false;

  std::error_code eq_ec;
  if (clean_cand == r || (fs::equivalent(clean_cand, r, eq_ec) && !eq_ec)) return false;

  if (!clean_cand.has_parent_path()) return false;
  fs::path cur = strip_trailing_separators(clean_cand.parent_path());
  bool reached_root = false;
  while (!cur.empty()) {
    if (cur == r) {
      reached_root = true;
      break;
    }
    if (is_symlink_or_reparse_point(cur)) return false;
    std::error_code ec;
    if (fs::equivalent(cur, r, ec) && !ec) {
      reached_root = true;
      break;
    }
    if (!cur.has_parent_path() || cur.parent_path() == cur) break;
    cur = strip_trailing_separators(cur.parent_path());
  }
  if (!reached_root) return false;

  std::error_code ec;
  const fs::path parent = strip_trailing_separators(clean_cand.parent_path());
  const fs::path canon_parent = fs::canonical(parent, ec);
  if (ec || !is_canonical_within_root(canon_parent, r, /*allow_equal=*/true)) return false;

  ec.clear();
  const fs::path canon_cand = fs::canonical(clean_cand, ec);
  if (ec || !is_canonical_within_root(canon_cand, r, /*allow_equal=*/false)) return false;
  return true;
}

// Verify an entire directory tree contains no symlinks/junctions/reparse points before `fs::remove_all`.
bool dir_tree_safe_to_remove(const fs::path& dir, const fs::path& canon_root) {
  if (!is_strictly_inside_canonical_root(dir, canon_root)) return false;
  std::vector<fs::path> stack;
  stack.push_back(strip_trailing_separators(dir));
  while (!stack.empty()) {
    const fs::path cur = std::move(stack.back());
    stack.pop_back();
    std::error_code ec;
    for (const auto& ent : fs::directory_iterator(cur, ec)) {
      if (ec) return false;
      const fs::path ep = ent.path();
      if (is_symlink_or_reparse_point(ep)) return false;
      const fs::file_status st = fs::symlink_status(ep, ec);
      if (ec) return false;
      if (st.type() == fs::file_type::directory) {
        stack.push_back(ep);
      }
    }
    if (ec) return false;
  }
  return true;
}

struct SplitShardInfo {
  bool is_split = false;
  bool standard_gguf_digits = false;  // True when 4-6 matching digits (standard vx::gguf::ModelFiles::open convention)
  std::string base_stem;
  std::string of_sep = "-of-";        // Original "-of-" / "-OF-" token for canonical shard-1 synthesis
  int idx_digits = 5;
  int total_digits = 5;
  int shard_idx = 1;
  int shard_total = 1;
};

// Reconstruct canonical shard-1 stem from any remaining shard's `(base_stem, idx_digits, total_digits, shard_total)`
// so missing shard #1 (e.g. only `core-00002-of-00002.gguf` remains) still reserves `core-00001-of-00002` (R10 P0-1)!
std::string synthesize_shard1_stem(const std::string& base_stem,
                                   int idx_digits,
                                   int total_digits,
                                   int shard_total,
                                   const std::string& of_sep = "-of-") {
  auto zero_pad = [](int val, int width) -> std::string {
    std::string s = std::to_string(std::max(1, val));
    const size_t w = static_cast<size_t>(std::max(1, width));
    if (s.size() < w) s.insert(0, w - s.size(), '0');
    return s;
  };
  const std::string sep = of_sep.empty() ? std::string("-of-") : of_sep;
  return base_stem + "-" + zero_pad(1, idx_digits) + sep + zero_pad(shard_total, total_digits);
}

// Unified 1-9 digit split GGUF filename parser mirroring `src/ds41/vxds_format.cpp:121-157` (P1-4):
// accepts short DS41 shard indices like `core-01-of-02.gguf` as well as standard 4-6 digit names,
// while still marking out-of-range shard indices (e.g. `00003-of-00002`) as `is_split=true` so
// callers flag the group inconsistent instead of leaking an invalid shard as a standalone model.
SplitShardInfo parse_split_gguf_name(std::string_view fname) {
  SplitShardInfo info;
  if (fname.size() <= 5 || !ends_with_ci(fname, ".gguf")) return info;
  const std::string base(fname.substr(0, fname.size() - 5));
  const std::string base_lo = to_lower_ascii(base);
  const size_t of_pos = base_lo.rfind("-of-");
  if (of_pos == std::string::npos || of_pos < 2) return info;

  const std::string cnt_str = base_lo.substr(of_pos + 4);
  if (cnt_str.empty() || cnt_str.size() > 9) return info;
  uint64_t cnt_v = 0;
  for (char c : cnt_str) {
    if (c < '0' || c > '9') return info;
    cnt_v = cnt_v * 10 + static_cast<uint64_t>(c - '0');
  }
  if (cnt_v == 0 || cnt_v > 100000) return info;

  const size_t dash_pos = base_lo.rfind('-', of_pos - 1);
  if (dash_pos == std::string::npos || dash_pos == 0) return info;
  const std::string idx_str = base_lo.substr(dash_pos + 1, of_pos - (dash_pos + 1));
  if (idx_str.empty() || idx_str.size() > 9) return info;
  uint64_t idx_v = 0;
  for (char c : idx_str) {
    if (c < '0' || c > '9') return info;
    idx_v = idx_v * 10 + static_cast<uint64_t>(c - '0');
  }
  if (idx_v > 1000000) return info;

  info.is_split = true;
  info.standard_gguf_digits =
      (idx_str.size() >= 4 && idx_str.size() <= 6 && idx_str.size() == cnt_str.size());
  info.base_stem = base.substr(0, dash_pos);
  info.of_sep = base.substr(of_pos, 4);
  info.idx_digits = static_cast<int>(idx_str.size());
  info.total_digits = static_cast<int>(cnt_str.size());
  info.shard_idx = static_cast<int>(idx_v);
  info.shard_total = static_cast<int>(cnt_v);
  return info;
}

// P1-2 (R10 + R11): Full SafeTensors JSON header + tensor `data_offsets` bounds validation mirroring
// `src/ds41/vxds_format.cpp:1985-2058` — validates 8-byte little-endian header length, JSON object structure,
// dtype/shape, and `0 <= begin <= end <= file_size - 8 - header_len` (rejecting Git LFS pointers, corrupt
// headers, and truncated weight payloads without mapping or reading weights!).
bool is_valid_safetensors_header(const fs::path& p, std::string* err_out = nullptr) {
  std::error_code ec;
  const uint64_t fsz = fs::file_size(p, ec);
  if (ec || fsz < 10) {
    if (err_out) *err_out = "empty or truncated safetensors file";
    return false;
  }
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) {
    if (err_out) *err_out = "cannot open safetensors file";
    return false;
  }
  unsigned char len_bytes[8] = {};
  if (!ifs.read(reinterpret_cast<char*>(len_bytes), 8)) {
    if (err_out) *err_out = "failed reading safetensors header length";
    return false;
  }
  uint64_t hdr_len = 0;
  for (int i = 0; i < 8; ++i) {
    hdr_len |= (static_cast<uint64_t>(len_bytes[i]) << (8 * i));
  }
  if (hdr_len < 2 || hdr_len > (128ull << 20) || hdr_len > fsz - 8) {
    if (err_out) *err_out = "corrupt safetensors header length (possible Git LFS pointer or truncated shard)";
    return false;
  }
  const uint64_t data_bytes = fsz - 8 - hdr_len;
  std::string hdr(static_cast<size_t>(hdr_len), '\0');
  if (!ifs.read(hdr.data(), static_cast<std::streamsize>(hdr_len))) {
    if (err_out) *err_out = "failed reading safetensors JSON header";
    return false;
  }
  size_t pos = 0;
  while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\t' || hdr[pos] == '\r' || hdr[pos] == '\n')) ++pos;
  if (pos >= hdr.size() || hdr[pos] != '{') {
    if (err_out) *err_out = "invalid safetensors JSON header (missing '{')";
    return false;
  }
  auto parse_u64 = [](const nlohmann::json& v, uint64_t& out) -> bool {
    if (v.is_boolean()) return false;
    if (v.is_number_unsigned()) {
      out = v.get<uint64_t>();
      return true;
    }
    if (v.is_number_integer()) {
      const int64_t sv = v.get<int64_t>();
      if (sv < 0) return false;
      out = static_cast<uint64_t>(sv);
      return true;
    }
    return false;
  };
  try {
    const auto j = nlohmann::json::parse(hdr);
    if (!j.is_object()) {
      if (err_out) *err_out = "safetensors JSON header is not an object";
      return false;
    }
    for (const auto& [tname, tval] : j.items()) {
      if (tname == "__metadata__") continue;
      if (!tval.is_object()) {
        if (err_out) *err_out = "corrupt safetensors tensor entry '" + tname + "'";
        return false;
      }
      if (!tval.contains("dtype") || !tval["dtype"].is_string() || tval["dtype"].get<std::string>().empty()) {
        if (err_out) *err_out = "missing or invalid safetensors dtype on '" + tname + "'";
        return false;
      }
      // P1-4 (R12): Enforce exact DS41 supported SafeTensors dtype whitelist mirroring `vxds_format.cpp:514-532`!
      const std::string dt_str = tval["dtype"].get<std::string>();
      const bool supported_dt =
          (dt_str == "F32" || dt_str == "F16" || dt_str == "BF16" || dt_str == "F8_E4M3" ||
           dt_str == "F8_E8M0" || dt_str == "I32" || dt_str == "I64" || dt_str == "I8" || dt_str == "U8");
      if (!supported_dt) {
        if (err_out) *err_out = "unsupported safetensors dtype '" + dt_str + "' on '" + tname + "'";
        return false;
      }
      if (!tval.contains("shape") || !tval["shape"].is_array()) {
        if (err_out) *err_out = "missing or invalid safetensors shape on '" + tname + "'";
        return false;
      }
      for (const auto& dv : tval["shape"]) {
        uint64_t dim = 0;
        if (!parse_u64(dv, dim)) {
          if (err_out) *err_out = "invalid safetensors shape dimension on '" + tname + "'";
          return false;
        }
      }
      if (!tval.contains("data_offsets") || !tval["data_offsets"].is_array() || tval["data_offsets"].size() != 2) {
        if (err_out) *err_out = "missing or invalid safetensors data_offsets on '" + tname + "'";
        return false;
      }
      uint64_t off_beg = 0, off_end = 0;
      if (!parse_u64(tval["data_offsets"][0], off_beg) || !parse_u64(tval["data_offsets"][1], off_end)) {
        if (err_out) *err_out = "invalid safetensors data_offsets values on '" + tname + "'";
        return false;
      }
      if (off_end < off_beg || off_end > data_bytes) {
        if (err_out) *err_out = "safetensors data_offsets out of bounds on '" + tname + "'";
        return false;
      }
    }
  } catch (const std::exception& e) {
    if (err_out) *err_out = std::string("corrupt safetensors JSON header: ") + e.what();
    return false;
  }
  return true;
}

bool is_git_lfs_pointer_file(const fs::path& p) {
  std::error_code ec;
  const uint64_t fsz = fs::file_size(p, ec);
  if (ec || fsz == 0 || fsz > 1024) return false;
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) return false;
  std::string pref(64, '\0');
  ifs.read(pref.data(), static_cast<std::streamsize>(pref.size()));
  pref.resize(static_cast<size_t>(ifs.gcount()));
  return pref.rfind("version https://git-lfs.github.com/spec/", 0) == 0;
}

bool is_ds41_aux_gguf_filename(std::string_view fname) {
  const std::string lo = to_lower_ascii(fname);
  if (!ends_with_ci(lo, ".gguf")) return false;
  return lo.find("dspark") != std::string::npos ||
         lo.find("engram") != std::string::npos ||
         lo.find("vision") != std::string::npos ||
         lo.find("mmproj") != std::string::npos;
}

std::string read_small_text_prefix(const fs::path& p, size_t max_bytes = 65536) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return {};
  std::string buf(max_bytes, '\0');
  f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
  buf.resize(static_cast<size_t>(f.gcount()));
  // P1-3 (R13): Strip optional leading UTF-8 BOM (EF BB BF) consistently with `vxds_format.cpp` JsonCur.
  if (buf.size() >= 3 &&
      static_cast<unsigned char>(buf[0]) == 0xEF &&
      static_cast<unsigned char>(buf[1]) == 0xBB &&
      static_cast<unsigned char>(buf[2]) == 0xBF) {
    buf.erase(0, 3);
  }
  return buf;
}

struct GgufSplitMetaPeek {
  bool has_gguf_magic = false;     // File starts with "GGUF" magic bytes
  bool header_valid = false;       // 24-byte header + KV section parsed cleanly (independent of tensor payload!)
  bool full_shard_valid = false;   // Full `vx::gguf::read_shard` (including tensor payload bounds) succeeded
  bool valid_gguf = false;         // `header_valid && full_shard_valid`
  std::string arch;                // Lowercased `general.architecture` (readable even if tensor payload is truncated!)
  std::string general_type;        // Lowercased `general.type`
  bool has_split_count = false;
  uint32_t split_count = 0;
  bool has_split_no = false;
  uint32_t split_no = 0;
};

// P1-3: Header-only GGUF metadata reader separated from full shard tensor-payload validation!
// Reads `general.architecture`, `general.type`, `split.count`, `split.no` directly from the GGUF header/KV
// table via `std::ifstream` so truncated tensor payloads NEVER hide `general.architecture == "deepseek_v41"`.
// Active in BOTH `CX_ENABLE_DS41=ON` and `CX_ENABLE_DS41=OFF` builds!
GgufSplitMetaPeek peek_gguf_split_meta(const fs::path& p, bool check_full_shard = true) {
  GgufSplitMetaPeek m;
  if (!ends_with_ci(vx::platform::path_to_utf8(p.filename()), ".gguf")) return m;

  std::error_code sz_ec;
  const uint64_t file_size = fs::file_size(p, sz_ec);
  if (sz_ec || file_size < 4) return m;

  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) return m;
  char magic[4] = {};
  if (!ifs.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) return m;
  m.has_gguf_magic = true;
  if (file_size < 24) return m;

  uint64_t pos = 4;
  auto read_exact = [&](void* dst, uint64_t n) -> bool {
    if (n > file_size - pos) return false;
    if (!ifs.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n))) return false;
    pos += n;
    return true;
  };
  auto skip_bytes = [&](uint64_t n) -> bool {
    if (n > file_size - pos) return false;
    pos += n;
    if (n <= 4096) {
      ifs.ignore(static_cast<std::streamsize>(n));
    } else {
      ifs.seekg(static_cast<std::streamoff>(pos), std::ios::beg);
    }
    return static_cast<bool>(ifs);
  };
  auto r_u8 = [&](uint8_t* v) -> bool { return read_exact(v, 1); };
  auto r_i8 = [&](int8_t* v) -> bool { return read_exact(v, 1); };
  auto r_u16 = [&](uint16_t* v) -> bool { return read_exact(v, 2); };
  auto r_i16 = [&](int16_t* v) -> bool { return read_exact(v, 2); };
  auto r_u32 = [&](uint32_t* v) -> bool { return read_exact(v, 4); };
  auto r_i32 = [&](int32_t* v) -> bool { return read_exact(v, 4); };
  auto r_u64 = [&](uint64_t* v) -> bool { return read_exact(v, 8); };
  auto r_i64 = [&](int64_t* v) -> bool { return read_exact(v, 8); };
  auto r_u32_kv = [&](uint32_t vt, uint32_t* val) -> bool {
    switch (vt) {
      case 0: { uint8_t v = 0; if (!r_u8(&v)) return false; *val = v; return true; }
      case 1: { int8_t v = 0; if (!r_i8(&v) || v < 0) return false; *val = static_cast<uint32_t>(v); return true; }
      case 2: { uint16_t v = 0; if (!r_u16(&v)) return false; *val = v; return true; }
      case 3: { int16_t v = 0; if (!r_i16(&v) || v < 0) return false; *val = static_cast<uint32_t>(v); return true; }
      case 4: return r_u32(val);
      case 5: { int32_t v = 0; if (!r_i32(&v) || v < 0) return false; *val = static_cast<uint32_t>(v); return true; }
      case 10: { uint64_t v = 0; if (!r_u64(&v) || v > 0xFFFFFFFFull) return false; *val = static_cast<uint32_t>(v); return true; }
      case 11: { int64_t v = 0; if (!r_i64(&v) || v < 0 || v > 0xFFFFFFFFll) return false; *val = static_cast<uint32_t>(v); return true; }
      default: return false;
    }
  };
  auto r_str = [&](std::string* s) -> bool {
    uint64_t len = 0;
    if (!r_u64(&len) || len > (64ull << 20) || len > file_size - pos) return false;
    s->resize(static_cast<size_t>(len));
    if (len == 0) return true;
    return read_exact(s->data(), len);
  };
  auto skip_val = [&](auto& self, uint32_t vt) -> bool {
    switch (vt) {
      case 0: case 1: case 7: return skip_bytes(1);
      case 2: case 3: return skip_bytes(2);
      case 4: case 5: case 6: return skip_bytes(4);
      case 10: case 11: case 12: return skip_bytes(8);
      case 8: {
        uint64_t len = 0;
        if (!r_u64(&len) || len > (64ull << 20)) return false;
        return skip_bytes(len);
      }
      case 9: {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!r_u32(&et) || !r_u64(&cnt) || cnt > (16ull << 20)) return false;
        if (et == 0 || et == 1 || et == 7) return skip_bytes(cnt);
        if (et == 2 || et == 3) return (cnt <= (file_size - pos) / 2) && skip_bytes(cnt * 2);
        if (et == 4 || et == 5 || et == 6) return (cnt <= (file_size - pos) / 4) && skip_bytes(cnt * 4);
        if (et >= 10 && et <= 12) return (cnt <= (file_size - pos) / 8) && skip_bytes(cnt * 8);
        for (uint64_t i = 0; i < cnt; ++i) {
          if (!self(self, et)) return false;
        }
        return true;
      }
      default: return false;
    }
  };

  uint32_t ver = 0;
  uint64_t n_tensors = 0;
  uint64_t n_kv = 0;
  if (!r_u32(&ver) || !r_u64(&n_tensors) || !r_u64(&n_kv)) return m;
  if (ver < 2 || ver > 3 || n_kv > (1ull << 20)) return m;

  bool kv_ok = true;
  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string k;
    uint32_t vt = 0;
    if (!r_str(&k) || !r_u32(&vt)) {
      kv_ok = false;
      break;
    }
    if (k == "general.architecture" && vt == 8) {
      std::string s;
      if (!r_str(&s)) { kv_ok = false; break; }
      m.arch = to_lower_ascii(s);
    } else if (k == "general.type" && vt == 8) {
      std::string s;
      if (!r_str(&s)) { kv_ok = false; break; }
      m.general_type = to_lower_ascii(s);
    } else if (k == "split.count") {
      uint32_t v = 0;
      if (!r_u32_kv(vt, &v)) { kv_ok = false; break; }
      m.has_split_count = true;
      m.split_count = v;
    } else if (k == "split.no") {
      uint32_t v = 0;
      if (!r_u32_kv(vt, &v)) { kv_ok = false; break; }
      m.has_split_no = true;
      m.split_no = v;
    } else {
      if (!skip_val(skip_val, vt)) { kv_ok = false; break; }
    }
  }
  if (!kv_ok) return m;
  m.header_valid = true;

  if (check_full_shard) {
    try {
      (void)vx::gguf::read_shard(p, 0);
      m.full_shard_valid = true;
    } catch (const std::exception&) {
      m.full_shard_valid = false;
    }
    m.valid_gguf = m.header_valid && m.full_shard_valid;
  } else {
    m.valid_gguf = m.header_valid;
  }
  return m;
}

// Mirrors `src/ds41/vxds_format.cpp:576-602` independently of `CX_ENABLE_DS41`:
// Verifies shard completeness `1..shard_total`, valid GGUF header + full shard tensor bounds on every shard,
// rejects ANY non-DS41 architecture (e.g. `qwen35moe` paired with `deepseek_v41`), and checks `split.count`/`split.no`.
bool validate_ds41_split_shards(const std::string& stem,
                                int shard_total,
                                const std::map<int, fs::path>& shards_by_idx,
                                bool filename_inconsistent,
                                std::string& err_out) {
  if (filename_inconsistent || shard_total < 1 ||
      static_cast<int>(shards_by_idx.size()) != shard_total ||
      shards_by_idx.empty() || shards_by_idx.begin()->first != 1 ||
      shards_by_idx.rbegin()->first != shard_total) {
    int missing_idx = 1;
    for (int idx = 1; idx <= shard_total; ++idx) {
      if (!shards_by_idx.count(idx)) {
        missing_idx = idx;
        break;
      }
    }
    err_out = "incomplete DS41 split GGUF set '" + stem + "': missing or duplicate shard " +
              std::to_string(missing_idx) + " of " + std::to_string(shard_total);
    return false;
  }
  bool any_ds41_arch = false;
  for (int idx = 1; idx <= shard_total; ++idx) {
    const fs::path& sp = shards_by_idx.at(idx);
    const GgufSplitMetaPeek meta = peek_gguf_split_meta(sp, /*check_full_shard=*/true);
    if (!meta.header_valid || !meta.full_shard_valid) {
      err_out = "invalid or truncated GGUF split shard: " + vx::platform::path_to_utf8(sp.filename());
      return false;
    }
    if (!meta.arch.empty()) {
      if (meta.arch.rfind("deepseek_v41", 0) != 0) {
        err_out = "incompatible GGUF general.architecture '" + meta.arch + "' in " +
                  vx::platform::path_to_utf8(sp.filename()) + " (expected deepseek_v41*)";
        return false;
      }
      any_ds41_arch = true;
    }
    if (meta.has_split_count && meta.split_count != static_cast<uint32_t>(shard_total)) {
      err_out = "GGUF split.count mismatch in " + vx::platform::path_to_utf8(sp.filename()) +
                ": header has " + std::to_string(meta.split_count) + ", filename expects " +
                std::to_string(shard_total);
      return false;
    }
    if (meta.has_split_no && meta.split_no != static_cast<uint32_t>(idx - 1)) {
      err_out = "GGUF split.no mismatch in " + vx::platform::path_to_utf8(sp.filename()) +
                ": header has " + std::to_string(meta.split_no) + ", expected " +
                std::to_string(idx - 1);
      return false;
    }
  }
  if (!any_ds41_arch) {
    err_out = "DS41 split GGUF set '" + stem + "' has no shard declaring deepseek_v41 architecture";
    return false;
  }
  return true;
}

// P1-2 (R9): Single shared split-GGUF validator used by BOTH discovery (`scan_runnable_entries_in_dir`)
// and deletion (`remove_cached_serve_model`): requires EVERY shard to pass `header_valid && full_shard_valid`
// (rejecting 0-byte files, Git-LFS pointers, and truncated payloads with ZERO `has_gguf_magic` bypass!).
bool validate_split_gguf_group(const std::string& stem,
                               int shard_total,
                               const std::map<int, fs::path>& shards_by_idx,
                               bool filename_inconsistent,
                               bool all_standard_gguf_digits,
                               std::string& err_out) {
  if (filename_inconsistent || shard_total < 1 ||
      static_cast<int>(shards_by_idx.size()) != shard_total ||
      shards_by_idx.empty() || shards_by_idx.begin()->first != 1 ||
      shards_by_idx.rbegin()->first != shard_total) {
    int missing_idx = 1;
    for (int idx = 1; idx <= shard_total; ++idx) {
      if (!shards_by_idx.count(idx)) {
        missing_idx = idx;
        break;
      }
    }
    err_out = "incomplete or inconsistent split GGUF set '" + stem + "': missing or duplicate shard " +
              std::to_string(missing_idx) + " of " + std::to_string(shard_total);
    return false;
  }
  bool any_ds41_shard = false;
  for (int idx = 1; idx <= shard_total; ++idx) {
    const fs::path& sp = shards_by_idx.at(idx);
    const GgufSplitMetaPeek meta = peek_gguf_split_meta(sp, /*check_full_shard=*/true);
    if (!meta.header_valid || !meta.full_shard_valid) {
      err_out = "invalid, empty, or truncated GGUF split shard: " + vx::platform::path_to_utf8(sp.filename());
      return false;
    }
    if (meta.arch.rfind("deepseek_v41", 0) == 0) any_ds41_shard = true;
  }
  if (!all_standard_gguf_digits && !any_ds41_shard) {
    err_out = "non-standard split GGUF digit width for non-DS41 model '" + stem + "'";
    return false;
  }
  if (any_ds41_shard) {
    return validate_ds41_split_shards(stem, shard_total, shards_by_idx, false, err_out);
  }
  return true;
}

std::string peek_gguf_kv_string(const fs::path& p, std::string_view key, bool* out_valid_gguf = nullptr) {
  if (out_valid_gguf) *out_valid_gguf = false;
  if (!ends_with_ci(vx::platform::path_to_utf8(p.filename()), ".gguf")) return {};
  if (key == "general.architecture" || key == "general.type") {
    const GgufSplitMetaPeek m = peek_gguf_split_meta(p, /*check_full_shard=*/false);
    if (out_valid_gguf) *out_valid_gguf = m.header_valid;
    if (!m.header_valid) return {};
    return (key == "general.architecture") ? m.arch : m.general_type;
  }
  try {
    const auto sh = vx::gguf::read_shard(p, 0);
    if (out_valid_gguf) *out_valid_gguf = true;
    for (const auto& [kk, vv] : sh.kv) {
      if (kk == key && vv.type == vx::gguf::ValueType::STRING) {
        return to_lower_ascii(vv.s);
      }
    }
  } catch (const std::exception&) {
  }
  return {};
}

int peek_gguf_hidden_size(const fs::path& p, const std::string& arch_hint) {
  if (!ends_with_ci(vx::platform::path_to_utf8(p.filename()), ".gguf")) return 0;
  try {
    const auto sh = vx::gguf::read_shard(p, 0);
    std::string arch = arch_hint;
    for (const auto& [kk, vv] : sh.kv) {
      if (kk == "general.architecture" && vv.type == vx::gguf::ValueType::STRING && !vv.s.empty()) {
        arch = to_lower_ascii(vv.s);
        break;
      }
    }
    const std::string exact_key = arch.empty() ? std::string() : (arch + ".embedding_length");
    int fallback_embd = 0;
    for (const auto& [kk, vv] : sh.kv) {
      if (!vv.is_int()) continue;
      if (!exact_key.empty() && kk == exact_key) {
        const int64_t v = vv.as_int();
        if (v > 0 && v < 1000000) return static_cast<int>(v);
      }
      if (kk.ends_with(".embedding_length") && kk.rfind("clip.", 0) != 0 && kk.rfind("vision.", 0) != 0 &&
          kk.find("_vision.") == std::string::npos) {
        const int64_t v = vv.as_int();
        if (v > 0 && v < 1000000) fallback_embd = static_cast<int>(v);
      }
    }
    return fallback_embd;
  } catch (const std::exception&) {
  }
  return 0;
}

int peek_mmproj_projection_dim(const vx::gguf::Shard& sh) {
  auto find_int = [&](std::string_view key) -> int {
    for (const auto& [kk, vv] : sh.kv) {
      if (kk == key && vv.is_int()) {
        const int64_t v = vv.as_int();
        if (v > 0 && v < 1000000) return static_cast<int>(v);
      }
    }
    return 0;
  };
  if (int v = find_int("gemma4_vision.text_hidden_size"); v > 0) return v;
  if (int v = find_int("clip.vision.text_hidden_size"); v > 0) return v;
  if (int v = find_int("clip.vision.projection_dim"); v > 0) return v;
  if (int v = find_int("clip.projection_dim"); v > 0) return v;
  if (int v = find_int("vision.projection_dim"); v > 0) return v;
  for (const auto& t : sh.tensors) {
    if ((t.name == "mm.projection.weight" || t.name == "mm.input_projection.weight" || t.name == "mm.2.weight") &&
        t.shape.size() >= 2 && t.shape[1] > 0 && t.shape[1] < 1000000) {
      return static_cast<int>(t.shape[1]);
    }
  }
  return 0;
}

std::string detect_main_model_arch_hint(const fs::path& main_model) {
  bool valid_gguf = false;
  const std::string arch = peek_gguf_kv_string(main_model, "general.architecture", &valid_gguf);
  if (!arch.empty()) return arch;
  const std::string fn = to_lower_ascii(vx::platform::path_to_utf8(main_model.filename()));
  if (fn.find("mistral5") != std::string::npos || fn.find("mistral-5") != std::string::npos ||
      fn.find("mistral_5") != std::string::npos || fn.find("nemochonk") != std::string::npos) {
    return "mistral5";
  }
  if (fn.find("gemma4") != std::string::npos || fn.find("gemma-4") != std::string::npos ||
      fn.find("gemma_4") != std::string::npos) {
    return "gemma4";
  }
  if (fn.find("deepseek_v41") != std::string::npos || fn.find("deepseek-v4.1") != std::string::npos ||
      fn.find("ds41") != std::string::npos) {
    return "deepseek_v41";
  }
  if (fn.find("qwen") != std::string::npos) return "qwen";
  return {};
}

bool is_text_only_architecture(std::string_view arch) {
  return arch.find("mistral5") != std::string_view::npos ||
         arch.find("nemochonk") != std::string_view::npos ||
         arch.find("deepseek_v41") != std::string_view::npos;
}

bool names_share_model_prefix(std::string_view main_stem, std::string_view sidecar_name) {
  const std::string m = to_lower_ascii(main_stem);
  const std::string s = to_lower_ascii(sidecar_name);
  auto first_token = [](const std::string& x) -> std::string {
    const size_t sep = x.find_first_of("-_.");
    return (sep == std::string::npos) ? x : x.substr(0, sep);
  };
  const std::string mt = first_token(m);
  if (mt.size() < 3) return false;
  return s.find(mt) != std::string::npos;
}

bool is_vision_compatible_with_main(const fs::path& main_model,
                                    const std::string& main_arch,
                                    const fs::path& mmproj_path,
                                    int main_model_count_in_dir) {
  if (is_text_only_architecture(main_arch)) return false;
  const std::string main_stem = vx::platform::path_to_utf8(main_model.stem());
  const std::string mm_name = to_lower_ascii(vx::platform::path_to_utf8(mmproj_path.filename()));
  if (main_model_count_in_dir > 1 && !names_share_model_prefix(main_stem, mm_name)) {
    return false;
  }
  try {
    const auto sh = vx::gguf::read_shard(mmproj_path, 0);
    std::string proj_arch, proj_type, proj_name;
    bool has_clip_or_vis = false;
    for (const auto& [kk, vv] : sh.kv) {
      if (kk.rfind("clip.", 0) == 0 || kk.rfind("vision.", 0) == 0 || kk.rfind("mm.", 0) == 0) {
        has_clip_or_vis = true;
      }
      if (vv.type == vx::gguf::ValueType::STRING) {
        if (kk == "general.architecture") proj_arch = to_lower_ascii(vv.s);
        else if (kk == "clip.projector_type") proj_type = to_lower_ascii(vv.s);
        else if (kk == "general.name") proj_name = to_lower_ascii(vv.s);
      }
    }
    for (const auto& t : sh.tensors) {
      if (t.name.rfind("v.", 0) == 0 || t.name.rfind("mm.", 0) == 0 || t.name.rfind("vision.", 0) == 0) {
        has_clip_or_vis = true;
        break;
      }
    }
    if (!has_clip_or_vis && !proj_arch.empty() && proj_arch != "clip") return false;
    // P1-2: Verify projection dimension matches target text model hidden size (prevents attaching e.g. 2560 mmproj to 2048 Qwen).
    const int main_hidden = peek_gguf_hidden_size(main_model, main_arch);
    const int proj_dim = peek_mmproj_projection_dim(sh);
    if (main_hidden > 0 && proj_dim > 0 && proj_dim != main_hidden) {
      return false;
    }
    const std::string sig = proj_type + " " + proj_name + " " + mm_name;
    if (main_arch.find("qwen") != std::string::npos) {
      const bool looks_other =
          (sig.find("gemma") != std::string::npos || sig.find("pixtral") != std::string::npos ||
           sig.find("mistral") != std::string::npos || sig.find("minicpm") != std::string::npos) &&
          (sig.find("qwen") == std::string::npos);
      if (looks_other) return false;
    } else if (main_arch.find("gemma") != std::string::npos) {
      const bool looks_other =
          (sig.find("qwen") != std::string::npos || sig.find("pixtral") != std::string::npos ||
           sig.find("mistral") != std::string::npos) &&
          (sig.find("gemma") == std::string::npos);
      if (looks_other) return false;
    }
  } catch (const std::exception&) {
    // Synthetic / non-GGUF test file: fall back to filename family checks.
    if (main_arch.find("qwen") != std::string::npos &&
        (mm_name.find("gemma") != std::string::npos || mm_name.find("mistral") != std::string::npos)) {
      return false;
    }
    if (main_arch.find("gemma") != std::string::npos &&
        (mm_name.find("qwen") != std::string::npos || mm_name.find("mistral") != std::string::npos)) {
      return false;
    }
  }
  return true;
}

bool is_drafter_compatible_with_main(const fs::path& main_model,
                                     const std::string& main_arch,
                                     const fs::path& drafter_path,
                                     bool is_hf_dflash,
                                     int main_model_count_in_dir) {
  const std::string main_stem = vx::platform::path_to_utf8(main_model.stem());
  const std::string dr_name = to_lower_ascii(vx::platform::path_to_utf8(drafter_path.filename()));
  if (main_model_count_in_dir > 1 && !names_share_model_prefix(main_stem, dr_name)) {
    return false;
  }
  if (main_arch.find("mistral5") != std::string::npos || main_arch.find("nemochonk") != std::string::npos) {
    // Mistral 5 uses embedded MTP, not external Qwen .vxd or HF DFlash dirs.
    if (ends_with_ci(dr_name, ".vxd") || is_hf_dflash) return false;
  }
  const int main_hidden = peek_gguf_hidden_size(main_model, main_arch);
  if (main_arch.find("gemma") != std::string::npos) {
    // Gemma 4 supports DFlash GGUF and HF SafeTensors DFlash dirs (gemma4_engine.cu:744-768), NOT Qwen .vxd.
    if (ends_with_ci(dr_name, ".vxd")) return false;
    if (is_hf_dflash) {
      // P1-4: Mirror gemma4_dflash.cu `is_dflash_safetensors_dir()` + `parse_spec_from_json_file()` + `n_embd` check!
      std::error_code gec;
      if (!fs::is_regular_file(drafter_path / "config.json", gec) ||
          !fs::is_regular_file(drafter_path / "model.safetensors", gec)) {
        return false;
      }
      const std::string raw = read_small_text_prefix(drafter_path / "config.json", 65536);
      if (raw.empty()) return false;
      const std::string cfg_lo = to_lower_ascii(raw);
      if (cfg_lo.find("gemma") == std::string::npos &&
          (cfg_lo.find("qwen") != std::string::npos || cfg_lo.find("llama") != std::string::npos ||
           cfg_lo.find("mistral") != std::string::npos || cfg_lo.find("deepseek") != std::string::npos)) {
        return false;
      }
      try {
        const auto j = nlohmann::json::parse(raw);
        if (!j.is_object()) return false;
        const nlohmann::json* df_cfg =
            (j.contains("dflash_config") && j["dflash_config"].is_object()) ? &j["dflash_config"] : nullptr;
        bool has_g4_marker = false;
        if (df_cfg && df_cfg->contains("target_layer_ids") && (*df_cfg)["target_layer_ids"].is_array() &&
            !(*df_cfg)["target_layer_ids"].empty()) {
          has_g4_marker = true;
        }
        if (!has_g4_marker && j.contains("architectures") && j["architectures"].is_array()) {
          for (const auto& a : j["architectures"]) {
            if (a.is_string() && a.get<std::string>().find("DFlash") != std::string::npos) {
              has_g4_marker = true;
              break;
            }
          }
        }
        if (!has_g4_marker) return false;
        const nlohmann::json* tids = nullptr;
        if (df_cfg && df_cfg->contains("target_layer_ids") && (*df_cfg)["target_layer_ids"].is_array()) {
          tids = &(*df_cfg)["target_layer_ids"];
        } else if (j.contains("target_layer_ids") && j["target_layer_ids"].is_array()) {
          tids = &j["target_layer_ids"];
        }
        if (!tids || tids->empty()) return false;
        for (const auto& v : *tids) {
          if (!v.is_number_integer()) return false;
        }
        int df_hidden = 2816;
        if (df_cfg && df_cfg->contains("hidden_size") && (*df_cfg)["hidden_size"].is_number_integer()) {
          df_hidden = (*df_cfg)["hidden_size"].get<int>();
        } else if (j.contains("hidden_size") && j["hidden_size"].is_number_integer()) {
          df_hidden = j["hidden_size"].get<int>();
        }
        if (main_hidden > 0 && df_hidden != main_hidden) return false;
      } catch (const std::exception&) {
        return false;
      }
    }
    return true;
  }
  if (is_hf_dflash) {
    const std::string raw = read_small_text_prefix(drafter_path / "config.json", 65536);
    const std::string cfg = to_lower_ascii(raw);
    if (!cfg.empty() && !main_arch.empty()) {
      if (main_arch.find("qwen") != std::string::npos &&
          cfg.find("qwen") == std::string::npos &&
          (cfg.find("llama") != std::string::npos || cfg.find("mistral") != std::string::npos ||
           cfg.find("gemma") != std::string::npos || cfg.find("deepseek") != std::string::npos)) {
        return false;
      }
    }
    if (main_hidden > 0) {
      // P1-3: Share the exact checkpoint shape parser from `spec/dmtp_policy.h` with the CUDA loader's actual
      // default hidden_size (`2560` per `dflash2_engine.cuh:50-53`, NEVER `main_hidden`!), so a DFlash2 checkpoint
      // omitting `hidden_size` next to a 2048 Qwen model resolves 2560 != 2048 and is cleanly rejected!
      const auto shape = vx::spec::dflash2::read_checkpoint_shape(
          vx::platform::path_to_utf8(drafter_path), /*fallback_hidden=*/2560);
      if (!shape.loaded_from_file) return false;
      if (shape.hidden_size != main_hidden) return false;
    }
  }
  return true;
}

bool is_vision_filename(std::string_view fname) {
  const std::string lo = to_lower_ascii(fname);
  return ends_with_ci(lo, ".gguf") &&
         (lo.find("mmproj") != std::string::npos || lo.find("vision_proj") != std::string::npos ||
          lo.find("vision-proj") != std::string::npos);
}

bool is_vision_gguf_file(const fs::path& p, std::string_view fname) {
  if (is_vision_filename(fname)) return true;
  if (!ends_with_ci(fname, ".gguf")) return false;
  try {
    const auto sh = vx::gguf::read_shard(p, 0);
    for (const auto& [kk, vv] : sh.kv) {
      if (kk == "general.architecture" && vv.type == vx::gguf::ValueType::STRING) {
        const std::string al = to_lower_ascii(vv.s);
        if (al == "clip" || al.ends_with("_vision") || al.ends_with("-vision") ||
            al.find("mmproj") != std::string::npos) {
          return true;
        }
      }
      if (kk == "clip.projector_type" || kk == "clip.has_vision_encoder") {
        return true;
      }
    }
  } catch (const std::exception&) {
  }
  return false;
}

bool is_drafter_filename(std::string_view fname) {
  const std::string lo = to_lower_ascii(fname);
  if (ends_with_ci(lo, ".vxd")) return true;
  if (!ends_with_ci(lo, ".gguf")) return false;
  const bool is_main_preset =
      (lo.find("win16g-dflash") != std::string::npos || lo.find("win12g-dflash") != std::string::npos ||
       lo.find("win16g_dflash") != std::string::npos || lo.find("win12g_dflash") != std::string::npos);
  if (is_main_preset) return false;
  return lo.find("dflash") != std::string::npos || lo.find("drafter") != std::string::npos ||
         lo.find("-draft") != std::string::npos || lo.find("_draft") != std::string::npos ||
         lo.find("mtp") != std::string::npos;
}

bool is_lora_filename_or_header(const fs::path& p, std::string_view fname) {
  const std::string lo = to_lower_ascii(fname);
  if (!ends_with_ci(lo, ".gguf")) return false;
  try {
    const auto sh = vx::gguf::read_shard(p, 0);
    for (const auto& [kk, vv] : sh.kv) {
      if (kk == "general.type" && vv.type == vx::gguf::ValueType::STRING && to_lower_ascii(vv.s) == "adapter") {
        return true;
      }
      if (kk == "adapter.type" || kk == "adapter.lora.alpha") return true;
    }
    return false;
  } catch (const std::exception&) {
  }
  return lo.find("lora") != std::string::npos;
}

bool is_hf_dflash_dir(const fs::path& dir) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return false;
  const std::string dname = to_lower_ascii(vx::platform::path_to_utf8(dir.filename()));
  if (dname.find("dflash") == std::string::npos && dname.find("drafter") == std::string::npos) return false;
  if (!fs::is_regular_file(dir / "config.json", ec)) return false;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (entry.is_regular_file(ec) && ends_with_ci(vx::platform::path_to_utf8(entry.path().filename()), ".safetensors")) {
      return true;
    }
  }
  return false;
}

// P1-1 (R19): Delegate BOTH positive and negative `config.json` classification to the single canonical
// structural validator in `ds41_sidecar_select.h` shared identically with `vxds_format.cpp`!
bool dir_has_verified_ds41_config_json(const fs::path& dir) {
  return vx::ds41::sidecar::dir_has_verified_ds41_config(dir);
}

bool dir_has_explicit_non_ds41_config_json(const fs::path& dir) {
  return vx::ds41::sidecar::dir_has_explicit_non_ds41_config(dir);
}

// P0-2 + P1-1 (R12) + P0-3 (R13/R15): Independent SafeTensors index reference scanner — parses ALL
// `*.safetensors.index.json` files in `dir` (including `model.safetensors.index.json`) regardless of whether
// `dir` has DS41 `config.json`, `manifest.json`, or `.vxds`, returning all verified canonical referenced shard
// paths (including in-root symlinks/junctions resolved to their canonical regular file!). Keeps collecting all
// P0-3 (R15) + P0-1/P0-2/P0-3 (R16): Inspect ONE `*.safetensors.index.json` file (`idx_p`) inside `dir`.
// Resolves every `weight_map` relative reference (`dir / fn`, matching `vxds_format.cpp:1795`) canonically:
//   - Regular files whose canonical path stays inside `bound_root` (or `extra_ref_root`) — INCLUDING in-cache
//     relative paths like `../B/shared.safetensors` or internal symlinks/junctions — are appended to `out_files`.
//   - Returns `false` (fail-closed) whenever the index cannot be parsed, has a malformed/empty `weight_map`,
//     or references any absolute, escaping, dangling `..`, or unverifiable path!
bool collect_single_safetensors_index_refs(const fs::path& idx_p,
                                           const fs::path& dir,
                                           std::vector<fs::path>& out_files,
                                           const fs::path* allowed_root = nullptr,
                                           const fs::path* extra_ref_root = nullptr) {
  std::error_code ec;
  if (!fs::is_regular_file(idx_p, ec) || ec) return true;
  out_files.push_back(idx_p);
  const fs::path canon_dir = resolve_existing_dir_canonical(dir);
  if (canon_dir.empty()) return false;
  const fs::path& bound_root = (allowed_root && !allowed_root->empty()) ? *allowed_root : canon_dir;
  const std::string raw = read_small_text_prefix(idx_p, 16 * 1024 * 1024);
  if (raw.empty()) return false;
  bool all_ok = true;
  try {
    const auto j = nlohmann::json::parse(raw);
    if (!j.is_object() || !j.contains("weight_map") || !j["weight_map"].is_object()) {
      return false;
    }
    std::set<std::string> uniq_refs;
    for (const auto& [k, v] : j["weight_map"].items()) {
      (void)k;
      if (!v.is_string() || v.get<std::string>().empty()) {
        all_ok = false;
        continue;
      }
      uniq_refs.insert(v.get<std::string>());
    }
    for (const auto& sh_ref : uniq_refs) {
      std::string rel = trim_ws(sh_ref);
      while (rel.starts_with("./") || rel.starts_with(".\\")) rel.erase(0, 2);
      const fs::path rel_p = vx::platform::utf8_path(rel);
      const bool is_abs = rel.empty() || rel_p.is_absolute() || (rel.size() >= 2 && rel[1] == ':');
      if (is_abs) {
        all_ok = false;  // Fail-closed: absolute reference cannot be trusted without verification!
        continue;
      }
      bool has_dotdot = false;
      for (const auto& comp : rel_p) {
        if (comp == "..") { has_dotdot = true; break; }
      }

      const fs::path sp = dir / rel_p;
      if (has_dotdot) {
        // P0-3 (R16): `vxds_format.cpp:1795` opens `base_dir / fn`, which legitimately loads in-cache
        // cross-sibling paths like `../B/shared.safetensors`. Canonicalize and protect any regular file
        // strictly inside `bound_root` or `extra_ref_root`; fail-closed on dangling or escaping paths!
        std::error_code cec;
        const fs::path canon_sp = fs::canonical(sp, cec);
        std::error_code fec;
        if (cec || canon_sp.empty() || !fs::is_regular_file(canon_sp, fec) || fec) {
          all_ok = false;
          continue;
        }
        const bool within_allowed =
            is_canonical_within_root(canon_sp, bound_root, /*allow_equal=*/false) ||
            (extra_ref_root && !extra_ref_root->empty() &&
             is_canonical_within_root(canon_sp, *extra_ref_root, /*allow_equal=*/false));
        if (!within_allowed) {
          all_ok = false;
          continue;
        }
        out_files.push_back(canon_sp);
        continue;
      }

      fs::path cur_walk = dir;
      bool any_reparse = false;
      bool missing_non_reparse = false;
      bool walk_io_err = false;
      for (const auto& comp : rel_p) {
        cur_walk /= comp;
        std::error_code stec;
        const fs::file_status st = fs::symlink_status(cur_walk, stec);
        if (stec) {
          if (st.type() == fs::file_type::not_found || stec == std::errc::no_such_file_or_directory) {
            missing_non_reparse = true;
            break;
          }
          walk_io_err = true;
          break;
        }
        if (st.type() == fs::file_type::not_found) {
          missing_non_reparse = true;
          break;
        }
        if (fs::is_symlink(st) || is_symlink_or_reparse_point(cur_walk)) {
          any_reparse = true;
          break;
        }
      }
      if (walk_io_err) {
        all_ok = false;
        continue;
      }
      if (any_reparse) {
        std::error_code cec;
        const fs::path canon_sp = fs::canonical(sp, cec);
        if (cec || canon_sp.empty()) {
          all_ok = false;  // Dangling or unreadable symlink/junction -> fail-closed!
          continue;
        }
        std::error_code fec;
        if (!fs::is_regular_file(canon_sp, fec) || fec) {
          all_ok = false;
          continue;
        }
        const bool within_allowed =
            is_canonical_within_root(canon_sp, bound_root, /*allow_equal=*/false) ||
            (extra_ref_root && !extra_ref_root->empty() &&
             is_canonical_within_root(canon_sp, *extra_ref_root, /*allow_equal=*/false));
        if (!within_allowed) {
          all_ok = false;
          continue;
        }
        out_files.push_back(canon_sp);
      } else if (missing_non_reparse) {
        continue;
      } else {
        std::error_code sec;
        if (fs::is_regular_file(sp, sec) && !sec && is_strictly_inside_canonical_root(sp, canon_dir)) {
          out_files.push_back(sp);
        } else {
          all_ok = false;  // Existing non-regular or unverifiable target -> fail-closed!
        }
      }
    }
  } catch (const std::exception&) {
    all_ok = false;
  }
  return all_ok;
}

// Enumerate all `*.safetensors.index.json` files in `dir` (sorted deterministically) and separately report
// P0-4 (R22): Error-safe `*.safetensors.index.json` enumerator using separate per-entry `std::error_code`
// so a single broken symlink or unreadable entry NEVER aborts remaining enumeration AND propagates
// `had_error` cleanly to callers for fail-closed deletion protection!
struct StIndexListResult {
  std::vector<fs::path> files;
  bool has_default_idx = false;
  bool had_error = false;
  std::string error_detail;
};

StIndexListResult list_safetensors_index_files(const fs::path& dir) {
  StIndexListResult res;
  auto note_err = [&](const std::string& detail) {
    res.had_error = true;
    if (res.error_detail.empty()) res.error_detail = detail;
  };
  {
    const fs::path def_p = dir / "model.safetensors.index.json";
    std::error_code dec;
    const fs::file_status def_st = fs::status(def_p, dec);
    if (!dec) {
      res.has_default_idx = fs::is_regular_file(def_st);
    } else {
      std::error_code ldec;
      const fs::file_status def_lst = fs::symlink_status(def_p, ldec);
      if (ldec) {
        if (ldec != std::errc::no_such_file_or_directory && ldec != std::errc::not_a_directory &&
            def_lst.type() != fs::file_type::not_found) {
          note_err("cannot stat model.safetensors.index.json: " + ldec.message());
        }
      } else if (def_lst.type() != fs::file_type::not_found) {
        note_err("cannot stat model.safetensors.index.json: " + dec.message());
      }
    }
  }
  std::error_code dir_ec;
  if (!fs::is_directory(dir, dir_ec) || dir_ec) {
    if (dir_ec) note_err("cannot inspect directory: " + dir_ec.message());
    return res;
  }
  std::error_code iter_ec;
  fs::directory_iterator it(dir, iter_ec);
  if (iter_ec) {
    note_err("cannot open directory: " + iter_ec.message());
    return res;
  }
  for (; it != fs::directory_iterator(); it.increment(iter_ec)) {
    if (iter_ec) {
      note_err("directory iteration failed: " + iter_ec.message());
      break;
    }
    const fs::path ep = it->path();
    const std::string fn = vx::platform::path_to_utf8(ep.filename());
    std::error_code ent_ec;
    const fs::file_status st = fs::status(ep, ent_ec);
    if (ent_ec) {
      note_err("cannot stat entry '" + fn + "': " + ent_ec.message());
      continue;
    }
    if (fs::is_regular_file(st) && ends_with_ci(fn, ".safetensors.index.json")) {
      res.files.push_back(ep);
    }
  }
  if (iter_ec) {
    note_err("directory iteration failed: " + iter_ec.message());
  }
  std::sort(res.files.begin(), res.files.end());
  return res;
}

bool is_vx_internal_dir_name(std::string_view fn) {
  return fn == ".vx_trash" || fn.starts_with(".vx_rm_stage_") || fn.starts_with(".vx_tmp");
}

// P0-1 (R6) + P1-1 (R17): Delegate structural manifest validation to the single shared helper in
// `src/ds41/ds41_sidecar_select.h` used identically by `vxds_format.cpp::is_deepseek_v41_model_path()`!
bool dir_has_ds41_manifest_json(const fs::path& dir) {
  return vx::ds41::sidecar::dir_has_verified_ds41_manifest(dir);
}

bool is_ds41_core_gguf_file(const fs::path& p) {
  const std::string fn = to_lower_ascii(vx::platform::path_to_utf8(p.filename()));
  if (!ends_with_ci(fn, ".gguf") || is_ds41_aux_gguf_filename(fn)) return false;
  const std::string arch = peek_gguf_kv_string(p, "general.architecture");
  return arch.rfind("deepseek_v41", 0) == 0;
}

// P1-8: A directory qualifies as a directory-level DS41 checkpoint ONLY when it has explicit DS41 directory
// checkpoint structure (`ds41_manifest.json`, DS41 `manifest.json`, DS41 `config.json` + safetensors/vxds,
// or `.vxds` core shards). A standalone `deepseek_v41.gguf` sitting in a mixed `--models-dir` root is
// discovered as an individual GGUF entry alongside Qwen/other models and nested subdirectories!
bool has_ds41_dir_checkpoint(const fs::path& dir) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec) || ec) return false;
  if (dir_has_ds41_manifest_json(dir) || vx::ds41::sidecar::dir_has_corrupt_ds41_manifest(dir)) return true;
  auto has_safetensors_entry = [&](const fs::path& p) -> bool {
    std::error_code sec;
    if (fs::is_regular_file(p, sec) && !sec) return true;
    std::error_code lec;
    const fs::file_status lst = fs::symlink_status(p, lec);
    return !lec && lst.type() != fs::file_type::not_found && lst.type() != fs::file_type::directory;
  };
  const bool ds_cfg = dir_has_verified_ds41_config_json(dir);
  const bool unreadable_cfg = vx::ds41::sidecar::dir_has_unreadable_config(dir);
  if ((ds_cfg || unreadable_cfg) &&
      (has_safetensors_entry(dir / "model.safetensors.index.json") ||
       has_safetensors_entry(dir / "model.safetensors"))) {
    return true;
  }
  std::error_code iter_ec;
  fs::directory_iterator it(dir, iter_ec);
  if (iter_ec) return false;
  for (; it != fs::directory_iterator(); it.increment(iter_ec)) {
    if (iter_ec) break;
    std::error_code ent_ec;
    if (!it->is_regular_file(ent_ec) || ent_ec) continue;
    const std::string fn = to_lower_ascii(vx::platform::path_to_utf8(it->path().filename()));
    if (ends_with_ci(fn, ".vxds") && fn.find("dspark") == std::string::npos) return true;
  }
  return false;
}

// Check whether `dir` contains any unrelated non-DS41 standalone model files (e.g. `qwen.gguf`, `*.fitq`).
bool dir_has_non_ds41_models(const fs::path& dir,
                             const fs::path* enforce_canon_root = nullptr,
                             const std::set<std::string>* ds41_claimed_files = nullptr) {
  std::error_code ec;
  for (const auto& ent : fs::directory_iterator(dir, ec)) {
    if (enforce_canon_root && is_symlink_or_reparse_point(ent.path())) continue;
    if (!ent.is_regular_file(ec)) continue;
    const std::string fn = vx::platform::path_to_utf8(ent.path().filename());
    if (ds41_claimed_files && ds41_claimed_files->count(fn)) continue;
    if (is_vision_gguf_file(ent.path(), fn) || is_drafter_filename(fn) || is_ds41_aux_gguf_filename(fn)) continue;
    if (ends_with_ci(fn, ".fitq")) return true;
    if (ends_with_ci(fn, ".gguf") && !is_lora_filename_or_header(ent.path(), fn) && !is_ds41_core_gguf_file(ent.path())) {
      return true;
    }
  }
  return false;
}

// P0-1, P0-2, P0-3, P1-1, P1-2, P1-4: Single unified DS41 directory validator & ownership collector
// shared by BOTH directory discovery (`scan_runnable_entries_in_dir`) and deletion (`remove_cached_serve_model`).
// - `NotDs41`: directory is not a DS41 checkpoint directory.
// - `Valid`: `owned_files` holds the exact verified set of files owned by the DS41 bundle.
// - `DirAmbiguous`: directory contains multiple distinct healthy GGUF models (e.g. DS41 `core.gguf` + `qwen.gguf`)
//   without a VXDS/RawSafetensors core; directory-level `vx rm ds` is blocked, while healthy individual models
//   remain discoverable & selectable in `--models-dir` / `vx list` (NO 0-byte directory model emitted!).
// - `Invalid`: DS41 checkpoint is incomplete/corrupted/mixed-arch; `corrupted_filenames` excludes ONLY genuinely
//   corrupted shard groups from generic fallback discovery while keeping healthy co-located models discoverable!
enum class Ds41CheckStatus { NotDs41, Valid, DirAmbiguous, Invalid };

struct BlockedSplitMeta {
  std::string base_stem{};
  std::string primary_stem{};
  std::vector<std::string> shard_stems{};
  std::string reason{};
  fs::path actual_dir{};  // P0-2 (R13) + P1-1 (R14): Explicit default initializer for Clang -Wmissing-field-initializers!
};

struct BlockedSingleMeta {
  std::string filename{};
  std::string stem{};
  std::string reason{};
  fs::path actual_dir{};  // P0-2 (R13) + P1-1 (R14): Explicit default initializer for Clang -Wmissing-field-initializers!
};

struct Ds41DirEval {
  Ds41CheckStatus status = Ds41CheckStatus::NotDs41;
  std::vector<fs::path> owned_files;
  std::vector<fs::path> referenced_files;
  std::set<std::string> claimed_filenames;
  std::set<std::string> corrupted_filenames;
  std::vector<BlockedSplitMeta> corrupted_splits;
  std::vector<BlockedSingleMeta> corrupted_singles;
  bool security_violation = false;
  std::string delete_refused_reason;  // Non-empty when loader selects a valid checkpoint whose deletion ownership is unproven (R16 P0-4)
  std::string error;
};

Ds41DirEval evaluate_ds41_dir(const fs::path& dir,
                              const fs::path* enforce_canon_root = nullptr,
                              const fs::path* extra_ref_root = nullptr) {
  Ds41DirEval ev;
  std::error_code ec;
  if (!fs::is_directory(dir, ec) || !has_ds41_dir_checkpoint(dir)) return ev;

  std::set<std::string> dir_files_exact;
  std::unordered_map<std::string, std::string> dir_files_lower;
  for (const auto& ent : fs::directory_iterator(dir, ec)) {
    if (!ent.is_regular_file(ec)) continue;
    const std::string fn = vx::platform::path_to_utf8(ent.path().filename());
    dir_files_exact.insert(fn);
    dir_files_lower.emplace(to_lower_ascii(fn), fn);
  }

  std::set<std::string> owned;
  std::vector<std::string> manifest_direct_refs;
  struct MissingManifestRef {
    std::string display_ref{};
    std::string leaf_name{};
    fs::path actual_dir{};
  };
  struct ExistingSubpathManifestRef {
    std::string display_ref{};
    std::string leaf_name{};
    fs::path actual_dir{};
    fs::path full_path{};
  };
  std::vector<MissingManifestRef> missing_manifest_refs;
  std::vector<ExistingSubpathManifestRef> existing_subpath_manifest_refs;
  const fs::path canon_dir = resolve_existing_dir_canonical(dir);

  // P0-3 (R4) + P0-4 (R12) + P0-2 (R13/R15): Match ONLY direct top-level filenames for top-level ownership
  // (NEVER letting `"shared/mmproj.gguf"` match unrelated top-level `dir/mmproj.gguf`!), while tracking safe
  // in-bundle relative subpaths (like `"weights/core.gguf"`) whether missing OR present-but-corrupted, keeping
  // their ACTUAL parent directory (`ds/weights`) AND manifest directory (`ds`) linked!
  auto mark_if_present = [&](const std::string& raw_ref, bool track_manifest_ref = false) {
    std::string name = trim_ws(raw_ref);
    while (name.starts_with("./") || name.starts_with(".\\")) name.erase(0, 2);
    if (name.empty() || name == "." || name == "..") return;
    if (name.size() >= 2 && name[1] == ':') return;
    if (name.find('/') != std::string::npos || name.find('\\') != std::string::npos) {
      if (!track_manifest_ref) return;
      const fs::path rel_p = vx::platform::utf8_path(name);
      if (rel_p.is_absolute()) return;
      for (const auto& comp : rel_p) {
        if (comp == "..") return;
      }
      const std::string leaf = vx::platform::path_to_utf8(rel_p.filename());
      if (leaf.empty() || leaf == "." || leaf == "..") return;
      const fs::path sp = dir / rel_p;
      std::error_code sec;
      const bool exists_sub = !canon_dir.empty() &&
                              fs::is_regular_file(sp, sec) && !sec &&
                              !is_symlink_or_reparse_point(sp) &&
                              is_strictly_inside_canonical_root(sp, canon_dir);
      const fs::path target_dir = strip_trailing_separators(sp.parent_path());
      if (!exists_sub) {
        missing_manifest_refs.push_back(MissingManifestRef{name, leaf, target_dir});
      } else {
        existing_subpath_manifest_refs.push_back(ExistingSubpathManifestRef{name, leaf, target_dir, sp});
      }
      return;
    }
    if (track_manifest_ref) manifest_direct_refs.push_back(name);
    if (dir_files_exact.count(name)) {
      owned.insert(name);
#if defined(_WIN32)
    } else if (auto it = dir_files_lower.find(to_lower_ascii(name)); it != dir_files_lower.end()) {
      owned.insert(it->second);
#endif
    } else if (track_manifest_ref) {
      missing_manifest_refs.push_back(MissingManifestRef{name, name, strip_trailing_separators(dir)});
    }
  };

  // P0-2 + P0-4 (R18) + P0-2 (R19): Only extract filenames from explicit DS41 manifest file-reference fields
  // using the exact unified `kMaxDs41ManifestBytes` cap, returning `false` if JSON parsing fails!
  auto extract_ds41_manifest_file_refs = [&](const fs::path& jp) -> bool {
    const std::string raw = read_small_text_prefix(jp, vx::ds41::sidecar::kMaxDs41ManifestBytes);
    if (raw.empty()) return false;
    static const std::set<std::string> kFileRefKeys = {
        "file", "files", "filename", "filenames", "path", "paths",
        "shard", "shards", "core", "core_path", "core_paths", "core_shards",
        "weights", "weight_files", "weight_map",
        "dspark", "dspark_path", "dspark_file",
        "engram", "engram_path", "engram_file",
        "vision", "vision_path", "vision_file",
        "tokenizer", "tokenizer_path", "tokenizer_file"};
    try {
      const auto j = nlohmann::json::parse(raw);
      if (!j.is_object()) return false;
      auto walk = [&](const nlohmann::json& node, bool in_file_ref, auto&& self) -> void {
        if (node.is_string()) {
          if (in_file_ref) mark_if_present(node.get<std::string>(), /*track_manifest_ref=*/true);
        } else if (node.is_array()) {
          for (const auto& el : node) self(el, in_file_ref, self);
        } else if (node.is_object()) {
          for (const auto& [k, v] : node.items()) {
            const std::string kl = to_lower_ascii(k);
            const bool key_is_ref = (kFileRefKeys.count(kl) > 0);
            if (kl == "weight_map" && v.is_object()) {
              for (const auto& [wk, wv] : v.items()) {
                (void)wk;
                if (wv.is_string()) mark_if_present(wv.get<std::string>(), /*track_manifest_ref=*/true);
              }
            } else if (key_is_ref) {
              self(v, true, self);
            } else if (in_file_ref && v.is_object()) {
              self(v, false, self);
            }
          }
        }
      };
      walk(j, false, walk);
      return true;
    } catch (const std::exception&) {
      return false;
    }
  };

  // P0-4 (R18) + P0-3 (R19): Record truncated/malformed DS41 manifest JSON immediately, but STILL inspect
  // any valid sibling manifest so missing/corrupted file references & blocked aliases (e.g. `manifest.json`
  // referencing missing `core.gguf` alongside corrupt `ds41_manifest.json`) are collected BEFORE returning `Invalid`!
  const auto st_ds41_man = vx::ds41::sidecar::inspect_ds41_manifest_file(dir / "ds41_manifest.json");
  const auto st_man = vx::ds41::sidecar::inspect_ds41_manifest_file(dir / "manifest.json");
  std::string corrupt_manifest_err;
  if (st_ds41_man == vx::ds41::sidecar::ManifestCheckStatus::CorruptDs41 ||
      st_man == vx::ds41::sidecar::ManifestCheckStatus::CorruptDs41) {
    corrupt_manifest_err = "DS41 manifest JSON in '" + vx::platform::path_to_utf8(dir) + "' is unreadable, truncated, or malformed";
  }
  if (vx::ds41::sidecar::dir_has_unreadable_config(dir) && corrupt_manifest_err.empty()) {
    corrupt_manifest_err = "config.json in '" + vx::platform::path_to_utf8(dir) + "' cannot be opened or read";
  }

  const bool has_ds_cfg = dir_has_verified_ds41_config_json(dir);
  const bool has_foreign_cfg = dir_has_explicit_non_ds41_config_json(dir);
  const bool has_any_cfg = fs::is_regular_file(dir / "config.json", ec);
  const bool has_default_st_idx = fs::is_regular_file(dir / "model.safetensors.index.json", ec);
  const bool has_default_st_single = fs::is_regular_file(dir / "model.safetensors", ec);
  const bool has_raw_st = has_default_st_idx || has_default_st_single;
  const bool has_any_manifest = fs::is_regular_file(dir / "manifest.json", ec);
  const bool has_verified_ds41_manifest = (st_ds41_man == vx::ds41::sidecar::ManifestCheckStatus::ValidDs41);
  const bool has_verified_manifest = (st_man == vx::ds41::sidecar::ManifestCheckStatus::ValidDs41);
  if (has_verified_ds41_manifest) {
    owned.insert("ds41_manifest.json");
    if (!extract_ds41_manifest_file_refs(dir / "ds41_manifest.json") && corrupt_manifest_err.empty()) {
      corrupt_manifest_err = "failed to parse ds41_manifest.json in '" + vx::platform::path_to_utf8(dir) + "'";
    }
  }
  if (has_verified_manifest) {
    owned.insert("manifest.json");
    if (!extract_ds41_manifest_file_refs(dir / "manifest.json") && corrupt_manifest_err.empty()) {
      corrupt_manifest_err = "failed to parse manifest.json in '" + vx::platform::path_to_utf8(dir) + "'";
    }
  }
  std::set<std::pair<std::string, int>> manifest_split_keys;
  std::set<std::string> manifest_direct_refs_lower;
  for (const auto& mref : manifest_direct_refs) {
    manifest_direct_refs_lower.insert(to_lower_ascii(mref));
    const SplitShardInfo msi = parse_split_gguf_name(mref);
    if (msi.is_split) manifest_split_keys.insert({msi.base_stem, msi.shard_total});
  }
  // P0-4 (R16 + R17): Separate loader core-format priority (`!has_foreign_cfg && has_raw_st`, matching
  // `vxds_format.cpp:982-996` 1:1!) from SafeTensors deletion ownership proof (`has_ds_cfg` OR verified
  // DS41 manifest naming the EXACT SAME physical SafeTensors entrypoint via `fs::equivalent`, NEVER
  // folding `Model.safetensors` onto a separate `model.safetensors` on case-sensitive POSIX!).
  const fs::path selected_st_entry =
      has_default_st_idx ? (dir / "model.safetensors.index.json")
                         : (has_default_st_single ? (dir / "model.safetensors") : fs::path{});
  bool manifest_refs_selected_st = false;
  if (!selected_st_entry.empty()) {
    for (const auto& mref : manifest_direct_refs) {
      const fs::path cand = dir / vx::platform::utf8_path(mref);
      std::error_code eqec;
      if (fs::is_regular_file(cand, eqec) && !eqec &&
          fs::equivalent(selected_st_entry, cand, eqec) && !eqec) {
        manifest_refs_selected_st = true;
        break;
      }
    }
  }
  const bool ds41_owns_safetensors = has_ds_cfg || manifest_refs_selected_st;

  // P1-1 + P1-2 + P1-3 (R10 + R11 + R12) + P0-4 (R15 + R16): Separate SafeTensors candidate ownership
  // (`st_owned_top`, `owned_subpaths`) from final `owned` AND track `has_valid_raw_st_core` independently
  // of `ds41_owns_safetensors` so `SelectedCoreFmt` NEVER falls through to `Vxds` when loader picks RawSafetensors!
  std::set<std::string> st_owned_top;
  std::set<fs::path> owned_subpaths;
  std::set<fs::path> st_referenced_files;
  bool has_valid_raw_st_core = false;
  std::string st_invalid_reason;
  if (!has_foreign_cfg && has_default_st_idx) {
    const fs::path idx_p = dir / "model.safetensors.index.json";
    st_referenced_files.insert(idx_p);
    if (ds41_owns_safetensors) st_owned_top.insert("model.safetensors.index.json");
    const std::string raw = read_small_text_prefix(idx_p, 16 * 1024 * 1024);
    std::set<std::string> idx_shards;
    bool idx_valid = false;
    try {
      const auto j = nlohmann::json::parse(raw);
      if (j.is_object() && j.contains("weight_map") && j["weight_map"].is_object() && !j["weight_map"].empty()) {
        idx_valid = true;
        for (const auto& [k, v] : j["weight_map"].items()) {
          (void)k;
          if (!v.is_string() || v.get<std::string>().empty()) {
            idx_valid = false;
            break;
          }
          idx_shards.insert(v.get<std::string>());
        }
      }
    } catch (const std::exception&) {
      idx_valid = false;
    }
    if (!idx_valid || idx_shards.empty()) {
      st_invalid_reason = "DS41 model.safetensors.index.json has missing or empty weight_map";
    } else {
      bool all_shards_ok = true;
      for (const auto& sh_ref : idx_shards) {
        std::string rel = trim_ws(sh_ref);
        while (rel.starts_with("./") || rel.starts_with(".\\")) rel.erase(0, 2);
        const fs::path rel_p = vx::platform::utf8_path(rel);
        bool unsafe_rel = rel.empty() || rel_p.is_absolute() || (rel.size() >= 2 && rel[1] == ':');
        if (!unsafe_rel) {
          for (const auto& comp : rel_p) {
            if (comp == "..") { unsafe_rel = true; break; }
          }
        }
        if (unsafe_rel || canon_dir.empty()) {
          all_shards_ok = false;
          if (st_invalid_reason.empty()) {
            st_invalid_reason = "DS41 model.safetensors.index.json references unsafe path '" + sh_ref + "'";
          }
          continue;
        }
        const fs::path sp = dir / rel_p;
        std::error_code sec;
        const bool exists_reg = fs::is_regular_file(sp, sec) && !sec &&
                                !is_symlink_or_reparse_point(sp) &&
                                is_strictly_inside_canonical_root(sp, canon_dir) &&
                                (!enforce_canon_root || is_strictly_inside_canonical_root(sp, *enforce_canon_root));
        if (exists_reg) {
          st_referenced_files.insert(sp);
        } else {
          // P0-3 (R13): Even if `sp` traverses an internal symlink/junction (excluded from deletion ownership),
          // record its canonical regular target inside `canon_dir` / `enforce_canon_root` into `st_referenced_files`!
          std::error_code cec;
          const fs::path canon_sp = fs::canonical(sp, cec);
          const fs::path& ref_root = (enforce_canon_root && !enforce_canon_root->empty()) ? *enforce_canon_root : canon_dir;
          std::error_code rfec;
          const bool in_ref =
              !cec && !canon_sp.empty() && fs::is_regular_file(canon_sp, rfec) && !rfec &&
              (is_canonical_within_root(canon_sp, ref_root, /*allow_equal=*/false) ||
               (extra_ref_root && !extra_ref_root->empty() &&
                is_canonical_within_root(canon_sp, *extra_ref_root, /*allow_equal=*/false)));
          if (in_ref) {
            st_referenced_files.insert(canon_sp);
          }
        }
        std::string hdr_err;
        if (!exists_reg || !is_valid_safetensors_header(sp, &hdr_err)) {
          all_shards_ok = false;
          if (st_invalid_reason.empty()) {
            st_invalid_reason = !exists_reg
                ? ("DS41 model.safetensors.index.json references missing or external shard '" + sh_ref + "'")
                : ("DS41 safetensors shard '" + sh_ref + "': " + hdr_err);
          }
        } else if (ds41_owns_safetensors) {
          if (rel.find('/') == std::string::npos && rel.find('\\') == std::string::npos) {
            if (dir_files_exact.count(rel)) {
              st_owned_top.insert(rel);
#if defined(_WIN32)
            } else if (auto it = dir_files_lower.find(to_lower_ascii(rel)); it != dir_files_lower.end()) {
              st_owned_top.insert(it->second);
#endif
            }
          } else {
            owned_subpaths.insert(sp);
          }
        }
      }
      if (all_shards_ok) {
        has_valid_raw_st_core = true;
      }
    }
  } else if (!has_foreign_cfg && has_default_st_single) {
    const fs::path st_p = dir / "model.safetensors";
    st_referenced_files.insert(st_p);
    std::string hdr_err;
    if (!is_symlink_or_reparse_point(st_p) && is_valid_safetensors_header(st_p, &hdr_err)) {
      has_valid_raw_st_core = true;
      if (ds41_owns_safetensors) {
        st_owned_top.insert("model.safetensors");
      }
    } else {
      st_invalid_reason = "DS41 model.safetensors: " + (hdr_err.empty() ? std::string("invalid safetensors file") : hdr_err);
    }
  }
  for (const auto& rf : st_referenced_files) ev.referenced_files.push_back(rf);

  // Build-option-independent audit of all GGUF files in `dir` (P0-1, P1-1, P1-2).
  struct SplitAuditGroup {
    std::string stem;
    std::string of_sep = "-of-";
    int idx_digits = 5;
    int total_digits = 5;
    int total = 0;
    std::map<int, fs::path> shards_by_idx;
    std::vector<std::string> all_filenames;
    bool inconsistent = false;
    bool has_ds41_arch = false;
    bool has_non_ds41_arch = false;
    bool manifest_referenced = false;
  };
  std::map<std::pair<std::string, int>, SplitAuditGroup> split_audit;

  bool has_vxds_core = false;
  bool has_any_ds41_gguf = false;
  int distinct_gguf_model_stems = 0;
  std::set<std::string> distinct_gguf_keys;
  std::set<std::string> vxds_core_candidates;
  std::set<std::string> healthy_ds41_gguf_files;
  std::set<std::string> corrupted_gguf_files;
  std::string invalid_reason;

  for (const auto& fn : dir_files_exact) {
    const std::string lo = to_lower_ascii(fn);
    if (ends_with_ci(lo, ".vxds") && lo.find("dspark") == std::string::npos) {
      // P0-4 (R15): Collect VXDS core candidates WITHOUT adding to `owned` yet! They enter `owned` ONLY
      // if VXDS is the selected core format (or if explicitly attributed by a verified manifest above).
      vxds_core_candidates.insert(fn);
      has_vxds_core = true;
    } else if (ends_with_ci(lo, ".vxds") || ends_with_ci(lo, ".vxengram") || ends_with_ci(lo, ".vxvis")) {
      // P0-4 (R14): Auxiliary VXDS sidecars (`.vxengram`, `.vxvis`, DSpark `.vxds`) are NEVER blindly
      // added to `owned` here! They enter `owned` ONLY via verified manifest attribution OR confirmed
      // unambiguous selection by `resolve_aux_roles_independent(..., CoreFormatKind::Vxds)` below!
    } else if (ends_with_ci(lo, ".gguf")) {
      if (is_drafter_filename(fn) || is_ds41_aux_gguf_filename(fn)) continue;
      const fs::path fp = dir / vx::platform::utf8_path(fn);
      if (is_vision_gguf_file(fp, fn) || is_lora_filename_or_header(fp, fn)) continue;
      const GgufSplitMetaPeek meta = peek_gguf_split_meta(fp);
      const bool is_ds41_arch = (meta.arch.rfind("deepseek_v41", 0) == 0);
      const bool is_manifest_ref = (manifest_direct_refs_lower.count(lo) > 0);
      const SplitShardInfo sp = parse_split_gguf_name(fn);
      if (sp.is_split) {
        distinct_gguf_keys.insert("split:" + to_lower_ascii(sp.base_stem) + ":" + std::to_string(sp.shard_total));
        const auto key = std::make_pair(sp.base_stem, sp.shard_total);
        auto& g = split_audit[key];
        g.stem = sp.base_stem;
        g.total = sp.shard_total;
        g.of_sep = sp.of_sep;
        g.idx_digits = sp.idx_digits;
        g.total_digits = sp.total_digits;
        g.all_filenames.push_back(fn);
        if (manifest_split_keys.count(key) || is_manifest_ref) g.manifest_referenced = true;
        if (is_ds41_arch) {
          has_any_ds41_gguf = true;
          g.has_ds41_arch = true;
        } else if (!meta.arch.empty()) {
          g.has_non_ds41_arch = true;
        }
        if (sp.shard_idx < 1 || sp.shard_idx > sp.shard_total || sp.shard_total < 1) {
          g.inconsistent = true;
        } else if (!g.shards_by_idx.emplace(sp.shard_idx, fp).second) {
          g.inconsistent = true;
        }
      } else {
        distinct_gguf_keys.insert("single:" + to_lower_ascii(fn));
        // P1-4 (R11): Validate single GGUF integrity whenever `is_ds41_arch` OR explicitly referenced by a
        // verified DS41 manifest (`is_manifest_ref`, catching Git LFS pointers / 0-byte / corrupt files where
        // `general.architecture` cannot be read!).
        if (is_ds41_arch || is_manifest_ref) {
          if (is_ds41_arch) has_any_ds41_gguf = true;
          if (!meta.valid_gguf || (meta.has_split_count && meta.split_count > 1u)) {
            corrupted_gguf_files.insert(fn);
            const std::string serr = is_git_lfs_pointer_file(fp)
                ? ("DS41 manifest-referenced GGUF file is a Git LFS pointer: " + fn)
                : (!meta.valid_gguf
                       ? ("invalid or truncated DS41 GGUF file: " + fn)
                       : ("GGUF file " + fn + " declares split.count=" + std::to_string(meta.split_count) +
                          " but filename does not match <stem>-NNNNN-of-MMMMM.gguf"));
            // P0-3 (R10) + P1-4 (R11): Record corrupted single GGUF so `core`/`core.gguf`/`ds/core` stay reserved!
            ev.corrupted_singles.push_back(BlockedSingleMeta{
                fn, vx::platform::path_to_utf8(vx::platform::utf8_path(fn).stem()), serr, fs::path{}});
            if (invalid_reason.empty()) invalid_reason = serr;
          } else if (is_ds41_arch) {
            healthy_ds41_gguf_files.insert(fn);
            owned.insert(fn);
          }
        }
      }
    }
  }
  distinct_gguf_model_stems = static_cast<int>(distinct_gguf_keys.size());

  // P0-1 + P1-1 + P1-2: Validate every DS41 split group independently of `CX_ENABLE_DS41`!
  const bool has_non_gguf_ds41_core = has_vxds_core || has_valid_raw_st_core;
  for (const auto& [key, g] : split_audit) {
    (void)key;
    const bool all_arch_empty = (!g.has_ds41_arch && !g.has_non_ds41_arch);
    const bool is_ds41_group =
        g.has_ds41_arch || g.manifest_referenced || (all_arch_empty && !has_non_gguf_ds41_core);
    if (!is_ds41_group) continue;
    std::string gerr;
    if (!validate_ds41_split_shards(g.stem, g.total, g.shards_by_idx, g.inconsistent, gerr)) {
      BlockedSplitMeta bm;
      bm.base_stem = g.stem;
      bm.reason = gerr;
      for (const auto& sfn : g.all_filenames) {
        corrupted_gguf_files.insert(sfn);
        const std::string st = vx::platform::path_to_utf8(vx::platform::utf8_path(sfn).stem());
        bm.shard_stems.push_back(st);
        const SplitShardInfo ssi = parse_split_gguf_name(sfn);
        if (ssi.is_split && ssi.shard_idx == 1 && bm.primary_stem.empty()) bm.primary_stem = st;
      }
      // P0-1 (R10): If shard #1 is missing, synthesize canonical shard-1 ID from remaining shard digits/total!
      if (bm.primary_stem.empty()) {
        bm.primary_stem = synthesize_shard1_stem(g.stem, g.idx_digits, g.total_digits, g.total, g.of_sep);
      }
      ev.corrupted_splits.push_back(std::move(bm));
      if (invalid_reason.empty()) invalid_reason = std::move(gerr);
    } else {
      for (const auto& sfn : g.all_filenames) {
        healthy_ds41_gguf_files.insert(sfn);
        owned.insert(sfn);
      }
    }
  }
  // P0-2 (R11 + R13 + R15): Convert EVERY missing OR existing-but-corrupted model file explicitly referenced
  // by a verified DS41 manifest into a `BlockedSingleMeta` or `BlockedSplitMeta` preserving BOTH its ACTUAL
  // target directory (`actual_dir`, e.g. `ds/weights`) AND its manifest directory (`ds`) so `ds/weights/core`,
  // `ds/core`, AND `core` are ALL disambiguated & protected!
  if (!missing_manifest_refs.empty() || !existing_subpath_manifest_refs.empty()) {
    const fs::path norm_dir = strip_trailing_separators(dir);
    auto dedup_dir_key = [&](const fs::path& p) -> std::string {
      return to_lower_ascii(vx::platform::path_to_utf8(p.empty() ? norm_dir : strip_trailing_separators(p)));
    };
    std::set<std::pair<std::string, std::string>> seen_missing_splits;
    for (const auto& cs : ev.corrupted_splits) {
      seen_missing_splits.insert({dedup_dir_key(cs.actual_dir), to_lower_ascii(cs.primary_stem)});
    }
    std::set<std::pair<std::string, std::string>> seen_missing_singles;
    for (const auto& sg : ev.corrupted_singles) {
      seen_missing_singles.insert({dedup_dir_key(sg.actual_dir), to_lower_ascii(sg.filename)});
    }
    for (const auto& mref : missing_manifest_refs) {
      const std::string merr = "DS41 manifest references missing file '" + mref.display_ref + "'";
      if (invalid_reason.empty()) invalid_reason = merr;
      if (ends_with_ci(mref.leaf_name, ".gguf") || ends_with_ci(mref.leaf_name, ".fitq")) {
        const fs::path adir = mref.actual_dir.empty() ? norm_dir : strip_trailing_separators(mref.actual_dir);
        const SplitShardInfo msi = parse_split_gguf_name(mref.leaf_name);
        if (msi.is_split) {
          const std::string pstem =
              synthesize_shard1_stem(msi.base_stem, msi.idx_digits, msi.total_digits, msi.shard_total, msi.of_sep);
          if (seen_missing_splits.insert({dedup_dir_key(adir), to_lower_ascii(pstem)}).second) {
            BlockedSplitMeta bm;
            bm.base_stem = msi.base_stem;
            bm.primary_stem = pstem;
            bm.shard_stems.push_back(vx::platform::path_to_utf8(vx::platform::utf8_path(mref.leaf_name).stem()));
            bm.reason = merr;
            bm.actual_dir = adir;
            ev.corrupted_splits.push_back(std::move(bm));
          }
        } else if (seen_missing_singles.insert({dedup_dir_key(adir), to_lower_ascii(mref.leaf_name)}).second) {
          ev.corrupted_singles.push_back(BlockedSingleMeta{
              mref.leaf_name, vx::platform::path_to_utf8(vx::platform::utf8_path(mref.leaf_name).stem()), merr, adir});
        }
      }
    }
    // P0-2 (R15): Validate existing manifest-referenced subpath `.gguf` files (e.g. `ds/weights/core.gguf`
    // existing as a Git LFS pointer, 0-byte, truncated, or incomplete split) so parent `ds/core.fitq` keeps
    // its manifest-dir blocked reservation!
    for (const auto& eref : existing_subpath_manifest_refs) {
      if (!ends_with_ci(eref.leaf_name, ".gguf")) continue;
      if (is_vision_gguf_file(eref.full_path, eref.leaf_name) || is_drafter_filename(eref.leaf_name) ||
          is_ds41_aux_gguf_filename(eref.leaf_name) || is_lora_filename_or_header(eref.full_path, eref.leaf_name)) {
        continue;
      }
      const fs::path adir = eref.actual_dir.empty() ? norm_dir : strip_trailing_separators(eref.actual_dir);
      const SplitShardInfo ssi = parse_split_gguf_name(eref.leaf_name);
      if (ssi.is_split) {
        std::map<int, fs::path> sub_shards;
        std::vector<std::string> sub_stems;
        bool sub_inconsistent = false;
        bool sub_std_digits = true;
        std::error_code sec;
        for (const auto& ent : fs::directory_iterator(adir, sec)) {
          if (sec || !ent.is_regular_file(sec)) continue;
          const std::string sfn = vx::platform::path_to_utf8(ent.path().filename());
          const SplitShardInfo csi = parse_split_gguf_name(sfn);
          if (!csi.is_split || stem_collision_key(csi.base_stem) != stem_collision_key(ssi.base_stem) ||
              csi.shard_total != ssi.shard_total) {
            continue;
          }
          sub_stems.push_back(vx::platform::path_to_utf8(ent.path().stem()));
          if (!csi.standard_gguf_digits) sub_std_digits = false;
          if (csi.shard_idx < 1 || csi.shard_idx > csi.shard_total ||
              !sub_shards.emplace(csi.shard_idx, ent.path()).second) {
            sub_inconsistent = true;
          }
        }
        std::string gerr;
        if (!validate_split_gguf_group(ssi.base_stem, ssi.shard_total, sub_shards, sub_inconsistent,
                                       sub_std_digits, gerr)) {
          const std::string pstem =
              synthesize_shard1_stem(ssi.base_stem, ssi.idx_digits, ssi.total_digits, ssi.shard_total, ssi.of_sep);
          if (invalid_reason.empty()) invalid_reason = gerr;
          if (seen_missing_splits.insert({dedup_dir_key(adir), to_lower_ascii(pstem)}).second) {
            BlockedSplitMeta bm;
            bm.base_stem = ssi.base_stem;
            bm.primary_stem = pstem;
            bm.shard_stems = std::move(sub_stems);
            bm.reason = gerr;
            bm.actual_dir = adir;
            ev.corrupted_splits.push_back(std::move(bm));
          }
        }
      } else {
        const GgufSplitMetaPeek meta = peek_gguf_split_meta(eref.full_path);
        if (!meta.valid_gguf || (meta.has_split_count && meta.split_count > 1u)) {
          const std::string serr = is_git_lfs_pointer_file(eref.full_path)
              ? ("DS41 manifest-referenced subpath GGUF is a Git LFS pointer: " + eref.display_ref)
              : (!meta.valid_gguf
                     ? ("DS41 manifest-referenced subpath GGUF is invalid or truncated: " + eref.display_ref)
                     : ("DS41 manifest-referenced subpath GGUF '" + eref.display_ref +
                        "' declares split.count=" + std::to_string(meta.split_count) +
                        " without split shard filename"));
          if (invalid_reason.empty()) invalid_reason = serr;
          if (seen_missing_singles.insert({dedup_dir_key(adir), to_lower_ascii(eref.leaf_name)}).second) {
            ev.corrupted_singles.push_back(BlockedSingleMeta{
                eref.leaf_name, vx::platform::path_to_utf8(vx::platform::utf8_path(eref.leaf_name).stem()), serr, adir});
          }
        }
      }
    }
  }
  // P1-1 (R10 + R11): `resolve_deepseek_v41_paths()` selects Case 3 (`RawSafetensors`) STRICTLY BEFORE Case 4
  // (`Vxds`) regardless of whether `config.json` exists! Therefore whenever no DS41 GGUF core is selected
  // (`healthy_ds41_gguf_files.empty()`), an invalid/incomplete co-located SafeTensors checkpoint
  // (`!st_invalid_reason.empty()`) MUST invalidate the directory EVEN IF `core.vxds` coexists and `config.json` is absent!
  if (invalid_reason.empty() && !st_invalid_reason.empty() && healthy_ds41_gguf_files.empty()) {
    invalid_reason = std::move(st_invalid_reason);
  }
  if (invalid_reason.empty() && !corrupt_manifest_err.empty()) {
    invalid_reason = std::move(corrupt_manifest_err);
  }

  if (!invalid_reason.empty()) {
    ev.status = Ds41CheckStatus::Invalid;
    ev.error = std::move(invalid_reason);
    ev.corrupted_filenames = std::move(corrupted_gguf_files);
    return ev;
  }

  // P1-1 + P0-5 (R14): Mirror `vxds_format.cpp:725-762` 1:1 in BOTH `CX_ENABLE_DS41=ON` and `OFF` builds!
  // Whenever ANY DS41 GGUF exists alongside another distinct GGUF stem (`distinct_gguf_model_stems > 1`),
  // directory-level resolution is ALWAYS `DirAmbiguous` (EVEN if `.vxds` or SafeTensors coexists!) so every
  // healthy individual GGUF (like `Models/A` and `Models/B`) remains independently discoverable and resolves
  // its own per-core auxiliary references! (Co-located non-DS41 GGUFs with `.vxds` still have `has_any_ds41_gguf == false`.)
  if (has_any_ds41_gguf && distinct_gguf_model_stems > 1) {
    ev.status = Ds41CheckStatus::DirAmbiguous;
    ev.error = "ambiguous GGUF directory '" + vx::platform::path_to_utf8(dir) + "': found " +
               std::to_string(distinct_gguf_model_stems) +
               " distinct model stems; select an explicit model ID or .gguf file";
    return ev;
  }

  std::set<std::string> vtq_core_files = healthy_ds41_gguf_files;
  // P1-5: Require at least one actual runnable DS41 core (`.vxds`, verified DS41 `.safetensors`, or
  // healthy DS41 `.gguf`) before returning `Valid` — a leftover `manifest.json` + `qwen.gguf` dir after
  // deleting `ds/core` must NEVER re-register an unrunnable `ds` while keeping `ds/qwen` discoverable!
  const bool has_runnable_ds41_core = has_vxds_core || has_valid_raw_st_core || !healthy_ds41_gguf_files.empty();
  if (!has_runnable_ds41_core) {
    ev.status = Ds41CheckStatus::Invalid;
    ev.error = "DS41 directory '" + vx::platform::path_to_utf8(dir) +
               "' has manifest/config without any runnable DS41 core checkpoint";
    return ev;
  }
#if defined(CX_ENABLE_DS41)
  {
    vx::ds41::ResolvedDs41Paths rp_core;
    std::string core_err;
    const vx::ds41::ResolveDs41Options core_only{/*discover_dspark=*/false, /*discover_engram=*/false,
                                                 /*discover_vision=*/false};
    const bool core_ok = vx::ds41::resolve_deepseek_v41_paths(dir, &rp_core, &core_err, core_only);
    if (!core_ok) {
      if (core_err.find("ambiguous GGUF directory") != std::string::npos) {
        ev.status = Ds41CheckStatus::DirAmbiguous;
        ev.error = core_err;
      } else {
        ev.status = Ds41CheckStatus::Invalid;
        ev.error = core_err.empty() ? "incomplete or invalid DS41 checkpoint" : core_err;
        if (has_any_ds41_gguf) {
          ev.corrupted_filenames = healthy_ds41_gguf_files;
          for (const auto& fn : healthy_ds41_gguf_files) {
            const SplitShardInfo ssi = parse_split_gguf_name(fn);
            if (!ssi.is_split) {
              ev.corrupted_singles.push_back(BlockedSingleMeta{
                  fn, vx::platform::path_to_utf8(vx::platform::utf8_path(fn).stem()), ev.error, fs::path{}});
            }
          }
        }
      }
      return ev;
    } else if (rp_core.format == vx::ds41::SourceFormat::RawSafetensors &&
               (!st_invalid_reason.empty() || !has_valid_raw_st_core)) {
      ev.status = Ds41CheckStatus::Invalid;
      ev.error = st_invalid_reason.empty() ? "incomplete or invalid DS41 safetensors checkpoint" : st_invalid_reason;
      return ev;
    } else if (rp_core.format == vx::ds41::SourceFormat::VtqGguf) {
      const fs::path ndir = strip_trailing_separators(dir);
      for (const auto& cp : rp_core.core_paths) {
        std::error_code rec;
        if (!fs::is_regular_file(cp, rec) || rec) continue;
        const fs::path cpar = strip_trailing_separators(cp.parent_path());
        if (cpar != ndir && !(fs::equivalent(cpar, ndir, rec) && !rec)) continue;
        const std::string fn = vx::platform::path_to_utf8(cp.filename());
        mark_if_present(fn);
        vtq_core_files.insert(fn);
      }
    }

    if (!rp_core.engram_meta_bin_path.empty()) {
      std::error_code mec;
      if (fs::is_regular_file(rp_core.engram_meta_bin_path, mec) && !mec) {
        ev.referenced_files.push_back(rp_core.engram_meta_bin_path);
      }
    }
  }
#endif

  // P0-4 + P0-5 + P0-6 + P1-2 (R13) + P0-4 + P0-5 (R14) + P0-4 (R15): Finalize selected core format
  // (`VtqGguf` > `RawSafetensors` > `Vxds`, matching `vxds_format.cpp` Case 2 > Case 3 > Case 4 1:1!) and
  // add ONLY the selected format's core files + resolver-confirmed sidecars to `owned`! Unselected coexisting
  // checkpoints (e.g. `legacy.vxds` + `legacy.vxengram` alongside selected `A.gguf`) are NEVER added to `owned`!
  enum class SelectedCoreFmt { None, VtqGguf, RawSafetensors, Vxds };
  SelectedCoreFmt selected_fmt = SelectedCoreFmt::None;
  {
    const fs::path ndir = strip_trailing_separators(dir);
    auto run_aux_for_core = [&](const std::vector<fs::path>& core_paths,
                                vx::ds41::sidecar::CoreFormatKind core_fmt,
                                bool allow_claim_owned_for_core) {
      if (core_paths.empty()) return;
      const auto aux = vx::ds41::sidecar::resolve_aux_roles_independent(dir, core_paths, core_fmt);
      auto record_and_maybe_claim_sidecar = [&](const fs::path& cand, bool allow_claim_owned) {
        if (cand.empty()) return;
        std::error_code rec;
        if (!fs::is_regular_file(cand, rec) || rec) return;
        ev.referenced_files.push_back(cand);
        if (!allow_claim_owned) return;
        const fs::path cpar = strip_trailing_separators(cand.parent_path());
        if (cpar != ndir && !(fs::equivalent(cpar, ndir, rec) && !rec)) return;
        const std::string fn = vx::platform::path_to_utf8(cand.filename());
        const std::string lo = to_lower_ascii(fn);
        if (ends_with_ci(lo, ".gguf")) {
          if (core_fmt != vx::ds41::sidecar::CoreFormatKind::VtqGguf) return;
          const std::string arch = peek_gguf_kv_string(cand, "general.architecture");
          const bool ds41_arch = (arch.rfind("deepseek_v41", 0) == 0 || arch.rfind("deepseek_v4", 0) == 0 ||
                                  arch.rfind("ds41", 0) == 0 || arch.rfind("dspark", 0) == 0);
          if (!ds41_arch) return;
        } else if (ends_with_ci(lo, ".vxds") || ends_with_ci(lo, ".vxengram") || ends_with_ci(lo, ".vxvis")) {
          if (core_fmt != vx::ds41::sidecar::CoreFormatKind::Vxds) return;
        } else {
          return;
        }
        mark_if_present(fn);
      };
      record_and_maybe_claim_sidecar(aux.dspark_path, allow_claim_owned_for_core);
      record_and_maybe_claim_sidecar(aux.engram_path, allow_claim_owned_for_core);
      record_and_maybe_claim_sidecar(aux.vision_path, allow_claim_owned_for_core);
      for (const auto& amb : aux.ambiguous_refs) {
        record_and_maybe_claim_sidecar(amb, /*allow_claim_owned=*/false);
      }
    };

    if (!vtq_core_files.empty()) {
      selected_fmt = SelectedCoreFmt::VtqGguf;
      owned_subpaths.clear();  // Do NOT delete unselected SafeTensors subpaths when VtqGguf is selected!
      std::map<std::string, std::vector<fs::path>> vtq_core_groups;
      for (const auto& fn : vtq_core_files) {
        const SplitShardInfo ssi = parse_split_gguf_name(fn);
        const std::string gkey = ssi.is_split
            ? ("split:" + to_lower_ascii(ssi.base_stem) + ":" + std::to_string(ssi.shard_total))
            : ("single:" + to_lower_ascii(fn));
        vtq_core_groups[gkey].push_back(dir / vx::platform::utf8_path(fn));
      }
      for (auto& [gk, paths] : vtq_core_groups) {
        (void)gk;
        std::sort(paths.begin(), paths.end());
        run_aux_for_core(paths, vx::ds41::sidecar::CoreFormatKind::VtqGguf, /*allow_claim_owned_for_core=*/true);
      }
    } else if (has_valid_raw_st_core) {
      selected_fmt = SelectedCoreFmt::RawSafetensors;
      if (ds41_owns_safetensors) {
        for (const auto& stf : st_owned_top) owned.insert(stf);
      } else {
        // P0-4 (R16): Loader (`vxds_format.cpp:982-996`) selects RawSafetensors before VXDS whenever no
        // foreign-arch `config.json` exists, yet neither DS41 `config.json` nor verified manifest proves
        // deletion ownership of these SafeTensors weights! NEVER switch deletion target to co-located VXDS —
        // refuse deletion cleanly while keeping referenced weights protected!
        owned.clear();
        owned_subpaths.clear();
        ev.delete_refused_reason =
            "selected SafeTensors checkpoint lacks DS41 config.json or explicit manifest ownership proof";
      }
    } else if (has_vxds_core) {
      selected_fmt = SelectedCoreFmt::Vxds;
      owned_subpaths.clear();
      std::vector<fs::path> vxds_core_paths;
      for (const auto& fn : vxds_core_candidates) {
        owned.insert(fn);
        vxds_core_paths.push_back(dir / vx::platform::utf8_path(fn));
      }
      std::sort(vxds_core_paths.begin(), vxds_core_paths.end());
      run_aux_for_core(vxds_core_paths, vx::ds41::sidecar::CoreFormatKind::Vxds, /*allow_claim_owned_for_core=*/true);
    }
  }

  if (!ev.delete_refused_reason.empty()) {
    ev.status = Ds41CheckStatus::Valid;
    return ev;
  }

  bool has_unowned_vxds = false;
  if (selected_fmt != SelectedCoreFmt::Vxds) {
    for (const auto& vf : vxds_core_candidates) {
      if (!owned.count(vf)) {
        has_unowned_vxds = true;
        break;
      }
    }
  }
  const bool mixed_models = dir_has_non_ds41_models(dir, enforce_canon_root, &vtq_core_files) ||
                            (has_any_cfg && !has_ds_cfg) ||
                            (has_raw_st && selected_fmt != SelectedCoreFmt::RawSafetensors) ||
                            has_unowned_vxds ||
                            (has_any_manifest && !has_verified_manifest);

  if (has_ds_cfg && (selected_fmt == SelectedCoreFmt::RawSafetensors || !mixed_models)) {
    owned.insert("config.json");
  }
  if (!mixed_models) {
    static const char* kSharedMeta[] = {
        "tokenizer.json", "tokenizer_config.json", "tokenizer.model",
        "special_tokens_map.json", "generation_config.json", "chat_template.jinja"};
    for (const char* mf : kSharedMeta) mark_if_present(mf);
  }

  // Include revision markers (`.vx_rev`, `.bxd_rev`) ONLY for files already verified as owned.
  std::vector<std::string> rev_add;
  for (const auto& fn : owned) {
    for (const char* ext : {".vx_rev", ".bxd_rev"}) {
      const std::string cand = fn + ext;
      if (dir_files_exact.count(cand)) rev_add.push_back(cand);
    }
  }
  for (const auto& r : rev_add) owned.insert(r);

  ev.claimed_filenames = owned;
  auto push_owned_checked = [&](const fs::path& ep) -> bool {
    if (enforce_canon_root) {
      if (is_symlink_or_reparse_point(ep) || !is_strictly_inside_canonical_root(ep, *enforce_canon_root)) {
        ev.status = Ds41CheckStatus::Invalid;
        ev.security_violation = true;
        ev.owned_files.clear();
        ev.error = "refusing to delete symlink/junction or path outside cache directory";
        return false;
      }
    }
    ev.owned_files.push_back(ep);
    return true;
  };
  for (const auto& fn : owned) {
    if (!push_owned_checked(dir / vx::platform::utf8_path(fn))) return ev;
  }
  // P1-3 (R10): Include ALL verified in-bundle subdirectory SafeTensors shards (and optional revision markers)
  // in `ev.owned_files` so both byte sizing and atomic `vx rm` cover 100% of verified `weight_map` shards!
  for (const auto& sp : owned_subpaths) {
    if (!push_owned_checked(sp)) return ev;
    for (const char* ext : {".vx_rev", ".bxd_rev"}) {
      fs::path rvp = sp;
      rvp += ext;
      std::error_code rec;
      if (fs::is_regular_file(rvp, rec) && !rec) {
        if (!push_owned_checked(rvp)) return ev;
      }
    }
  }
  ev.status = Ds41CheckStatus::Valid;
  return ev;
}

std::string infer_quant_tag(std::string_view stem) {
  static const char* kKnown[] = {
      "FITQ_T5", "FITQ_T4", "FITQ_T3P5", "FITQ_T3", "FITQ_T2P5", "FITQ_T2", "FITQ",
      "VTQ_T5", "VTQ_T4", "VTQ_T3P5", "VTQ_T3", "VTQ_T2P5", "VTQ_T2",
      "NVFP4", "MXFP4", "MXFP8", "FP8", "BF16", "F16",
      "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S", "Q4_0",
      "Q3_K_L", "Q3_K_M", "Q3_K_S", "Q2_K", "IQ4_XS", "IQ4_NL", "IQ3_XXS", "IQ2_XXS"};
  std::string up(stem);
  for (char& c : up) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
  }
  for (const char* tag : kKnown) {
    if (up.find(tag) != std::string::npos) return tag;
  }
  return {};
}

void attach_siblings(const fs::path& dir,
                     const fs::path& main_model,
                     bool no_drafter,
                     bool no_vision,
                     int main_model_count_in_dir,
                     DiscoveredServeBundle& out) {
  std::error_code ec;
  if (dir.empty() || !fs::is_directory(dir, ec)) return;
  const std::string main_arch = detect_main_model_arch_hint(main_model);
  const bool main_is_gemma = (main_arch.find("gemma") != std::string::npos);
  std::vector<fs::path> entries;
  for (const auto& e : fs::directory_iterator(dir, ec)) entries.push_back(e.path());
  std::sort(entries.begin(), entries.end());

  bool saw_external_vision_candidate = false;
  for (const auto& p : entries) {
    if (p == main_model) continue;
    const std::string fname = vx::platform::path_to_utf8(p.filename());
    if (fs::is_regular_file(p, ec)) {
      if (!no_vision && is_vision_gguf_file(p, fname)) {
        saw_external_vision_candidate = true;
        if (out.vision_path.empty() &&
            is_vision_compatible_with_main(main_model, main_arch, p, main_model_count_in_dir)) {
          out.vision_path = p;
        }
      } else if (!no_drafter && out.drafter_path.empty() && is_drafter_filename(fname) &&
                 is_drafter_compatible_with_main(main_model, main_arch, p, /*is_hf_dflash=*/false, main_model_count_in_dir)) {
        out.drafter_path = p;
      }
    } else if (fs::is_directory(p, ec) && !is_symlink_or_reparse_point(p)) {
      if (!no_drafter && is_hf_dflash_dir(p) &&
          is_drafter_compatible_with_main(main_model, main_arch, p, /*is_hf_dflash=*/true, main_model_count_in_dir)) {
        // P1-7: Gemma 4 HF SafeTensors DFlash dirs go into `drafter_path` (loaded by gemma4_engine.cu:744);
        // Qwen HF DFlash2 dirs go strictly into `dflash_dir` (NEVER into GGUF/MTP `drafter_path`).
        if (main_is_gemma) {
          if (out.drafter_path.empty()) out.drafter_path = p;
        } else {
          if (out.dflash_dir.empty()) out.dflash_dir = p;
        }
      }
    }
  }
  if (!no_vision && out.vision_path.empty() && saw_external_vision_candidate) {
    // P1-6: Prevent `gpu_backend.cpp` -> `vision::discover_mmproj_path()` from blindly re-attaching an
    // external mmproj file that failed architecture compatibility checks here, while keeping built-in ViT intact!
    out.vision_external_suppressed = true;
  }
}

struct ScannedServeEntry {
  fs::path path;  // Primary file (shard 1 for split GGUF) or DS41 dir
  std::vector<fs::path> shard_paths;  // Exact verified 1-per-index shard paths (1..N) for split GGUF
  std::string base_name;
  uint64_t total_bytes = 0;
  int shard_count = 1;
  bool is_split = false;
  bool is_fitq = false;
  bool is_ds41_dir = false;
};

struct BlockedServeEntry {
  fs::path dir_path{};
  fs::path manifest_dir_path{};             // P0-2 (R13): Owning manifest dir when `dir_path` is a relative subpath!
  bool is_ds41_dir = false;
  bool is_split = false;
  bool is_single = false;
  std::string display_name{};               // Leaf dir name (DS41), base stem (split), or stem (single)
  std::string raw_filename{};               // Exact filename for corrupted single GGUF (P0-3)
  std::string primary_stem{};               // Shard-1 stem (or synthesized missing shard-1 stem) for split (P0-1)
  std::vector<std::string> shard_stems{};   // All present shard stems for split
  std::vector<fs::path> referenced_files{}; // P0-3 (R14): Root-scoped referenced files from initial DS41 evaluation!
  std::string reason{};
};

// Scans a single directory for complete, runnable model entries (and optionally collects rejected/blocked
// DS41 directories and invalid/incomplete/corrupt split GGUF groups for `remove_cached_serve_model`!).
std::vector<ScannedServeEntry> scan_runnable_entries_in_dir(const fs::path& dir,
                                                            const fs::path* enforce_canon_root = nullptr,
                                                            std::vector<BlockedServeEntry>* blocked_out = nullptr) {
  std::vector<ScannedServeEntry> out;
  std::error_code ec;
  if (dir.empty() || !fs::is_directory(dir, ec)) return out;

  // P1-16 + P1-8 + P1-1 + P1-2: Unified DS41 directory evaluation.
  // - `Valid`: register the DS41 directory bundle with exact owned byte sum and skip its owned files below.
  // - `DirAmbiguous`: do NOT emit a 0-byte directory model; allow healthy individual DS41 & non-DS41 GGUFs to be discovered!
  // - `Invalid`: do NOT emit a 0-byte directory model; exclude ONLY `corrupted_filenames` so broken shard groups
  //   cannot re-register as generic GGUFs while co-located healthy models stay discoverable!
  std::set<std::string> ds41_skip_files;
  const Ds41DirEval ds_eval = evaluate_ds41_dir(dir, enforce_canon_root);
  if (ds_eval.status == Ds41CheckStatus::Valid) {
    ds41_skip_files = ds_eval.claimed_filenames;
    uint64_t sum = 0;
    const auto& size_files = !ds_eval.owned_files.empty() ? ds_eval.owned_files : ds_eval.referenced_files;
    for (const auto& fp : size_files) {
      const auto sz = fs::file_size(fp, ec);
      if (!ec) sum += sz;
    }
    ScannedServeEntry ds;
    ds.path = strip_trailing_separators(dir);
    ds.base_name = dir_label_for_model_id(ds.path);
    ds.total_bytes = sum;
    ds.shard_count = 1;
    ds.is_ds41_dir = true;
    out.push_back(std::move(ds));
    if (!dir_has_non_ds41_models(dir, enforce_canon_root, &ds41_skip_files)) {
      return out;
    }
  } else if (ds_eval.status == Ds41CheckStatus::Invalid || ds_eval.status == Ds41CheckStatus::DirAmbiguous) {
    if (ds_eval.status == Ds41CheckStatus::Invalid) {
      ds41_skip_files = ds_eval.corrupted_filenames;
    }
    if (blocked_out) {
      BlockedServeEntry bd;
      bd.dir_path = strip_trailing_separators(dir);
      bd.is_ds41_dir = true;
      bd.display_name = dir_label_for_model_id(bd.dir_path);
      bd.referenced_files = ds_eval.referenced_files;
      bd.reason = ds_eval.error;
      blocked_out->push_back(std::move(bd));
      for (const auto& cs : ds_eval.corrupted_splits) {
        BlockedServeEntry bs;
        const fs::path norm_d = strip_trailing_separators(dir);
        bs.dir_path = cs.actual_dir.empty() ? norm_d : strip_trailing_separators(cs.actual_dir);
        bs.manifest_dir_path = norm_d;
        bs.is_split = true;
        bs.display_name = cs.base_stem;
        bs.primary_stem = cs.primary_stem;
        bs.shard_stems = cs.shard_stems;
        bs.reason = cs.reason;
        blocked_out->push_back(std::move(bs));
      }
      for (const auto& sg : ds_eval.corrupted_singles) {
        BlockedServeEntry bf;
        const fs::path norm_d = strip_trailing_separators(dir);
        bf.dir_path = sg.actual_dir.empty() ? norm_d : strip_trailing_separators(sg.actual_dir);
        bf.manifest_dir_path = norm_d;
        bf.is_single = true;
        bf.display_name = sg.stem;
        bf.raw_filename = sg.filename;
        bf.reason = sg.reason;
        blocked_out->push_back(std::move(bf));
      }
    }
  }

  struct SplitGroup {
    fs::path shard1_path;
    std::string of_sep = "-of-";
    int idx_digits = 5;
    int total_digits = 5;
    uint64_t total_bytes = 0;
    std::map<int, fs::path> shard_paths;
    std::vector<std::string> all_stems;
    bool inconsistent = false;
    bool all_standard_gguf_digits = true;
  };
  std::map<std::pair<std::string, int>, SplitGroup> split_groups;
  std::vector<fs::path> single_files;

  for (const auto& e : fs::directory_iterator(dir, ec)) {
    if (enforce_canon_root && is_symlink_or_reparse_point(e.path())) continue;
    if (!e.is_regular_file(ec)) continue;
    if (enforce_canon_root && !is_strictly_inside_canonical_root(e.path(), *enforce_canon_root)) continue;
    const std::string fname = vx::platform::path_to_utf8(e.path().filename());
    if (ds41_skip_files.count(fname)) continue;
    if (is_vision_gguf_file(e.path(), fname) || is_drafter_filename(fname) || is_ds41_aux_gguf_filename(fname)) continue;
    if (ends_with_ci(fname, ".fitq")) {
      single_files.push_back(e.path());
    } else if (ends_with_ci(fname, ".gguf")) {
      if (is_lora_filename_or_header(e.path(), fname)) continue;
      const SplitShardInfo sp = parse_split_gguf_name(fname);
      const uint64_t fsz = fs::file_size(e.path(), ec);
      if (sp.is_split) {
        auto& g = split_groups[{sp.base_stem, sp.shard_total}];
        g.of_sep = sp.of_sep;
        g.idx_digits = sp.idx_digits;
        g.total_digits = sp.total_digits;
        g.all_stems.push_back(vx::platform::path_to_utf8(e.path().stem()));
        if (!sp.standard_gguf_digits) g.all_standard_gguf_digits = false;
        if (sp.shard_idx < 1 || sp.shard_idx > sp.shard_total || sp.shard_total < 1) {
          g.inconsistent = true;
        } else {
          const auto [it, inserted] = g.shard_paths.emplace(sp.shard_idx, e.path());
          (void)it;
          if (!inserted) {
            g.inconsistent = true;  // Duplicate shard index (e.g. .gguf + .GGUF)!
          }
        }
        g.total_bytes += ec ? 0ull : fsz;
        if (sp.shard_idx == 1 && !g.inconsistent) g.shard1_path = e.path();
      } else {
        // P1-2 (R12): Unconditional single-GGUF integrity check! EVERY single `.gguf` file (including 0-byte,
        // HTML error pages, Git LFS pointers, truncated headers/tensors, and misnamed split shards) MUST pass
        // `peek_gguf_split_meta()` (`header_valid && full_shard_valid`) to be registered; otherwise exclude it
        // from runnable listing and register it as a `BlockedServeEntry`!
        const GgufSplitMetaPeek meta = peek_gguf_split_meta(e.path());
        if (!meta.valid_gguf || (meta.has_split_count && meta.split_count > 1u)) {
          if (blocked_out) {
            const bool is_ds41_arch = (meta.arch.rfind("deepseek_v41", 0) == 0);
            const bool is_lfs = !meta.has_gguf_magic && is_git_lfs_pointer_file(e.path());
            BlockedServeEntry bf;
            bf.dir_path = strip_trailing_separators(dir);
            bf.is_single = true;
            bf.display_name = vx::platform::path_to_utf8(e.path().stem());
            bf.raw_filename = fname;
            bf.reason = is_lfs
                ? ("Git LFS pointer instead of GGUF weights: " + fname)
                : (!meta.valid_gguf
                       ? (std::string(is_ds41_arch ? "invalid or truncated DS41 GGUF file: " : "invalid or truncated GGUF file: ") + fname)
                       : ("GGUF file " + fname + " declares split.count=" + std::to_string(meta.split_count) +
                          " without split shard filename"));
            blocked_out->push_back(std::move(bf));
          }
          continue;
        }
        single_files.push_back(e.path());
      }
    }
  }

  std::sort(single_files.begin(), single_files.end());
  for (const auto& p : single_files) {
    const std::string fname = vx::platform::path_to_utf8(p.filename());
    const uint64_t sz = fs::file_size(p, ec);
    ScannedServeEntry e;
    e.path = p;
    e.base_name = vx::platform::path_to_utf8(p.stem());
    e.total_bytes = ec ? 0ull : sz;
    e.shard_count = 1;
    e.is_split = false;
    e.is_fitq = ends_with_ci(fname, ".fitq");
    out.push_back(std::move(e));
  }

  for (const auto& [key, g] : split_groups) {
    const auto& [stem, shard_total] = key;
    std::string split_err;
    if (!validate_split_gguf_group(stem, shard_total, g.shard_paths, g.inconsistent,
                                   g.all_standard_gguf_digits, split_err) ||
        g.shard1_path.empty()) {
      if (blocked_out) {
        BlockedServeEntry bs;
        bs.dir_path = strip_trailing_separators(dir);
        bs.is_split = true;
        bs.display_name = stem;
        // P0-1 (R10): Always synthesize canonical shard-1 stem when shard #1 is missing!
        bs.primary_stem = !g.shard1_path.empty()
                              ? vx::platform::path_to_utf8(g.shard1_path.stem())
                              : synthesize_shard1_stem(stem, g.idx_digits, g.total_digits, shard_total, g.of_sep);
        bs.shard_stems = g.all_stems;
        bs.reason = split_err.empty() ? ("invalid or incomplete split GGUF set '" + stem + "'") : split_err;
        blocked_out->push_back(std::move(bs));
      }
      continue;
    }
    ScannedServeEntry e;
    e.path = g.shard1_path;
    e.shard_paths.reserve(g.shard_paths.size());
    for (const auto& [idx, spath] : g.shard_paths) {
      (void)idx;
      e.shard_paths.push_back(spath);
    }
    e.base_name = stem;
    e.total_bytes = g.total_bytes;
    e.shard_count = shard_total;
    e.is_split = true;
    out.push_back(std::move(e));
  }
  return out;
}

// Per-index-file SafeTensors tracking (P0-1 + P0-3 R16): tracks EVERY individual `*.safetensors.index.json`
// file so unowned sibling/same-dir indexes (e.g. `B/model.alt.safetensors.index.json`) are NEVER skipped!
struct StandaloneStIndexInfo {
  fs::path index_path{};
  fs::path dir_path{};
  fs::path root_dir{};
  std::string label{};
};

// Canonical per-directory normalized key (case-insensitive on `_WIN32`).
std::string normalized_dir_key(const fs::path& p) {
  std::error_code cec;
  fs::path cp = fs::canonical(p, cec);
  if (cec) cp = fs::weakly_canonical(p, cec);
  const std::string s = vx::platform::path_to_utf8(strip_trailing_separators(cec ? p : cp));
  return stem_collision_key(s);
}

// Unified Deduplicated Per-Directory Normalized Stem Reservation Table (R16 P1-1 + R18 P1-1/P1-2):
// Key: `(normalized_dir_key(parent_dir), stem_collision_key(stem))`
// Value: set of unique canonical entity keys reserving that `(parent_dir, stem)` across ALL 6 sources:
//   1) Valid single-file models (`file:<canon_path>`)
//   2) Valid split GGUF groups (`split:<canon_shard1_path>`)
//   3) Valid DS41 directories (`ds41:<norm_dir>` registered in `parent_dir`)
//   4) Blocked single entries (`blocked_file:<norm_dir>/<filename>` in BOTH `dir_path` AND `manifest_dir_path`)
//   5) Blocked split entries (`blocked_split:<norm_dir>/<primary_stem>` in BOTH `dir_path` AND `manifest_dir_path`)
//   6) Blocked DS41 directories (`blocked_ds41:<norm_dir>` registered in `parent_dir`)
// Deduplicating by canonical physical entity key prevents overlapping roots (`--cache-dir cache --models-dir cache/org`)
// from double-counting the same model, AND running Phase 1 (collect ALL dirs + reservations) strictly BEFORE Phase 2
// (assign listing IDs) ensures `vx list` IDs and `vx rm` collision resolution share the EXACT SAME reservation set!
using DirStemReservationMap = std::map<std::pair<std::string, std::string>, std::unordered_set<std::string>>;

struct UnifiedModelEntry {
  std::string final_id;      // Final ID displayed by `vx list` (post multi-root disambiguation)
  std::string raw_id;        // Per-root ID prior to multi-root disambiguation
  fs::path root_dir;         // Canonical root directory owning this entry
  bool is_cache = false;     // True ONLY when strictly inside `canonical_cache_root`
  std::vector<std::string> extra_root_aliases;  // P0-1 (R21): Relative aliases under secondary overlapping search roots
  DiscoveredServeBundle bundle;
};

struct UnifiedBlockedEntry {
  std::string final_id;      // Allocated ID post multi-root collision resolution (NEVER shadowing runnable final_id!)
  std::string raw_id;        // Per-root natural ID prior to multi-root disambiguation
  fs::path root_dir;
  std::string root_label;
  bool is_cache = false;
  BlockedServeEntry entry;
};

struct UnifiedModelIndex {
  std::vector<UnifiedModelEntry> runnable;
  std::vector<UnifiedBlockedEntry> blocked;
  std::vector<StandaloneStIndexInfo> st_indexes;
  std::vector<std::string> st_index_errors;
  DirStemReservationMap dir_stem_reservations;
};

// P0-1 (R22): Single canonical blocked-entry alias generator shared identically by BOTH Phase-1 pre-reservation
// (`reserved_native_ids_*`) AND `remove_cached_serve_model()` blocked lookup so short/qualified blocked aliases
// (including subdir incomplete splits like `repo/ds-3-00001-of-00002.gguf` -> `ds-3`) can NEVER diverge!
void collect_blocked_entry_aliases(const BlockedServeEntry& be,
                                   const fs::path& root_dir,
                                   const std::string& raw_id,
                                   std::vector<std::string>& out) {
  auto emit = [&](const std::string& a) {
    if (!a.empty()) out.push_back(a);
  };
  const std::string rel_dir = (be.dir_path == root_dir) ? std::string() : relative_dir_label(be.dir_path, root_dir);
  const bool in_subdir = !rel_dir.empty();
  emit(raw_id);
  if (be.is_ds41_dir) {
    const std::string raw_dir = vx::platform::path_to_utf8(be.dir_path.filename());
    emit(be.display_name);
    if (raw_dir != rel_dir) emit(raw_dir);
  } else if (be.is_split) {
    emit(be.primary_stem);
    emit(be.display_name);
    if (in_subdir) {
      emit(rel_dir + "/" + be.display_name);
      emit(rel_dir + "/" + be.primary_stem);
    }
    for (const auto& sst : be.shard_stems) {
      emit(sst);
      if (in_subdir) emit(rel_dir + "/" + sst);
    }
    if (!be.manifest_dir_path.empty() && be.manifest_dir_path != be.dir_path) {
      const std::string man_rel =
          (be.manifest_dir_path == root_dir) ? std::string() : relative_dir_label(be.manifest_dir_path, root_dir);
      if (!man_rel.empty()) {
        emit(man_rel + "/" + be.display_name);
        emit(man_rel + "/" + be.primary_stem);
        for (const auto& sst : be.shard_stems) emit(man_rel + "/" + sst);
      }
    }
  } else if (be.is_single) {
    emit(be.display_name);
    emit(be.raw_filename);
    if (in_subdir) emit(rel_dir + "/" + be.raw_filename);
    if (!be.manifest_dir_path.empty() && be.manifest_dir_path != be.dir_path) {
      const std::string man_rel =
          (be.manifest_dir_path == root_dir) ? std::string() : relative_dir_label(be.manifest_dir_path, root_dir);
      if (!man_rel.empty()) {
        emit(man_rel + "/" + be.display_name);
        emit(man_rel + "/" + be.raw_filename);
      }
    }
  }
}

// P1-2 + P1-3 (R19): Global multi-root two-phase indexer — ONE single source of truth shared by
// `scan_serve_models_dir`, `scan_serve_models_dirs`, `list_cached_serve_models`, AND `remove_cached_serve_model`:
//   - Global Phase 1 scans ALL search roots (Level 0/1/2), deduplicates physical entries across overlapping roots,
//     and populates ONE complete global `idx.dir_stem_reservations` table BEFORE any ID is assigned!
//   - Global Phase 2 assigns per-root IDs using the finalized global reservation table & case-normalized `used_ids`
//     (disambiguating BOTH colliding single files with extension AND colliding DS41 directories with `-2`..)!
//   - Global Phase 3 resolves cross-root ID collisions via `root_label/` prefixing!
UnifiedModelIndex build_unified_model_index(const std::vector<fs::path>& dirs,
                                            bool first_is_cache,
                                            bool no_drafter,
                                            bool no_vision,
                                            bool collect_blocked = false) {
  UnifiedModelIndex idx;
  std::error_code ec;

  auto canon_entity_path = [](const fs::path& p) -> std::string {
    std::error_code cec;
    fs::path cp = fs::canonical(p, cec);
    if (cec) cp = fs::weakly_canonical(p, cec);
    return stem_collision_key(vx::platform::path_to_utf8(strip_trailing_separators(cec ? p : cp)));
  };
  auto is_hidden_internal_dir = [](const fs::path& p) {
    const std::string fn = vx::platform::path_to_utf8(p.filename());
    return !fn.empty() && fn[0] == '.';
  };
  auto add_reservation = [&](const std::string& target_dkey, std::string_view stem, const std::string& entity_key) {
    if (target_dkey.empty() || stem.empty() || entity_key.empty()) return;
    idx.dir_stem_reservations[{target_dkey, stem_collision_key(stem)}].insert(entity_key);
  };

  struct RootScanInfo {
    fs::path root;
    std::string root_label;
    bool is_cache = false;
  };
  struct RawModelEntry {
    size_t root_pos = 0;
    fs::path dir;
    bool is_root_dir = false;
    std::string dkey;
    int dir_entry_count = 0;
    ScannedServeEntry entry;
  };
  struct DirToScan {
    fs::path path;
    bool is_root = false;
  };

  struct RunnableRootView {
    size_t root_pos = 0;
    fs::path dir;
    bool is_root_dir = false;
    std::string dkey;
    size_t raw_entry_idx = 0;
  };
  std::vector<RootScanInfo> roots_info;
  std::vector<RawModelEntry> raw_entries;
  std::vector<RunnableRootView> runnable_root_views;
  std::set<std::string> seen_roots;
  std::unordered_map<std::string, size_t> seen_runnable_path_to_idx;
  std::set<std::string> seen_blocked_keys;
  std::set<std::string> seen_st_indexes;
  // P0-2 (R20): Pre-reserve EVERY native runnable & blocked ID unconditionally (regardless of `collect_blocked`)
  // BEFORE assigning any synthetic `-2`, `-3`, ... suffix so synthesized IDs NEVER steal a sibling's native name!
  std::vector<std::set<std::string>> reserved_native_ids_per_root;
  std::set<std::string> reserved_native_ids_all;
  // P1-1 (R20): Determine `is_cache` from actual canonical containment inside `cache_root` (not first-discovering
  // search root!) so deep models physically inside `cache/` discovered via `--models-dir cache/org` stay deletable!
  const fs::path canonical_cache_root =
      (first_is_cache && !dirs.empty()) ? resolve_existing_dir_canonical(dirs[0]) : fs::path{};

  // Global Phase 1: Discover all physical entries, blocked entries, SafeTensors indexes, and stem reservations
  // across ALL search roots BEFORE assigning any listing ID!
  for (size_t i = 0; i < dirs.size(); ++i) {
    const fs::path root = resolve_existing_dir_canonical(dirs[i]);
    if (root.empty()) continue;
    const std::string rkey = stem_collision_key(vx::platform::path_to_utf8(root));
    if (!seen_roots.insert(rkey).second) continue;
    const bool is_cache_root = first_is_cache && (i == 0);
    std::string rlbl = dir_label_for_model_id(root);
    if (rlbl.empty()) rlbl = "root" + std::to_string(roots_info.size() + 1);
    const size_t root_pos = roots_info.size();
    roots_info.push_back(RootScanInfo{root, rlbl, is_cache_root});
    reserved_native_ids_per_root.emplace_back();

    std::vector<DirToScan> dirs_to_scan;
    dirs_to_scan.push_back(DirToScan{strip_trailing_separators(root), true});
    std::vector<fs::path> level1;
    for (const auto& e : fs::directory_iterator(root, ec)) {
      const fs::path ep = root / e.path().filename();
      if (is_hidden_internal_dir(ep) || is_symlink_or_reparse_point(ep)) continue;
      if (e.is_directory(ec)) level1.push_back(ep);
    }
    std::sort(level1.begin(), level1.end());
    for (const auto& sub : level1) {
      if (is_hf_dflash_dir(sub)) continue;
      dirs_to_scan.push_back(DirToScan{strip_trailing_separators(sub), false});
      std::vector<fs::path> level2;
      for (const auto& e2 : fs::directory_iterator(sub, ec)) {
        const fs::path ep2 = sub / e2.path().filename();
        if (is_hidden_internal_dir(ep2) || is_symlink_or_reparse_point(ep2)) continue;
        if (e2.is_directory(ec)) level2.push_back(ep2);
      }
      std::sort(level2.begin(), level2.end());
      for (const auto& sub2 : level2) {
        if (is_hf_dflash_dir(sub2)) continue;
        dirs_to_scan.push_back(DirToScan{strip_trailing_separators(sub2), false});
      }
    }

    for (const auto& item : dirs_to_scan) {
      const fs::path& d = item.path;
      if (!item.is_root && !is_strictly_inside_canonical_root(d, root)) continue;
      const std::string dkey = normalized_dir_key(d);
      if (collect_blocked) {
        const StIndexListResult idx_res = list_safetensors_index_files(d);
        const std::string dir_lbl = item.is_root ? rlbl : relative_dir_label(d, root);
        if (idx_res.had_error) {
          idx.st_index_errors.push_back(
              (dir_lbl.empty() ? vx::platform::path_to_utf8(d) : dir_lbl) + " (" + idx_res.error_detail + ")");
        }
        for (const auto& idx_p : idx_res.files) {
          const std::string fn = vx::platform::path_to_utf8(idx_p.filename());
          const std::string ikey = dkey + "/" + stem_collision_key(fn);
          if (!seen_st_indexes.insert(ikey).second) continue;
          const std::string lbl = dir_lbl.empty() ? fn : (dir_lbl + "/" + fn);
          idx.st_indexes.push_back(StandaloneStIndexInfo{idx_p, d, root, lbl});
        }
      }
      std::vector<BlockedServeEntry> dir_blocked;
      auto entries = scan_runnable_entries_in_dir(d, &root, &dir_blocked);
      const int n_dir_entries = static_cast<int>(entries.size());

      for (auto& e : entries) {
        const std::string ek_path = canon_entity_path(e.path);
        if (!e.is_split && !e.is_ds41_dir) {
          add_reservation(dkey, vx::platform::path_to_utf8(e.path.stem()), "file:" + ek_path);
        } else if (e.is_split && !e.base_name.empty()) {
          add_reservation(dkey, e.base_name, "split:" + ek_path);
        } else if (e.is_ds41_dir && !e.base_name.empty() && d.has_parent_path()) {
          add_reservation(normalized_dir_key(d.parent_path()), e.base_name, "ds41:" + dkey);
        }
        // P0-1 (R21): Record EVERY root occurrence BEFORE physical deduplication so secondary overlapping
        // roots still pre-reserve their native relative IDs and expose relative aliases cleanly!
        auto [it_seen, inserted] = seen_runnable_path_to_idx.emplace(ek_path, raw_entries.size());
        const size_t entry_idx = it_seen->second;
        if (inserted) {
          raw_entries.push_back(RawModelEntry{root_pos, d, item.is_root, dkey, n_dir_entries, std::move(e)});
        }
        runnable_root_views.push_back(RunnableRootView{root_pos, d, item.is_root, dkey, entry_idx});
      }

      for (auto& be : dir_blocked) {
        const std::string be_dkey = normalized_dir_key(be.dir_path);
        std::string b_dedup_key;
        if ((be.is_single || be.is_split) && !be.display_name.empty()) {
          const std::string ek = be.is_split
              ? ("blocked_split:" + be_dkey + "/" + stem_collision_key(be.primary_stem.empty() ? be.display_name : be.primary_stem))
              : ("blocked_file:" + be_dkey + "/" + stem_collision_key(be.raw_filename.empty() ? be.display_name : be.raw_filename));
          add_reservation(be_dkey, be.display_name, ek);
          if (!be.manifest_dir_path.empty()) {
            add_reservation(normalized_dir_key(be.manifest_dir_path), be.display_name, ek);
          }
          b_dedup_key = ek + "|" + normalized_dir_key(be.manifest_dir_path);
        } else if (be.is_ds41_dir && !be.display_name.empty() && be.dir_path.has_parent_path()) {
          b_dedup_key = "blocked_ds41:" + be_dkey;
          add_reservation(normalized_dir_key(be.dir_path.parent_path()), be.display_name, b_dedup_key);
        } else {
          b_dedup_key = "blocked_other:" + be_dkey + "/" + stem_collision_key(be.display_name);
        }

        const std::string rel_dir = (be.dir_path == root) ? std::string() : relative_dir_label(be.dir_path, root);
        const bool in_subdir = !rel_dir.empty();
        std::string b_raw_id;
        if (be.is_ds41_dir) {
          b_raw_id = in_subdir ? rel_dir : be.display_name;
        } else if (be.is_split) {
          b_raw_id = in_subdir ? (rel_dir + "/" + be.primary_stem) : be.primary_stem;
        } else {
          b_raw_id = in_subdir ? (rel_dir + "/" + be.display_name) : be.display_name;
        }
        // P0-1 (R22): Reserve EVERY alias produced by the shared `collect_blocked_entry_aliases()` helper
        // (including short base names like `ds-3` for `repo/ds-3-00001-of-00002.gguf`!) BEFORE auto-numbering!
        std::vector<std::string> blocked_aliases;
        collect_blocked_entry_aliases(be, root, b_raw_id, blocked_aliases);
        for (const auto& nid : blocked_aliases) {
          const std::string nk = stem_collision_key(nid);
          reserved_native_ids_per_root[root_pos].insert(nk);
          reserved_native_ids_all.insert(nk);
        }

        // P0-1 (R20): Key blocked dedup by `(rkey, physical_entity)` so overlapping search roots keep physical
        // entity deduplication in `dir_stem_reservations` while preserving EVERY root's relative blocked aliases!
        const std::string per_root_blocked_key = rkey + "|" + b_dedup_key;
        if (collect_blocked && seen_blocked_keys.insert(per_root_blocked_key).second) {
          const bool blocked_in_cache =
              !canonical_cache_root.empty() &&
              (is_strictly_inside_canonical_root(be.dir_path, canonical_cache_root) ||
               be.dir_path == canonical_cache_root ||
               (!be.manifest_dir_path.empty() &&
                (is_strictly_inside_canonical_root(be.manifest_dir_path, canonical_cache_root) ||
                 be.manifest_dir_path == canonical_cache_root)));
          idx.blocked.push_back(UnifiedBlockedEntry{b_raw_id, b_raw_id, root, rlbl, blocked_in_cache, std::move(be)});
        }
      }
    }
  }

  // P0-1 + P0-2 (R21): Single shared native-name spec helper used identically by BOTH pre-reservation across
  // ALL root occurrences AND Phase 2 listing ID assignment (including valid split GGUF base names!).
  struct NativeNameSpec {
    std::string rel_dir;
    std::string raw_stem;
    std::string raw_filename;
    std::string intrinsic_name;
    bool dup_ext_single = false;
    bool ds41_stem_collides = false;
  };
  auto compute_native_name_spec = [&](size_t rpos,
                                      const fs::path& d,
                                      bool is_root_dir,
                                      const std::string& dkey,
                                      const ScannedServeEntry& e) -> NativeNameSpec {
    const auto& ri = roots_info[rpos];
    NativeNameSpec spec;
    spec.rel_dir = is_root_dir ? std::string() : relative_dir_label(d, ri.root);
    spec.raw_stem = e.is_ds41_dir ? e.base_name : vx::platform::path_to_utf8(e.path.stem());
    spec.raw_filename = e.is_ds41_dir ? e.base_name : vx::platform::path_to_utf8(e.path.filename());
    const std::string res_dkey =
        (e.is_ds41_dir && d.has_parent_path()) ? normalized_dir_key(d.parent_path()) : dkey;
    const auto res_it = idx.dir_stem_reservations.find({res_dkey, stem_collision_key(spec.raw_stem)});
    const size_t res_cnt = (res_it != idx.dir_stem_reservations.end()) ? res_it->second.size() : 0u;
    spec.dup_ext_single = (!e.is_split && !e.is_ds41_dir && res_cnt > 1u);
    spec.ds41_stem_collides = (e.is_ds41_dir && d.has_parent_path() && res_cnt > 1u);
    if (e.is_ds41_dir) {
      spec.intrinsic_name = (!is_root_dir && !spec.rel_dir.empty()) ? spec.rel_dir : spec.raw_stem;
    } else {
      const std::string leaf = spec.dup_ext_single ? spec.raw_filename : spec.raw_stem;
      spec.intrinsic_name = (!is_root_dir && !spec.rel_dir.empty()) ? (spec.rel_dir + "/" + leaf) : leaf;
    }
    return spec;
  };
  auto qualify_rel = [](bool is_root_dir, const std::string& rel_dir, const std::string& leaf) -> std::string {
    if (leaf.empty()) return {};
    return (!is_root_dir && !rel_dir.empty()) ? (rel_dir + "/" + leaf) : leaf;
  };

  // Pre-pass (P0-1 + P0-2 R21): Reserve EVERY runnable entry's native IDs & base-name aliases across ALL
  // search roots (BEFORE physical dedup!) and collect secondary-root relative aliases on each entry!
  std::vector<std::vector<std::string>> extra_aliases_per_entry(raw_entries.size());
  for (const auto& rv : runnable_root_views) {
    const auto& re = raw_entries[rv.raw_entry_idx];
    const auto& e = re.entry;
    const NativeNameSpec spec = compute_native_name_spec(rv.root_pos, rv.dir, rv.is_root_dir, rv.dkey, e);
    auto reserve_native = [&](const std::string& nid) {
      if (nid.empty()) return;
      const std::string nk = stem_collision_key(nid);
      reserved_native_ids_per_root[rv.root_pos].insert(nk);
      reserved_native_ids_all.insert(nk);
    };
    const std::string q_filename = qualify_rel(rv.is_root_dir, spec.rel_dir, spec.raw_filename);
    const std::string q_stem = qualify_rel(rv.is_root_dir, spec.rel_dir, spec.raw_stem);
    const std::string q_base = qualify_rel(rv.is_root_dir, spec.rel_dir, e.base_name);

    reserve_native(spec.intrinsic_name);
    if (!e.is_split && !e.is_ds41_dir) {
      reserve_native(q_filename);
      reserve_native(q_stem);
      reserve_native(spec.raw_filename);
      reserve_native(spec.raw_stem);
    } else if (e.is_split && !e.base_name.empty()) {
      // P0-2 (R21) + P0-1 (R22): Reserve shard-1 stem AND base name (qualified & short) for valid split GGUFs!
      reserve_native(q_base);
      reserve_native(e.base_name);
      reserve_native(spec.raw_stem);
    } else if (e.is_ds41_dir && !e.base_name.empty()) {
      reserve_native(e.base_name);
    }

    if (rv.root_pos != re.root_pos) {
      auto& ea = extra_aliases_per_entry[rv.raw_entry_idx];
      auto push_extra = [&](const std::string& a) {
        if (!a.empty()) ea.push_back(a);
      };
      push_extra(spec.intrinsic_name);
      if (!e.is_split && !e.is_ds41_dir) {
        push_extra(q_filename);
        push_extra(q_stem);
      } else if (e.is_split && !e.base_name.empty()) {
        push_extra(q_base);
      }
    }
  }

  // Global Phase 2: Assign deterministic per-root listing IDs using the FINALIZED global reservation map,
  // pre-reserved native IDs, and `stem_collision_key`-normalized per-root `used_ids`!
  struct TaggedBundle {
    std::string root_label;
    fs::path root_dir;
    bool is_cache = false;
    std::vector<std::string> extra_root_aliases;
    DiscoveredServeBundle b;
  };
  std::vector<TaggedBundle> collected;
  collected.reserve(raw_entries.size());
  std::vector<std::set<std::string>> used_ids_per_root(roots_info.size());
  std::unordered_map<std::string, int> id_counts;

  for (size_t entry_i = 0; entry_i < raw_entries.size(); ++entry_i) {
    const auto& re = raw_entries[entry_i];
    const auto& ri = roots_info[re.root_pos];
    auto& used_ids = used_ids_per_root[re.root_pos];
    const fs::path& d = re.dir;
    const bool is_root_dir = re.is_root_dir;
    const auto& e = re.entry;
    const NativeNameSpec spec = compute_native_name_spec(re.root_pos, d, is_root_dir, re.dkey, e);

    DiscoveredServeBundle b{};
    b.model_path = e.path;
    b.shard_paths = e.shard_paths;
    b.total_bytes = e.total_bytes;
    b.shard_count = e.shard_count;
    b.is_fitq = e.is_fitq;
    b.is_ds41_dir = e.is_ds41_dir;
    b.display_name = e.base_name;
    b.source_dir = vx::platform::path_to_utf8(e.is_ds41_dir ? d.parent_path() : d);
    b.quant_tag = e.is_ds41_dir ? std::string("DS41") : infer_quant_tag(e.base_name);
    if (b.is_fitq && b.quant_tag.empty()) b.quant_tag = "FITQ";

    auto allocate_synthetic_id = [&](const std::string& base) -> std::string {
      int suffix = 2;
      while (true) {
        std::string cand = base + "-" + std::to_string(suffix++);
        const std::string ck = stem_collision_key(cand);
        if (used_ids.count(ck) == 0 &&
            reserved_native_ids_per_root[re.root_pos].count(ck) == 0 &&
            reserved_native_ids_all.count(ck) == 0) {
          used_ids.insert(ck);
          return cand;
        }
      }
    };

    std::string id = spec.intrinsic_name;
    if (spec.ds41_stem_collides) {
      // P1-2 (R19) + P0-2 (R20) + P0-1/P0-2 (R21): Reserve colliding bare/dir-qualified DS41 name and
      // synthesize a suffix unused in BOTH `used_ids` AND pre-reserved native runnable/split/blocked IDs!
      used_ids.insert(stem_collision_key(spec.intrinsic_name));
      id = allocate_synthetic_id(spec.intrinsic_name);
    } else if (!used_ids.insert(stem_collision_key(id)).second) {
      id = allocate_synthetic_id(spec.intrinsic_name);
    }
    if (!e.is_split && !e.is_ds41_dir) {
      used_ids.insert(stem_collision_key(qualify_rel(is_root_dir, spec.rel_dir, spec.raw_filename)));
      if (spec.dup_ext_single) {
        used_ids.insert(stem_collision_key(qualify_rel(is_root_dir, spec.rel_dir, spec.raw_stem)));
      }
    }
    b.model_id = id;
    if (!e.is_ds41_dir) {
      attach_siblings(d, b.model_path, no_drafter, no_vision, re.dir_entry_count, b);
    }
    const bool entry_is_cache =
        !canonical_cache_root.empty() && is_strictly_inside_canonical_root(b.model_path, canonical_cache_root);
    id_counts[stem_collision_key(b.model_id)]++;
    collected.push_back(TaggedBundle{
        ri.root_label, ri.root, entry_is_cache, std::move(extra_aliases_per_entry[entry_i]), std::move(b)});
  }

  // Global Phase 3: Cross-root ID disambiguation via `root_label/` prefixing (case-normalized on `_WIN32`).
  // P0-2 (R22): Check `reserved_native_ids_all` on BOTH the initial `root_label/raw_id` AND every retry candidate
  // so auto-prefixed IDs NEVER shadow a real relative/native ID from an overlapping root (e.g. `models/m`)!
  std::set<std::string> final_ids;
  for (const auto& tb : collected) {
    const std::string k = stem_collision_key(tb.b.model_id);
    if (id_counts[k] == 1) final_ids.insert(k);
  }
  auto phase3_slot_free = [&](const std::string& cand) -> bool {
    const std::string ck = stem_collision_key(cand);
    return final_ids.count(ck) == 0 && reserved_native_ids_all.count(ck) == 0;
  };
  idx.runnable.reserve(collected.size());
  for (auto& tb : collected) {
    const std::string raw_id = tb.b.model_id;
    if (id_counts[stem_collision_key(raw_id)] > 1) {
      std::string cand = tb.root_label + "/" + raw_id;
      if (!phase3_slot_free(cand)) {
        int suf = 2;
        do {
          cand = tb.root_label + "-" + std::to_string(suf++) + "/" + raw_id;
        } while (!phase3_slot_free(cand));
      }
      final_ids.insert(stem_collision_key(cand));
      tb.b.model_id = std::move(cand);
    }
    UnifiedModelEntry ue;
    ue.final_id = tb.b.model_id;
    ue.raw_id = raw_id;
    ue.root_dir = std::move(tb.root_dir);
    ue.is_cache = tb.is_cache;
    ue.extra_root_aliases = std::move(tb.extra_root_aliases);
    ue.bundle = std::move(tb.b);
    idx.runnable.push_back(std::move(ue));
  }
  // P1-3 (R11) + P0-2 (R22): Apply the exact same ID collision-resolution rule to blocked entries without EVER
  // shadowing an already-allocated runnable `final_id` OR a pre-reserved native relative ID!
  std::unordered_map<std::string, int> blocked_raw_counts;
  for (const auto& ube : idx.blocked) {
    if (!ube.raw_id.empty()) blocked_raw_counts[stem_collision_key(ube.raw_id)]++;
  }
  for (auto& ube : idx.blocked) {
    if (ube.raw_id.empty()) continue;
    const std::string bk = stem_collision_key(ube.raw_id);
    const bool collides = (id_counts[bk] > 0) || (blocked_raw_counts[bk] > 1) || (final_ids.count(bk) > 0);
    if (!collides) {
      final_ids.insert(bk);
      ube.final_id = ube.raw_id;
    } else {
      std::string cand = ube.root_label + "/" + ube.raw_id;
      if (!phase3_slot_free(cand)) {
        int suf = 2;
        do {
          cand = ube.root_label + "-" + std::to_string(suf++) + "/" + ube.raw_id;
        } while (!phase3_slot_free(cand));
      }
      final_ids.insert(stem_collision_key(cand));
      ube.final_id = std::move(cand);
    }
  }
  return idx;
}

int64_t file_mtime_unix(const fs::path& p) {
  std::error_code ec;
  const auto ft = fs::last_write_time(p, ec);
  if (ec) return 0;
  const auto sctp = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
      ft - fs::file_time_type::clock::now() + std::chrono::system_clock::now());
  return std::chrono::duration_cast<std::chrono::seconds>(sctp.time_since_epoch()).count();
}

}  // namespace

std::filesystem::path default_vx_cache_dir(const std::filesystem::path& override_dir) {
  if (!override_dir.empty()) return override_dir;
  if (const char* env = std::getenv("VX_CACHE_DIR"); env && *env) {
    return vx::platform::utf8_path(env);
  }
#if defined(_WIN32)
  if (const char* la = std::getenv("LOCALAPPDATA"); la && *la) {
    return vx::platform::utf8_path(la) / CX_BRAND_NAME / "models";
  }
  if (const char* up = std::getenv("USERPROFILE"); up && *up) {
    return vx::platform::utf8_path(up) / ".cache" / CX_BRAND_SLUG / "models";
  }
  return fs::path("models");
#else
  if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
    return vx::platform::utf8_path(xdg) / CX_BRAND_SLUG / "models";
  }
  if (const char* home = std::getenv("HOME"); home && *home) {
    return vx::platform::utf8_path(home) / ".cache" / CX_BRAND_SLUG / "models";
  }
  return fs::path("models");
#endif
}

DiscoveredServeBundle discover_serve_bundle(const std::filesystem::path& input,
                                            bool no_drafter,
                                            bool no_vision) {
  DiscoveredServeBundle out;
  std::error_code ec;
  if (input.empty() || !fs::exists(input, ec)) return out;

  if (fs::is_regular_file(input, ec)) {
    const std::string fname = vx::platform::path_to_utf8(input.filename());
    if (!ends_with_ci(fname, ".gguf") && !ends_with_ci(fname, ".fitq")) return out;
    const fs::path parent = input.has_parent_path() ? input.parent_path() : fs::path(".");
    const SplitShardInfo sp = parse_split_gguf_name(fname);
    out.is_fitq = ends_with_ci(fname, ".fitq");
    out.source_dir = vx::platform::path_to_utf8(strip_trailing_separators(parent));

    if (sp.is_split) {
      // Require exact complete `(base_stem, shard_total)` split group on disk!
      const auto dir_entries = scan_runnable_entries_in_dir(parent);
      const ScannedServeEntry* found = nullptr;
      for (const auto& e : dir_entries) {
        if (e.is_split && e.base_name == sp.base_stem && e.shard_count == sp.shard_total) {
          found = &e;
          break;
        }
      }
      if (!found) return DiscoveredServeBundle{};  // Incomplete or duplicate-shard split GGUF group rejected!
      out.model_path = found->path;
      out.shard_paths = found->shard_paths;
      out.total_bytes = found->total_bytes;
      out.shard_count = found->shard_count;
      out.display_name = found->base_name;
      out.model_id = found->base_name;
    } else {
      out.model_path = input;
      const auto sz = fs::file_size(input, ec);
      out.total_bytes = ec ? 0ull : sz;
      out.shard_count = 1;
      out.display_name = vx::platform::path_to_utf8(input.stem());
      out.model_id = out.display_name;
    }
    out.quant_tag = infer_quant_tag(out.display_name);
    if (out.is_fitq && out.quant_tag.empty()) out.quant_tag = "FITQ";
    const int n_dir_models = static_cast<int>(scan_runnable_entries_in_dir(parent).size());
    attach_siblings(parent, out.model_path, no_drafter, no_vision, std::max(1, n_dir_models), out);
    return out;
  }

  if (!fs::is_directory(input, ec)) return out;

  auto entries = scan_runnable_entries_in_dir(input);
  if (entries.empty()) return out;

  std::sort(entries.begin(), entries.end(), [](const ScannedServeEntry& a, const ScannedServeEntry& b) {
    if (a.total_bytes != b.total_bytes) return a.total_bytes > b.total_bytes;
    return a.path < b.path;
  });
  const auto& best = entries.front();
  out.model_path = best.path;
  out.shard_paths = best.shard_paths;
  out.total_bytes = best.total_bytes;
  out.shard_count = best.shard_count;
  out.is_fitq = best.is_fitq;
  out.is_ds41_dir = best.is_ds41_dir;
  out.display_name = best.base_name;
  out.model_id = best.base_name;
  out.source_dir = vx::platform::path_to_utf8(
      strip_trailing_separators(best.is_ds41_dir ? best.path.parent_path() : best.path.parent_path()));
  out.quant_tag = best.is_ds41_dir ? std::string("DS41") : infer_quant_tag(out.display_name);
  if (out.is_fitq && out.quant_tag.empty()) out.quant_tag = "FITQ";
  if (!best.is_ds41_dir) {
    attach_siblings(input, out.model_path, no_drafter, no_vision, static_cast<int>(entries.size()), out);
  }
  return out;
}

std::vector<DiscoveredServeBundle> scan_serve_models_dir(const std::filesystem::path& dir,
                                                         bool no_drafter,
                                                         bool no_vision) {
  auto idx = build_unified_model_index({dir}, /*first_is_cache=*/false, no_drafter, no_vision, /*collect_blocked=*/false);
  std::vector<DiscoveredServeBundle> out;
  out.reserve(idx.runnable.size());
  for (auto& ue : idx.runnable) out.push_back(std::move(ue.bundle));
  return out;
}

namespace detail {
bool transactional_delete_files_in_root(const std::vector<std::filesystem::path>& files,
                                        const std::filesystem::path& parent_dir,
                                        const std::filesystem::path& canon_cache_root,
                                        const std::string& label,
                                        std::string& err_out,
                                        const std::function<void(const std::filesystem::path&)>& on_file_removed,
                                        const DeleteTxOps* ops) {
  err_out.clear();
  if (files.empty()) {
    err_out = "no deletable files for '" + label + "'";
    return false;
  }
  auto do_rename = [&](const fs::path& src, const fs::path& dst, std::error_code& ec) {
    if (ops && ops->rename_fn) ops->rename_fn(src, dst, ec);
    else fs::rename(src, dst, ec);
  };
  auto do_remove = [&](const fs::path& p, std::error_code& ec) -> bool {
    if (ops && ops->remove_fn) return ops->remove_fn(p, ec);
    return fs::remove(p, ec);
  };

  std::error_code ec;
  const auto nonce = static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count());
  const std::string tag = std::to_string(nonce);
  const fs::path stage_dir = parent_dir / (".vx_rm_stage_" + tag);
  if (!fs::create_directory(stage_dir, ec) || ec) {
    err_out = "failed creating staging directory for '" + label + "': " + ec.message();
    return false;
  }

  // Phase 1: Move ALL verified files into same-FS staging dir; on ANY failure, roll back ALL staged files
  // checking EVERY rollback rename error (`rbec`)!
  std::vector<std::pair<fs::path, fs::path>> staged;
  staged.reserve(files.size());
  auto rollback_staged = [&](const std::string& cause) -> bool {
    std::vector<std::string> rb_failures;
    for (auto it = staged.rbegin(); it != staged.rend(); ++it) {
      std::error_code rbec;
      do_rename(it->second, it->first, rbec);
      if (rbec) {
        rb_failures.push_back(vx::platform::path_to_utf8(it->first.filename()) + " (" + rbec.message() + ")");
      }
    }
    if (rb_failures.empty()) {
      std::error_code cec;
      (void)fs::remove(stage_dir, cec);
      err_out = cause + "; restored all " + std::to_string(staged.size()) + " staged file(s) cleanly";
    } else {
      std::string joined;
      for (size_t i = 0; i < rb_failures.size(); ++i) {
        if (i) joined += ", ";
        joined += rb_failures[i];
      }
      err_out = cause + "; rollback FAILED for [" + joined + "] (staged files remain in '" +
                vx::platform::path_to_utf8(stage_dir) + "')";
    }
    return false;
  };

  for (const auto& fp : files) {
    std::error_code rec;
    // Collision-free staging filename so multi-subdir shards sharing a basename never collide in `stage_dir`!
    const fs::path dst =
        stage_dir / vx::platform::utf8_path(std::to_string(staged.size()) + "_" + vx::platform::path_to_utf8(fp.filename()));
    do_rename(fp, dst, rec);
    if (rec) {
      return rollback_staged("failed staging '" + vx::platform::path_to_utf8(fp.filename()) +
                             "' for '" + label + "' (" + rec.message() + ")");
    }
    staged.emplace_back(fp, dst);
  }

  // Phase 2: Atomic logical commit — move the complete staging bundle as ONE directory into
  // `<canon_cache_root>/.vx_trash/<tag>` (ignored by all model scanners so zero broken shards can ever
  // appear in active cache directories even if physical unlink fails!).
  // P0-3: If `.vx_trash` cannot be created or verified as a directory, IMMEDIATELY roll back staged files
  // and return failure — NEVER fall through to physical unlink without a committed logical delete!
  const fs::path trash_root = canon_cache_root / ".vx_trash";
  std::error_code tec;
  fs::create_directories(trash_root, tec);
  if (tec) {
    return rollback_staged("failed creating trash directory '" + vx::platform::path_to_utf8(trash_root) +
                           "' for '" + label + "' (" + tec.message() + ")");
  }
  std::error_code tiec;
  if (!fs::is_directory(trash_root, tiec) || tiec) {
    return rollback_staged("trash path '" + vx::platform::path_to_utf8(trash_root) +
                           "' is not a directory for '" + label + "'");
  }
  const fs::path trash_bundle = trash_root / tag;
  std::error_code cmec;
  do_rename(stage_dir, trash_bundle, cmec);
  if (cmec) {
    return rollback_staged("failed committing logical delete for '" + label + "' (" + cmec.message() + ")");
  }
  const fs::path committed_dir = trash_bundle;

  // Phase 3: Physical cleanup of the logically-deleted bundle in `committed_dir`.
  size_t deleted_cnt = 0;
  std::vector<std::string> del_failures;
  for (const auto& [orig, old_dst] : staged) {
    const fs::path phys = committed_dir / old_dst.filename();
    std::error_code rec;
    if (do_remove(phys, rec) && !rec) {
      ++deleted_cnt;
      if (on_file_removed) on_file_removed(orig);
    } else {
      del_failures.push_back(vx::platform::path_to_utf8(orig.filename()) +
                             " (" + (rec ? rec.message() : "not removed") + ")");
    }
  }
  std::error_code cec;
  (void)fs::remove(committed_dir, cec);
  if (committed_dir != stage_dir) {
    std::error_code trec;
    if (fs::is_empty(trash_root, trec) && !trec) (void)fs::remove(trash_root, trec);
  }

  if (deleted_cnt != staged.size() || !del_failures.empty()) {
    std::string joined;
    for (size_t i = 0; i < del_failures.size(); ++i) {
      if (i) joined += ", ";
      joined += del_failures[i];
    }
    err_out = "logical delete committed for '" + label + "' but physical cleanup failed (" +
              std::to_string(deleted_cnt) + "/" + std::to_string(staged.size()) + " unlinked): [" + joined +
              "]; remaining files quarantined in '" + vx::platform::path_to_utf8(committed_dir) + "'";
    return false;
  }
  return true;
}
}  // namespace detail

std::vector<DiscoveredServeBundle> scan_serve_models_dirs(const std::vector<std::filesystem::path>& dirs,
                                                          bool no_drafter,
                                                          bool no_vision) {
  auto idx = build_unified_model_index(dirs, /*first_is_cache=*/false, no_drafter, no_vision, /*collect_blocked=*/false);
  std::vector<DiscoveredServeBundle> out;
  out.reserve(idx.runnable.size());
  for (auto& ue : idx.runnable) out.push_back(std::move(ue.bundle));
  return out;
}

std::vector<CachedServeModelInfo> list_cached_serve_models(
    const std::vector<std::filesystem::path>& extra_dirs,
    const std::filesystem::path& cache_dir_override) {
  std::vector<fs::path> roots;
  roots.push_back(default_vx_cache_dir(cache_dir_override));
  for (const auto& d : extra_dirs) {
    if (!d.empty()) roots.push_back(d);
  }

  auto idx = build_unified_model_index(roots, /*first_is_cache=*/true, false, false, /*collect_blocked=*/false);
  std::vector<CachedServeModelInfo> out;
  out.reserve(idx.runnable.size());
  for (auto& ue : idx.runnable) {
    CachedServeModelInfo info;
    info.id = ue.final_id;
    info.entry_path = ue.bundle.model_path;
    info.modified_unix = file_mtime_unix(ue.bundle.model_path);
    info.bundle = std::move(ue.bundle);
    out.push_back(std::move(info));
  }

  std::sort(out.begin(), out.end(), [](const CachedServeModelInfo& a, const CachedServeModelInfo& b) {
    if (a.modified_unix != b.modified_unix) return a.modified_unix > b.modified_unix;
    return a.id < b.id;
  });
  return out;
}

bool remove_cached_serve_model(std::string_view query,
                               std::string& removed_id_out,
                               std::string& err_out,
                               const std::filesystem::path& cache_dir_override,
                               const std::vector<std::filesystem::path>& extra_list_dirs) {
  removed_id_out.clear();
  err_out.clear();

  const fs::path raw_root = default_vx_cache_dir(cache_dir_override);
  std::error_code ec;
  if (!fs::is_directory(raw_root, ec)) {
    err_out = "cache directory does not exist: " + vx::platform::path_to_utf8(raw_root);
    return false;
  }
  const fs::path root = resolve_existing_dir_canonical(raw_root, &err_out);
  if (root.empty()) {
    if (err_out.empty()) err_out = "cache directory does not exist";
    return false;
  }

  std::string q = trim_ws(query);
  if (q.empty()) {
    err_out = "model name is required";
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
      const fs::path ep = root / ent.path().filename();
      const std::string dn_exact = vx::platform::path_to_utf8(ep.filename());
      if (!dn_exact.empty() && dn_exact[0] == '.') continue;
      // Include reparse-point directories in repo matching so `dir_tree_safe_to_remove` emits
      // an explicit security refusal rather than silently falling through!
      const bool looks_dir = ent.is_directory(ec) || is_symlink_or_reparse_point(ep);
      if (!looks_dir) continue;
      const std::string dn_low = to_lower_ascii(dn_exact);
      if (dn_exact == q || dn_exact == q_slug) repo_exact_matches.push_back(ep);
      if (dn_low == q_low || dn_low == q_slug_low) repo_ci_matches.push_back(ep);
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

  // Whole-repository deletion is strictly limited to explicit `hf:org/repo` / `hf://org/repo` queries!
  if (is_hf_prefix) {
    const fs::path rd = resolve_unique_repo_dir(err_out);
    if (!err_out.empty()) return false;
    if (rd.empty()) {
      err_out = "no cached repository matched '" + std::string(query) + "'";
      return false;
    }
    if (!dir_tree_safe_to_remove(rd, root)) {
      err_out = "refusing to delete symlink/junction or path outside cache directory";
      return false;
    }
    fs::remove_all(rd, ec);
    if (ec) {
      err_out = "failed to remove '" + vx::platform::path_to_utf8(rd) + "': " + ec.message();
      return false;
    }
    removed_id_out = vx::platform::path_to_utf8(rd.filename());
    return true;
  }

  // P0-1 + P0-2 (R10): Single-pass unified index collecting BOTH runnable AND blocked entries across ALL
  // search roots (cache_root + every external `--models-dir` / `./models`)!
  std::vector<fs::path> all_roots;
  all_roots.push_back(root);
  for (const auto& ed : extra_list_dirs) {
    if (!ed.empty()) all_roots.push_back(ed);
  }
  const auto index = build_unified_model_index(all_roots, /*first_is_cache=*/true, false, false, /*collect_blocked=*/true);
  const auto& unified = index.runnable;

  // P1-1 (R16 + R18): Query the EXACT SAME deduplicated `index.dir_stem_reservations` map populated by `vx list`!
  auto stem_reservation_count = [&](const fs::path& dir_p, std::string_view stem) -> size_t {
    const auto it = index.dir_stem_reservations.find({normalized_dir_key(dir_p), stem_collision_key(stem)});
    return (it != index.dir_stem_reservations.end()) ? it->second.size() : 0u;
  };

  auto build_aliases = [&](const UnifiedModelEntry& ue,
                           std::set<std::string>& exact_aliases,
                           std::set<std::string>& ci_aliases) {
    const auto& b = ue.bundle;
    const fs::path sd = strip_trailing_separators(vx::platform::utf8_path(b.source_dir));
    const std::string rel_dir = relative_dir_label(sd, ue.root_dir);
    const bool in_subdir = !rel_dir.empty();
    const std::string shard1_stem = b.is_ds41_dir ? b.display_name : vx::platform::path_to_utf8(b.model_path.stem());
    const std::string raw_filename = b.is_ds41_dir ? b.display_name : vx::platform::path_to_utf8(b.model_path.filename());
    const bool stem_unique_in_dir = (stem_reservation_count(sd, b.display_name) <= 1u);

    auto add = [&](const std::string& a, bool allow_ci) {
      if (a.empty() || a == ue.final_id) return;
      exact_aliases.insert(a);
      if (allow_ci) ci_aliases.insert(to_lower_ascii(a));
    };

    add(ue.raw_id, true);
    add(b.display_name, true);
    if (in_subdir) {
      if (b.shard_count > 1 || stem_unique_in_dir) add(rel_dir + "/" + shard1_stem, true);
      // P0-2 (R18): Always keep `rel_dir + "/" + b.display_name` visible in alias lookup (never silently
      // dropping colliding split GGUFs from `combined_ci` so `vx rm org/DS` sees ALL colliding candidates!).
      add(rel_dir + "/" + b.display_name, true);
      if (b.shard_count == 1 && !b.is_ds41_dir) {
        add(rel_dir + "/" + raw_filename, false);
        add(raw_filename, false);
      }
      if (b.shard_count > 1) add(shard1_stem, true);
    } else if (b.shard_count == 1 && !b.is_ds41_dir) {
      add(raw_filename, false);
    }
    for (const auto& ea : ue.extra_root_aliases) {
      add(ea, true);
    }
  };

  // Pass 1: Exact `final_id` match across the unified list (cache + external).
  std::vector<const UnifiedModelEntry*> final_exact;
  for (const auto& ue : unified) {
    if (ue.final_id == q) final_exact.push_back(&ue);
  }

  // Pass 2 & 3: Alias exact and case-insensitive matches across ALL unified entries (cache + external).
  std::vector<const UnifiedModelEntry*> alias_exact;
  std::vector<const UnifiedModelEntry*> combined_ci;
  for (const auto& ue : unified) {
    std::set<std::string> ex, ci;
    build_aliases(ue, ex, ci);
    if (ex.count(q) > 0) alias_exact.push_back(&ue);
    bool hit_ci = (to_lower_ascii(ue.final_id) == q_low) || (ci.count(q_low) > 0);
    if (!hit_ci) {
      for (const auto& a : ex) {
        if (to_lower_ascii(a) == q_low) {
          hit_ci = true;
          break;
        }
      }
    }
    if (hit_ci) combined_ci.push_back(&ue);
  }

  auto check_repo_conflict_for_target = [&](const UnifiedModelEntry* cand) -> bool {
    if (repo_exact_matches.empty() && repo_ci_matches.empty()) return false;
    // A DS41 bundle dir whose own path IS the matched dir is not a conflicting repo dir.
    auto check_list = [&](const std::vector<fs::path>& rds) -> bool {
      for (const auto& rd : rds) {
        if (cand && cand->bundle.is_ds41_dir) {
          std::error_code eqec;
          if (rd == cand->bundle.model_path || (fs::equivalent(rd, cand->bundle.model_path, eqec) && !eqec)) {
            continue;
          }
        }
        return true;
      }
      return false;
    };
    return check_list(repo_exact_matches) || check_list(repo_ci_matches);
  };

  auto format_candidates = [](const std::vector<const UnifiedModelEntry*>& list) -> std::string {
    std::string s;
    for (size_t i = 0; i < list.size(); ++i) {
      if (i) s += ", ";
      s += "'" + list[i]->final_id + "'";
      if (!list[i]->is_cache) s += " (external)";
    }
    return s;
  };

  // P0-1 + P0-2 + P0-3 (R10): Build blocked alias records directly from `index.blocked` covering ALL roots
  // (cache AND external `--models-dir`), ALL rejected DS41 dirs (1-2 levels), ALL rejected/missing-shard-1
  // split GGUF groups, AND ALL corrupted single DS41 GGUFs!
  struct BlockedAliasRecord {
    const UnifiedBlockedEntry* ube = nullptr;
    std::set<std::string> canonical_exact;
    std::set<std::string> all_exact;
    std::set<std::string> all_ci;
  };
  std::vector<BlockedAliasRecord> blocked_records;
  blocked_records.reserve(index.blocked.size());
  for (const auto& ube : index.blocked) {
    const auto& be = ube.entry;
    BlockedAliasRecord rec;
    rec.ube = &ube;
    auto add_b = [&](const std::string& a, bool is_canonical) {
      if (a.empty()) return;
      if (is_canonical) rec.canonical_exact.insert(a);
      rec.all_exact.insert(a);
      rec.all_ci.insert(to_lower_ascii(a));
    };
    // P1-3 (R11) + P0-1 (R22): Reserve ONLY `ube.final_id` in `canonical_exact`, and populate ALL
    // lookup aliases from the EXACT SAME `collect_blocked_entry_aliases()` helper used during pre-reservation!
    add_b(ube.final_id, /*is_canonical=*/true);
    std::vector<std::string> b_aliases;
    collect_blocked_entry_aliases(be, ube.root_dir, ube.raw_id, b_aliases);
    for (const auto& ba : b_aliases) {
      add_b(ba, false);
    }
    blocked_records.push_back(std::move(rec));
  }

  auto check_blocked_match = [&](bool canonical_only, const UnifiedModelEntry* same_dir_exact) -> bool {
    for (const auto& rec : blocked_records) {
      const auto& be = rec.ube->entry;
      bool hit = false;
      if (canonical_only) {
        hit = (rec.canonical_exact.count(q) > 0);
        if (!hit && same_dir_exact && (be.is_split || be.is_single || be.is_ds41_dir)) {
          const fs::path sd = strip_trailing_separators(vx::platform::utf8_path(same_dir_exact->bundle.source_dir));
          auto dir_matches_blocked = [&](const fs::path& bdir) -> bool {
            if (bdir.empty()) return false;
            std::error_code eqec;
            if (sd != bdir && !(fs::equivalent(sd, bdir, eqec) && !eqec)) return false;
            const std::string rel_sd =
                (bdir == rec.ube->root_dir) ? std::string() : relative_dir_label(bdir, rec.ube->root_dir);
            const std::string qualified_stem = rel_sd.empty() ? be.display_name : (rel_sd + "/" + be.display_name);
            return stem_collision_key(be.display_name) == stem_collision_key(q) ||
                   stem_collision_key(qualified_stem) == stem_collision_key(q);
          };
          // P0-2 (R14 + R20): Check same-directory blocked reservations for splits, singles, AND DS41 dirs!
          if (be.is_ds41_dir) {
            if (be.dir_path.has_parent_path() &&
                dir_matches_blocked(strip_trailing_separators(be.dir_path.parent_path()))) {
              hit = true;
            }
          } else if (dir_matches_blocked(be.dir_path) || dir_matches_blocked(be.manifest_dir_path)) {
            hit = true;
          }
        }
      } else {
        hit = (rec.all_exact.count(q) > 0) || (rec.all_ci.count(q_low) > 0) ||
              (rec.all_exact.count(q_slug) > 0) || (rec.all_ci.count(q_slug_low) > 0);
      }
      if (hit) {
        const char* kind = be.is_ds41_dir ? "DS41 bundle" : (be.is_split ? "split GGUF model" : "GGUF model");
        const char* scope = rec.ube->is_cache ? "" : " (external)";
        err_out = std::string("refusing to delete incomplete, invalid, or ambiguous ") + kind + scope + " '" +
                  std::string(query) + "': " + be.reason;
        return true;
      }
    }
    return false;
  };

  const UnifiedModelEntry* target_entry = nullptr;
  if (final_exact.size() == 1) {
    if (check_blocked_match(/*canonical_only=*/true, final_exact[0])) return false;
    if (!final_exact[0]->is_cache) {
      err_out = "model '" + final_exact[0]->final_id +
                "' is in an external directory (not cache); vx rm only removes cached models";
      return false;
    }
    target_entry = final_exact[0];
  } else if (final_exact.size() > 1) {
    err_out = "ambiguous model ID '" + std::string(query) + "' matches " + format_candidates(final_exact) +
              "; use the exact listed ID or 'hf:org/repo'";
    return false;
  } else {
    // P0-1 + P0-2 (R9): Check blocked DS41 dirs AND blocked split groups STRICTLY BEFORE alias or CI fallback!
    if (check_blocked_match(/*canonical_only=*/false, nullptr)) return false;
    if (alias_exact.size() == 1) {
#if defined(_WIN32)
      // P0-1 (R14): On Windows, check normalized same-directory stem collisions across live models BEFORE
      // allowing bare-stem alias selection — e.g. valid `M.gguf` + valid `m.fitq` in the same dir MUST refuse
      // BOTH `vx rm m` and `vx rm M` as ambiguous (requiring explicit extension IDs `m.fitq` / `M.gguf`)!
      if (combined_ci.size() > 1) {
        const fs::path cand_sd = strip_trailing_separators(vx::platform::utf8_path(alias_exact[0]->bundle.source_dir));
        std::vector<const UnifiedModelEntry*> same_dir_ci;
        same_dir_ci.push_back(alias_exact[0]);
        for (const auto* ce : combined_ci) {
          if (ce == alias_exact[0]) continue;
          const fs::path ce_sd = strip_trailing_separators(vx::platform::utf8_path(ce->bundle.source_dir));
          std::error_code eqec;
          if (ce_sd == cand_sd || (fs::equivalent(ce_sd, cand_sd, eqec) && !eqec)) {
            same_dir_ci.push_back(ce);
          }
        }
        if (same_dir_ci.size() > 1) {
          err_out = "ambiguous model ID '" + std::string(query) + "' matches " + format_candidates(same_dir_ci) +
                    " (different casing); use the exact listed ID or 'hf:org/repo'";
          return false;
        }
      }
#endif
      if (!alias_exact[0]->is_cache) {
        err_out = "model '" + alias_exact[0]->final_id +
                  "' is in an external directory (not cache); vx rm only removes cached models";
        return false;
      }
      target_entry = alias_exact[0];
    } else if (alias_exact.size() > 1) {
      err_out = "ambiguous model ID '" + std::string(query) + "' matches " + format_candidates(alias_exact) +
                "; use the exact listed ID or 'hf:org/repo'";
      return false;
    } else if (combined_ci.size() == 1) {
      if (!combined_ci[0]->is_cache) {
        err_out = "model '" + combined_ci[0]->final_id +
                  "' is in an external directory (not cache); vx rm only removes cached models";
        return false;
      }
      target_entry = combined_ci[0];
    } else if (combined_ci.size() > 1) {
      err_out = "ambiguous model ID '" + std::string(query) + "' matches " + format_candidates(combined_ci) +
                " (different casing); specify exact ID or 'hf:org/repo'";
      return false;
    }
  }

  if (target_entry != nullptr) {
    // P1-1 (R16/R18) + P0-2 (R17/R18) + P0-1 (R19): Unified same-physical-directory stem-reservation collision check
    // across ALL lookup paths (`final_exact`, `alias_exact`, `combined_ci`) AND ALL model kinds (DS41 dirs, single
    // files, AND split GGUF models with `shard_count > 1` using `display_name` as colliding stem!). Rejects any bare
    // or dir-qualified colliding stem (e.g. `vx rm org/repo/ds` when split GGUF collides with `org/repo/ds/core.vxds`),
    // while allowing disambiguated IDs (`m.fitq`, `org/ds-2`, `org/repo/ds-00001-of-00002`)!
    {
      const fs::path target_sd = strip_trailing_separators(vx::platform::utf8_path(target_entry->bundle.source_dir));
      const std::string target_stem = (target_entry->bundle.is_ds41_dir || target_entry->bundle.shard_count > 1)
          ? target_entry->bundle.display_name
          : vx::platform::path_to_utf8(target_entry->bundle.model_path.stem());
      const std::string q_leaf = (q.find('/') != std::string::npos) ? q.substr(q.rfind('/') + 1) : q;
      const bool query_matches_colliding_stem = (to_lower_ascii(q_leaf) == to_lower_ascii(target_stem));
      if (query_matches_colliding_stem && stem_reservation_count(target_sd, target_stem) > 1u) {
        std::vector<const UnifiedModelEntry*> same_dir_colliders = {target_entry};
        const std::string target_sd_key = normalized_dir_key(target_sd);
        const std::string target_stem_key = stem_collision_key(target_stem);
        for (const auto& ue : unified) {
          if (&ue == target_entry) continue;
          const fs::path ue_sd = strip_trailing_separators(vx::platform::utf8_path(ue.bundle.source_dir));
          if (normalized_dir_key(ue_sd) != target_sd_key) continue;
          const std::string ue_stem = (ue.bundle.is_ds41_dir || ue.bundle.shard_count > 1)
              ? ue.bundle.display_name
              : vx::platform::path_to_utf8(ue.bundle.model_path.stem());
          if (stem_collision_key(ue_stem) == target_stem_key) {
            same_dir_colliders.push_back(&ue);
          }
        }
        err_out = "ambiguous model ID '" + std::string(query) + "' matches " + format_candidates(same_dir_colliders) +
                  "; use the exact listed ID or 'hf:org/repo'";
        return false;
      }
    }
    if (check_repo_conflict_for_target(target_entry)) {
      err_out = "'" + std::string(query) +
                "' matches both a cached repository directory and model '" + target_entry->final_id +
                "'; use explicit 'hf:org/repo' to delete the entire repository";
      return false;
    }
    const DiscoveredServeBundle* target = &target_entry->bundle;
    if (!is_strictly_inside_canonical_root(target->model_path, root)) {
      err_out = "refusing to delete symlink/junction or path outside cache directory";
      return false;
    }
    auto prune_empty_ancestors = [&](const fs::path& start_dir) {
      fs::path prune = strip_trailing_separators(start_dir);
      while (!prune.empty() && is_strictly_inside_canonical_root(prune, root)) {
        std::error_code eec;
        if (!fs::is_empty(prune, eec) || eec) break;
        const fs::path parent = strip_trailing_separators(prune.parent_path());
        if (!fs::remove(prune, eec) || eec) break;
        prune = parent;
      }
    };
    // P0-1 (R11): Never delete ANY file (e.g. subdirectory SafeTensors shard `ds/weights/shared.safetensors`)
    // that is also owned or referenced by another registered runnable/blocked bundle or nested checkpoint!
    auto canon_file_key = [](const fs::path& p) -> std::string {
      std::error_code cec;
      fs::path cp = fs::canonical(p, cec);
      if (cec) cp = fs::weakly_canonical(p, cec);
      std::string s = vx::platform::path_to_utf8(cec ? p : cp);
#if defined(_WIN32)
      s = to_lower_ascii(s);
#endif
      return s;
    };
    // P0-1 (R17): Non-dereferenced file entry key for self-index exclusion: normalizes ONLY the parent directory
    // and keeps the exact leaf filename (case-folded ONLY on `_WIN32`), so a symlink such as
    // `A/model.safetensors.index.json -> ../B/model.safetensors.index.json` is NEVER skipped as `B`'s own index!
    auto non_deref_entry_key = [](const fs::path& p) -> std::string {
      const fs::path par = p.has_parent_path() ? p.parent_path() : fs::path(".");
      return normalized_dir_key(par) + "/" + stem_collision_key(vx::platform::path_to_utf8(p.filename()));
    };
    auto verify_no_shared_ownership = [&](const std::vector<fs::path>& target_files,
                                          const fs::path* ds41_bundle_dir) -> bool {
      std::unordered_map<std::string, std::string> other_owners;
      auto record_owner = [&](const fs::path& fp, const std::string& owner_id) {
        std::error_code fec;
        if (fs::is_regular_file(fp, fec) && !fec) {
          other_owners.emplace(canon_file_key(fp), owner_id);
        }
      };
      auto record_standalone_ds41_aux = [&](const UnifiedModelEntry& oe, const std::vector<fs::path>& core_paths) {
        if (core_paths.empty() || !is_ds41_core_gguf_file(oe.bundle.model_path)) return;
        const auto aux = vx::ds41::sidecar::resolve_aux_roles_independent(
            oe.bundle.model_path.parent_path(), core_paths, vx::ds41::sidecar::CoreFormatKind::VtqGguf);
        record_owner(aux.dspark_path, oe.final_id);
        record_owner(aux.engram_path, oe.final_id);
        record_owner(aux.vision_path, oe.final_id);
        for (const auto& amb : aux.ambiguous_refs) record_owner(amb, oe.final_id);
      };
      for (const auto& oe : unified) {
        if (&oe == target_entry) continue;
        if (oe.bundle.is_ds41_dir) {
          // P0-3 (R14): Pass `oe.root_dir` AND cache `root` consistently so in-root sibling symlinks/junctions are NEVER dropped!
          const Ds41DirEval oev = evaluate_ds41_dir(oe.bundle.model_path, &oe.root_dir, &root);
          for (const auto& ofp : oev.owned_files) record_owner(ofp, oe.final_id);
          for (const auto& rfp : oev.referenced_files) record_owner(rfp, oe.final_id);
        } else if (!oe.bundle.shard_paths.empty()) {
          for (const auto& sp : oe.bundle.shard_paths) record_owner(sp, oe.final_id);
          record_standalone_ds41_aux(oe, oe.bundle.shard_paths);
        } else {
          record_owner(oe.bundle.model_path, oe.final_id);
          record_standalone_ds41_aux(oe, {oe.bundle.model_path});
        }
      }
      for (const auto& ube : index.blocked) {
        if (!ube.entry.is_ds41_dir) continue;
        if (ds41_bundle_dir) {
          std::error_code eqec;
          if (ube.entry.dir_path == *ds41_bundle_dir ||
              (fs::equivalent(ube.entry.dir_path, *ds41_bundle_dir, eqec) && !eqec)) {
            continue;
          }
        }
        const std::string lbl = ube.final_id.empty() ? ube.entry.display_name : ube.final_id;
        // P0-3 (R14): Retain initial root-scoped `referenced_files` AND pass `&ube.root_dir` + `&root` on re-evaluation!
        for (const auto& rfp : ube.entry.referenced_files) record_owner(rfp, lbl);
        const Ds41DirEval bev = evaluate_ds41_dir(ube.entry.dir_path, &ube.root_dir, &root);
        for (const auto& ofp : bev.owned_files) record_owner(ofp, lbl);
        for (const auto& rfp : bev.referenced_files) record_owner(rfp, lbl);
      }

      // P0-1 + P0-3 (R16) + P0-1 (R17): Inspect EVERY individual `*.safetensors.index.json` file collected across
      // ALL scanned directories, skipping ONLY non-dereferenced entries that are themselves in `target_files`
      // (NEVER skipping symlinked indexes like `A/model.safetensors.index.json -> ../B/model.safetensors.index.json`
      // OR same-dir alternate indexes!), AND fail closed whenever any non-owned index fails verification!
      std::unordered_set<std::string> target_entry_keys;
      target_entry_keys.reserve(target_files.size());
      for (const auto& tfp : target_files) target_entry_keys.insert(non_deref_entry_key(tfp));
      auto is_target_own_index_entry = [&](const fs::path& idx_p) -> bool {
        return target_entry_keys.count(non_deref_entry_key(idx_p)) > 0;
      };
      std::vector<std::string> unparseable_other_indexes = index.st_index_errors;

      std::unordered_set<std::string> checked_st_index_keys;
      auto audit_st_index_entry = [&](const fs::path& idx_p,
                                      const fs::path& idx_dir,
                                      const fs::path& idx_root,
                                      const std::string& lbl) {
        if (is_target_own_index_entry(idx_p)) return;
        if (!checked_st_index_keys.insert(non_deref_entry_key(idx_p)).second) return;
        std::vector<fs::path> si_refs;
        const bool si_ok = collect_single_safetensors_index_refs(idx_p, idx_dir, si_refs, &idx_root, &root);
        for (const auto& rf : si_refs) record_owner(rf, lbl + " (safetensors index)");
        if (!si_ok) {
          unparseable_other_indexes.push_back(lbl);
        }
      };

      for (const auto& si : index.st_indexes) {
        const std::string lbl = si.label.empty() ? vx::platform::path_to_utf8(si.index_path.filename()) : si.label;
        audit_st_index_entry(si.index_path, si.dir_path, si.root_dir, lbl);
      }

      // P0-3 (R21) + P0-3/P0-4/P0-5 (R22): Whenever deleting `.safetensors` or `*.safetensors.index.json`,
      // recursively audit EVERY directory across the ENTIRE `canonical_cache_root` (and configured roots):
      //   - Skip ONLY `.` / `..` and explicitly engine-managed dirs (`.vx_trash`, `.vx_rm_stage_*`, `.vx_tmp*`),
      //     NEVER blanket-skipping user hidden dirs like `.snapshot` or `.backup`! (P0-3)
      //   - Separate per-entry `std::error_code` and propagate EVERY stat/open/step/depth error fail-closed! (P0-4)
      //   - Protect single-file `model.safetensors` AND symlink/hardlink `*.safetensors` references at any depth! (P0-5)
      const bool target_has_st_files = std::any_of(target_files.begin(), target_files.end(), [](const fs::path& fp) {
        const std::string fn = vx::platform::path_to_utf8(fp.filename());
        return ends_with_ci(fn, ".safetensors") || ends_with_ci(fn, ".safetensors.index.json");
      });
      if (target_has_st_files) {
        constexpr int kMaxStAuditDepth = 16;
        std::unordered_set<std::string> visited_audit_dirs;
        auto walk_root_st_indexes = [&](const fs::path& scan_root_raw) {
          const fs::path scan_root = resolve_existing_dir_canonical(scan_root_raw);
          if (scan_root.empty()) return;
          struct WalkNode {
            fs::path dir;
            int depth = 0;
          };
          std::vector<WalkNode> stack;
          stack.push_back(WalkNode{scan_root, 0});
          while (!stack.empty()) {
            const WalkNode cur = std::move(stack.back());
            stack.pop_back();
            const std::string cdkey = normalized_dir_key(cur.dir);
            if (!visited_audit_dirs.insert(cdkey).second) continue;
            const std::string rel_lbl =
                (cur.dir == scan_root) ? dir_label_for_model_id(scan_root) : relative_dir_label(cur.dir, scan_root);
            const StIndexListResult dir_idxs = list_safetensors_index_files(cur.dir);
            if (dir_idxs.had_error) {
              unparseable_other_indexes.push_back(
                  (rel_lbl.empty() ? vx::platform::path_to_utf8(cur.dir) : rel_lbl) +
                  " (" + dir_idxs.error_detail + ")");
            }
            for (const auto& idx_p : dir_idxs.files) {
              const std::string fn = vx::platform::path_to_utf8(idx_p.filename());
              const std::string lbl = rel_lbl.empty() ? fn : (rel_lbl + "/" + fn);
              audit_st_index_entry(idx_p, cur.dir, scan_root, lbl);
            }
            std::error_code dec;
            fs::directory_iterator dit(cur.dir, dec);
            if (dec) {
              unparseable_other_indexes.push_back(
                  (rel_lbl.empty() ? vx::platform::path_to_utf8(cur.dir) : rel_lbl) + " (directory read error)");
              continue;
            }
            for (auto it = dit; it != fs::directory_iterator(); it.increment(dec)) {
              if (dec) {
                unparseable_other_indexes.push_back(
                    (rel_lbl.empty() ? vx::platform::path_to_utf8(cur.dir) : rel_lbl) + " (directory iteration error)");
                break;
              }
              const fs::path ep = cur.dir / it->path().filename();
              const std::string fn = vx::platform::path_to_utf8(ep.filename());
              if (fn == "." || fn == ".." || is_vx_internal_dir_name(fn)) continue;
              const std::string ep_lbl = rel_lbl.empty() ? fn : (rel_lbl + "/" + fn);
              std::error_code lst_ec;
              const fs::file_status lst = fs::symlink_status(ep, lst_ec);
              if (lst_ec) {
                unparseable_other_indexes.push_back(ep_lbl + " (symlink_status error: " + lst_ec.message() + ")");
                continue;
              }
              const bool is_link = fs::is_symlink(lst) || is_symlink_or_reparse_point(ep);
              // P0-5 (R22): Protect deep single-file `model.safetensors` & symlink/hardlink `*.safetensors`!
              if (ends_with_ci(fn, ".safetensors") && !is_target_own_index_entry(ep)) {
                if (is_link) {
                  std::error_code cec;
                  const fs::path canon_ep = fs::canonical(ep, cec);
                  if (cec || canon_ep.empty()) {
                    unparseable_other_indexes.push_back(ep_lbl + " (broken safetensors link)");
                  } else {
                    std::error_code fec;
                    if (fs::is_regular_file(canon_ep, fec) && !fec) {
                      record_owner(canon_ep, ep_lbl + " (safetensors link)");
                    } else if (fec) {
                      unparseable_other_indexes.push_back(ep_lbl + " (safetensors link stat error)");
                    }
                  }
                } else if (fs::is_regular_file(lst)) {
                  if (!dir_idxs.has_default_idx && fn == "model.safetensors") {
                    record_owner(ep, ep_lbl + " (single safetensors)");
                  }
                  std::error_code hlec;
                  const uintmax_t nlinks = fs::hard_link_count(ep, hlec);
                  if (hlec) {
                    unparseable_other_indexes.push_back(ep_lbl + " (hard_link_count error)");
                  } else if (nlinks > 1) {
                    for (const auto& tfp : target_files) {
                      std::error_code eqec;
                      if (fs::equivalent(ep, tfp, eqec) && !eqec) {
                        other_owners.emplace(canon_file_key(tfp), ep_lbl + " (hardlinked safetensors)");
                      }
                    }
                  }
                }
              }
              if (is_link) continue;
              if (fs::is_directory(lst)) {
                if (cur.depth >= kMaxStAuditDepth) {
                  unparseable_other_indexes.push_back(ep_lbl + " (exceeded safetensors audit depth)");
                  continue;
                }
                stack.push_back(WalkNode{strip_trailing_separators(ep), cur.depth + 1});
              }
            }
          }
        };
        for (const auto& ar : all_roots) {
          walk_root_st_indexes(ar);
        }
      }

      // P0-2 (R12) + P0-1/P0-3 (R16) + P0-1 (R17) + P0-4 (R22): Independently scan ancestor directories (from
      // target's parent up to `root`) per individual `*.safetensors.index.json` file with full error propagation!
      const fs::path target_base_dir = ds41_bundle_dir
          ? resolve_existing_dir_canonical(*ds41_bundle_dir)
          : resolve_existing_dir_canonical(vx::platform::utf8_path(target->source_dir));
      std::vector<fs::path> unparseable_ancestor_idx_dirs;
      if (!target_base_dir.empty()) {
        fs::path anc = strip_trailing_separators(target_base_dir.parent_path());
        while (!anc.empty() && anc != target_base_dir) {
          std::error_code eqec;
          const bool at_or_inside_root =
              (anc == root) || (fs::equivalent(anc, root, eqec) && !eqec) ||
              is_strictly_inside_canonical_root(anc, root);
          if (!at_or_inside_root) break;
          const StIndexListResult anc_idx = list_safetensors_index_files(anc);
          bool anc_all_ok = !anc_idx.had_error;
          if (!anc_idx.files.empty()) {
            const std::string anc_lbl = (anc == root) ? dir_label_for_model_id(root) : relative_dir_label(anc, root);
            for (const auto& aidx : anc_idx.files) {
              if (is_target_own_index_entry(aidx)) continue;
              std::vector<fs::path> anc_refs;
              const bool aok = collect_single_safetensors_index_refs(aidx, anc, anc_refs, &root);
              const std::string fn = vx::platform::path_to_utf8(aidx.filename());
              for (const auto& rf : anc_refs) record_owner(rf, anc_lbl + " (" + fn + ")");
              if (!aok) anc_all_ok = false;
            }
          }
          if (!anc_all_ok) {
            unparseable_ancestor_idx_dirs.push_back(anc);
          }
          if (anc == root || (fs::equivalent(anc, root, eqec) && !eqec)) break;
          const fs::path par = strip_trailing_separators(anc.parent_path());
          if (par == anc) break;
          anc = par;
        }
      }

      // P1-1 (R12) + P0-2 (R16) + P0-1/P0-3 (R17) + P0-4 (R22): For nested subdirectories strictly below
      // `canon_bundle_dir` containing any target file, audit each non-owned `*.safetensors.index.json` file
      // AND separately track `sub_idx.has_default_idx` + `sub_idx.had_error`!
      const fs::path canon_bundle_dir = ds41_bundle_dir ? resolve_existing_dir_canonical(*ds41_bundle_dir) : fs::path();
      std::set<fs::path> audited_nested_dirs;
      std::vector<fs::path> unparseable_nested_dirs;
      if (ds41_bundle_dir && !canon_bundle_dir.empty()) {
        for (const auto& fp : target_files) {
          if (!fp.has_parent_path()) continue;
          fs::path cur = resolve_existing_dir_canonical(fp.parent_path());
          while (!cur.empty() && cur != canon_bundle_dir && is_strictly_inside_canonical_root(cur, canon_bundle_dir)) {
            if (audited_nested_dirs.insert(cur).second) {
              std::error_code cec;
              const std::string sub_lbl = relative_dir_label(cur, canon_bundle_dir);
              const StIndexListResult sub_idx = list_safetensors_index_files(cur);
              bool sub_all_ok = !sub_idx.had_error;
              for (const auto& sidx : sub_idx.files) {
                if (is_target_own_index_entry(sidx)) continue;
                std::vector<fs::path> nested_idx_refs;
                const bool sok = collect_single_safetensors_index_refs(sidx, cur, nested_idx_refs, &root);
                for (const auto& rf : nested_idx_refs) record_owner(rf, sub_lbl);
                if (!sok) sub_all_ok = false;
              }
              if (!sub_all_ok) {
                unparseable_nested_dirs.push_back(cur);
              }
              if (!sub_idx.has_default_idx && fs::is_regular_file(cur / "model.safetensors", cec) && !cec) {
                record_owner(cur / "model.safetensors", sub_lbl);
              }
              if (has_ds41_dir_checkpoint(cur)) {
                const Ds41DirEval sev = evaluate_ds41_dir(cur, &root);
                for (const auto& ofp : sev.owned_files) record_owner(ofp, sub_lbl);
                for (const auto& rfp : sev.referenced_files) record_owner(rfp, sub_lbl);
              }
            }
            const fs::path par = strip_trailing_separators(cur.parent_path());
            if (par == cur) break;
            cur = par;
          }
        }
      }

      for (const auto& fp : target_files) {
        const std::string ckey = canon_file_key(fp);
        if (auto it = other_owners.find(ckey); it != other_owners.end()) {
          err_out = "refusing to delete '" + target_entry->final_id + "': file '" +
                    vx::platform::path_to_utf8(fp.filename()) + "' is also referenced by bundle '" + it->second + "'";
          return false;
        }
        const std::string fn_chk = vx::platform::path_to_utf8(fp.filename());
        if (ends_with_ci(fn_chk, ".safetensors") || ends_with_ci(fn_chk, ".safetensors.index.json")) {
          if (!unparseable_other_indexes.empty()) {
            err_out = "refusing to delete '" + target_entry->final_id +
                      "': cannot verify unparseable or unsafe safetensors index '" +
                      unparseable_other_indexes.front() + "'";
            return false;
          }
          for (const auto& bad_anc : unparseable_ancestor_idx_dirs) {
            if (is_strictly_inside_canonical_root(fp, bad_anc)) {
              err_out = "refusing to delete '" + target_entry->final_id + "': cannot verify unparseable parent index in '" +
                        vx::platform::path_to_utf8(bad_anc.filename()) + "'";
              return false;
            }
          }
          for (const auto& bad_sub : unparseable_nested_dirs) {
            if (is_strictly_inside_canonical_root(fp, bad_sub)) {
              err_out = "refusing to delete '" + target_entry->final_id + "': cannot verify unparseable nested index in '" +
                        relative_dir_label(bad_sub, canon_bundle_dir) + "'";
              return false;
            }
          }
        }
      }
      return true;
    };
    if (target->is_ds41_dir) {
      // P0-1..P0-4 + P1-1 + P1-2: Unified tri-state DS41 evaluation — refuse BEFORE deleting if invalid/incomplete/unproven!
      const Ds41DirEval ds_eval = evaluate_ds41_dir(target->model_path, &root);
      if (ds_eval.security_violation) {
        err_out = "refusing to delete symlink/junction or path outside cache directory";
        return false;
      }
      if (ds_eval.status == Ds41CheckStatus::Invalid || ds_eval.status == Ds41CheckStatus::DirAmbiguous) {
        err_out = "refusing to delete incomplete or ambiguous DS41 bundle '" + target_entry->final_id + "': " + ds_eval.error;
        return false;
      }
      if (!ds_eval.delete_refused_reason.empty()) {
        err_out = "refusing to delete DS41 bundle '" + target_entry->final_id + "': " + ds_eval.delete_refused_reason;
        return false;
      }
      if (ds_eval.owned_files.empty()) {
        err_out = "no deletable DS41 bundle files found in '" + target_entry->final_id + "'";
        return false;
      }
      if (!verify_no_shared_ownership(ds_eval.owned_files, &target->model_path)) {
        return false;
      }
      if (!detail::transactional_delete_files_in_root(
              ds_eval.owned_files, target->model_path, root, target_entry->final_id, err_out)) {
        return false;
      }
      // P1-3 (R10): Prune empty subdirectories created for owned subpaths (e.g. `ds/weights/`) deepest-first!
      std::vector<fs::path> sub_parents;
      for (const auto& ofp : ds_eval.owned_files) {
        if (ofp.has_parent_path()) sub_parents.push_back(strip_trailing_separators(ofp.parent_path()));
      }
      std::sort(sub_parents.begin(), sub_parents.end(), [](const fs::path& a, const fs::path& b) {
        return vx::platform::path_to_utf8(a).size() > vx::platform::path_to_utf8(b).size();
      });
      sub_parents.erase(std::unique(sub_parents.begin(), sub_parents.end()), sub_parents.end());
      for (const auto& sp : sub_parents) {
        prune_empty_ancestors(sp);
      }
      prune_empty_ancestors(target->model_path);
      removed_id_out = target_entry->final_id;
      return true;
    }
    const fs::path sd = strip_trailing_separators(vx::platform::utf8_path(target->source_dir));
    const std::string main_fn = vx::platform::path_to_utf8(target->model_path.filename());
    const SplitShardInfo target_si = parse_split_gguf_name(main_fn);
    auto remove_sidecars = [&](const fs::path& p) {
      std::error_code rec;
      for (const char* ext : {".vx_rev", ".bxd_rev"}) {
        fs::path sp = p;
        sp += ext;
        if (fs::exists(sp, rec) && !rec && is_strictly_inside_canonical_root(sp, root)) {
          (void)fs::remove(sp, rec);
        }
      }
    };
    if (target_si.is_split) {
      std::map<int, fs::path> verified_shards;
      bool all_std_digits = true;
      for (const auto& ent : fs::directory_iterator(sd, ec)) {
        if (ec) {
          err_out = "failed scanning directory for split model '" + target_entry->final_id + "'";
          return false;
        }
        const fs::path ep = sd / ent.path().filename();
        const SplitShardInfo si = parse_split_gguf_name(vx::platform::path_to_utf8(ep.filename()));
        if (!si.is_split || si.base_stem != target_si.base_stem || si.shard_total != target_si.shard_total) {
          continue;
        }
        if (!si.standard_gguf_digits) all_std_digits = false;
        if (is_symlink_or_reparse_point(ep) || !is_strictly_inside_canonical_root(ep, root)) {
          err_out = "refusing to delete symlink/junction or path outside cache directory";
          return false;
        }
        if (si.shard_idx < 1 || si.shard_idx > si.shard_total) {
          err_out = "refusing to delete inconsistent split model '" + target_entry->final_id + "'";
          return false;
        }
        if (!verified_shards.emplace(si.shard_idx, ep).second) {
          err_out = "refusing to delete split model '" + target_entry->final_id + "': duplicate shard index " +
                    std::to_string(si.shard_idx);
          return false;
        }
      }
      if (static_cast<int>(verified_shards.size()) != target_si.shard_total ||
          verified_shards.empty() || verified_shards.begin()->first != 1 ||
          verified_shards.rbegin()->first != target_si.shard_total ||
          (!target->shard_paths.empty() && verified_shards.size() != target->shard_paths.size())) {
        err_out = "refusing to delete incomplete or modified split model '" + target_entry->final_id + "'";
        return false;
      }
      // P1-2 (R9): Shared split-GGUF integrity validator (exact same rules as discovery — rejects 0-byte, LFS
      // pointer, truncated shard, or invalid DS41 split metadata with ZERO bypass!).
      {
        std::string split_err;
        if (!validate_split_gguf_group(target_si.base_stem, target_si.shard_total, verified_shards,
                                       /*filename_inconsistent=*/false, all_std_digits, split_err)) {
          err_out = "refusing to delete invalid split model '" + target_entry->final_id + "': " + split_err;
          return false;
        }
      }

      std::vector<fs::path> shard_vec;
      shard_vec.reserve(verified_shards.size());
      for (const auto& [idx, spath] : verified_shards) {
        (void)idx;
        shard_vec.push_back(spath);
      }
      if (!verify_no_shared_ownership(shard_vec, nullptr)) {
        return false;
      }
      if (!detail::transactional_delete_files_in_root(
              shard_vec, sd, root, target_entry->final_id, err_out, remove_sidecars)) {
        return false;
      }
      prune_empty_ancestors(sd);
      removed_id_out = target_entry->final_id;
      return true;
    } else {
      if (!verify_no_shared_ownership({target->model_path}, nullptr)) {
        return false;
      }
      std::error_code rec;
      const bool ok = fs::remove(target->model_path, rec) && !rec;
      if (!ok) {
        err_out = "failed removing '" + target_entry->final_id + "': " + (rec ? rec.message() : "file not removed");
        return false;
      }
      remove_sidecars(target->model_path);
      prune_empty_ancestors(sd);
      removed_id_out = target_entry->final_id;
      return true;
    }
  }

  // Never auto-delete an entire repository directory without explicit `hf:org/repo` prefix!
  if (!repo_exact_matches.empty() || !repo_ci_matches.empty()) {
    err_out = "'" + std::string(query) +
              "' matches a cached repository directory; use explicit 'hf:org/repo' to delete an entire repository";
    return false;
  }

  err_out = "no cached model matched '" + std::string(query) + "'";
  return false;
}

bool load_serve_config_file(const std::filesystem::path& path,
                            std::map<std::string, std::string>& out_kv,
                            std::string& err_out) {
  out_kv.clear();
  err_out.clear();
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    err_out = "cannot open config file '" + vx::platform::path_to_utf8(path) + "'";
    return false;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string raw = ss.str();

  const std::string ext = to_lower_ascii(vx::platform::path_to_utf8(path.extension()));
  const std::string trimmed = trim_ws(raw);
  const bool is_json = (ext == ".json") || (!trimmed.empty() && trimmed.front() == '{');

  if (is_json) {
    try {
      const auto root = nlohmann::ordered_json::parse(raw);
      if (!root.is_object()) {
        err_out = "JSON config root must be an object";
        return false;
      }
      auto ingest_obj = [&](const nlohmann::ordered_json& obj, auto&& self) -> void {
        for (const auto& [k, v] : obj.items()) {
          if (v.is_object()) {
            self(v, self);
            continue;
          }
          const std::string nk = normalize_key(k);
          if (v.is_string()) {
            out_kv[nk] = v.get<std::string>();
          } else if (v.is_boolean()) {
            out_kv[nk] = v.get<bool>() ? "true" : "false";
          } else if (v.is_number_integer()) {
            out_kv[nk] = std::to_string(v.get<int64_t>());
          } else if (v.is_number_float()) {
            std::ostringstream os;
            os << v.get<double>();
            out_kv[nk] = os.str();
          } else if (v.is_array()) {
            const char sep = (nk == "models-dir") ? '\n' : ',';
            std::string joined;
            for (const auto& elem : v) {
              if (!joined.empty()) joined.push_back(sep);
              if (elem.is_string()) joined += elem.get<std::string>();
              else if (elem.is_number_integer()) joined += std::to_string(elem.get<int64_t>());
              else if (elem.is_number_float()) {
                std::ostringstream os;
                os << elem.get<double>();
                joined += os.str();
              } else if (elem.is_boolean()) {
                joined += elem.get<bool>() ? "true" : "false";
              }
            }
            out_kv[nk] = std::move(joined);
          }
        }
      };
      ingest_obj(root, ingest_obj);
      return true;
    } catch (const std::exception& e) {
      err_out = std::string("invalid JSON config: ") + e.what();
      return false;
    }
  }

  auto strip_toml_comment = [](std::string& s) {
    bool in_sq = false, in_dq = false, esc = false;
    for (size_t i = 0; i < s.size(); ++i) {
      const char c = s[i];
      if (esc) { esc = false; continue; }
      if (in_dq && c == '\\') { esc = true; continue; }
      if (!in_sq && c == '"') { in_dq = !in_dq; continue; }
      if (!in_dq && c == '\'') { in_sq = !in_sq; continue; }
      if (!in_sq && !in_dq && c == '#') { s.resize(i); break; }
    }
  };
  auto array_bracket_depth = [](std::string_view s) -> int {
    int depth = 0;
    bool in_sq = false, in_dq = false, esc = false;
    for (char c : s) {
      if (esc) { esc = false; continue; }
      if (in_dq && c == '\\') { esc = true; continue; }
      if (!in_sq && c == '"') { in_dq = !in_dq; continue; }
      if (!in_dq && c == '\'') { in_sq = !in_sq; continue; }
      if (!in_sq && !in_dq) {
        if (c == '[') ++depth;
        else if (c == ']') --depth;
      }
    }
    return depth;
  };
  std::istringstream lines(raw);
  std::string line;
  int line_no = 0;
  while (std::getline(lines, line)) {
    ++line_no;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    strip_toml_comment(line);
    const std::string t = trim_ws(line);
    if (t.empty()) continue;
    if (t.front() == '[' && t.back() == ']') continue;
    const size_t eq = t.find('=');
    if (eq == std::string::npos) {
      err_out = "TOML syntax error at line " + std::to_string(line_no) + ": missing '='";
      return false;
    }
    const std::string key = normalize_key(trim_ws(std::string_view(t).substr(0, eq)));
    std::string val = trim_ws(std::string_view(t).substr(eq + 1));
    // Support multi-line TOML arrays (`models_dir = [\n  "dirA",\n  "dirB"\n]`).
    if (!val.empty() && val.front() == '[') {
      int depth = array_bracket_depth(val);
      while (depth > 0 && std::getline(lines, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        strip_toml_comment(line);
        const std::string cont = trim_ws(line);
        if (cont.empty()) continue;
        val += " ";
        val += cont;
        depth = array_bracket_depth(val);
      }
      if (depth != 0) {
        err_out = "TOML syntax error at line " + std::to_string(line_no) + ": unterminated array for key '" + key + "'";
        return false;
      }
    }
    if (key.empty()) {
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
    if (val.size() >= 2 && val.front() == '[' && val.back() == ']') {
      const char sep = (key == "models-dir") ? '\n' : ',';
      std::string inner = val.substr(1, val.size() - 2);
      std::string joined;
      bool in_sq = false, in_dq = false, esc = false;
      size_t start = 0;
      for (size_t i = 0; i <= inner.size(); ++i) {
        const bool at_end = (i == inner.size());
        const char c = at_end ? ',' : inner[i];
        if (!at_end) {
          if (esc) { esc = false; continue; }
          if (in_dq && c == '\\') { esc = true; continue; }
          if (!in_sq && c == '"') { in_dq = !in_dq; continue; }
          if (!in_dq && c == '\'') { in_sq = !in_sq; continue; }
        }
        if (at_end || (!in_sq && !in_dq && c == ',')) {
          std::string uq = unquote(std::string_view(inner).substr(start, i - start));
          if (!uq.empty()) {
            if (!joined.empty()) joined.push_back(sep);
            joined += uq;
          }
          start = i + 1;
        }
      }
      out_kv[key] = std::move(joined);
    } else {
      out_kv[key] = unquote(val);
    }
  }
  return true;
}

size_t levenshtein_distance(std::string_view a, std::string_view b) {
  const size_t n = a.size();
  const size_t m = b.size();
  if (n == 0) return m;
  if (m == 0) return n;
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

std::string suggest_closest_option(std::string_view unknown,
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

std::string format_serve_bytes(uint64_t bytes) {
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

}  // namespace vx::serve
