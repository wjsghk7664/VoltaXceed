#pragma once
// Shared DeepSeek-V4.1 ("deepseek_v41") auxiliary sidecar selection helpers used by BOTH
// `src/ds41/vxds_format.cpp` (loader) and `src/serve/bundle_discovery.cpp` (discovery & safe deletion),
// active identically in BOTH `CX_ENABLE_DS41=ON` and `CX_ENABLE_DS41=OFF` builds!
// Zero CUDA or heavy runtime dependencies — pure C++20 std::filesystem + std::string.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace vx::ds41::sidecar {

enum class CoreFormatKind {
  Vxds,
  VtqGguf,
  Any,
};

inline std::string to_lower_ascii(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

inline bool ends_with(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

inline bool starts_with(const std::string& s, const std::string& pre) {
  return s.size() >= pre.size() && s.compare(0, pre.size(), pre) == 0;
}

inline bool is_sidecar_gguf_filename(const std::string& fn_lower) {
  return fn_lower.find("dspark") != std::string::npos ||
         fn_lower.find("engram") != std::string::npos ||
         fn_lower.find("vision") != std::string::npos ||
         fn_lower.find("mmproj") != std::string::npos;
}

struct GgufSplitName {
  std::string stem;        // prefix before "-NNNNN-of-MMMMM.gguf"
  std::string stem_lower;  // ASCII lowercased stem
  uint32_t shard_no_1 = 0; // 1-based NNNNN
  uint32_t shard_cnt = 0;  // total MMMMM >= 1
};

inline bool parse_gguf_split_filename(const std::string& filename, GgufSplitName* out) {
  if (filename.size() <= 5) return false;
  const std::string lower = to_lower_ascii(filename);
  if (!ends_with(lower, ".gguf")) return false;
  const std::string base = filename.substr(0, filename.size() - 5);
  const std::string base_lower = lower.substr(0, lower.size() - 5);
  const size_t of_pos = base_lower.rfind("-of-");
  if (of_pos == std::string::npos || of_pos < 2) return false;

  const std::string cnt_str = base_lower.substr(of_pos + 4);
  if (cnt_str.empty() || cnt_str.size() > 9) return false;
  uint64_t cnt_v = 0;
  for (char c : cnt_str) {
    if (c < '0' || c > '9') return false;
    cnt_v = cnt_v * 10 + static_cast<uint64_t>(c - '0');
  }
  if (cnt_v == 0 || cnt_v > 100000) return false;

  const size_t dash_pos = base_lower.rfind('-', of_pos - 1);
  if (dash_pos == std::string::npos || dash_pos == 0) return false;
  const std::string idx_str = base_lower.substr(dash_pos + 1, of_pos - (dash_pos + 1));
  if (idx_str.empty() || idx_str.size() > 9) return false;
  uint64_t idx_v = 0;
  for (char c : idx_str) {
    if (c < '0' || c > '9') return false;
    idx_v = idx_v * 10 + static_cast<uint64_t>(c - '0');
  }
  if (idx_v == 0 || idx_v > cnt_v) return false;

  if (out) {
    out->stem = base.substr(0, dash_pos);
    out->stem_lower = base_lower.substr(0, dash_pos);
    out->shard_no_1 = static_cast<uint32_t>(idx_v);
    out->shard_cnt = static_cast<uint32_t>(cnt_v);
  }
  return true;
}

// Extract normalized core model stem (stripping optional `-NNNNN-of-MMMMM` split suffix).
inline std::string core_stem_lower_from_path(const std::filesystem::path& core_file) {
  const std::string fn = core_file.filename().string();
  GgufSplitName sp{};
  if (parse_gguf_split_filename(fn, &sp)) {
    return sp.stem_lower;
  }
  return to_lower_ascii(core_file.stem().string());
}

// True if sidecar filename (without extension, lowercase) matches `stem_lower`
// either identically (`A.vxengram` for `A.vxds`) or on a delimiter boundary (`<stem>-...`, `<stem>_...`, `<stem>....`).
inline bool sidecar_matches_stem_exact_or_delim(const std::string& cand_stem_lower,
                                                const std::string& stem_lower) {
  if (stem_lower.empty() || cand_stem_lower.size() < stem_lower.size()) return false;
  if (cand_stem_lower.size() == stem_lower.size()) return cand_stem_lower == stem_lower;
  if (!starts_with(cand_stem_lower, stem_lower)) return false;
  const char sep = cand_stem_lower[stem_lower.size()];
  return sep == '-' || sep == '_' || sep == '.';
}

inline bool paths_refer_to_same_file(const std::filesystem::path& a, const std::filesystem::path& b) {
  std::error_code ec;
  const bool eq = std::filesystem::equivalent(a, b, ec);
  if (!ec) return eq;
  return a.lexically_normal() == b.lexically_normal();
}

// Collect all other core model stems in `dir` for `fmt` (excluding only files referring to `own_core_paths`).
inline std::vector<std::string> collect_other_core_stems_lower(
    const std::filesystem::path& dir,
    const std::vector<std::filesystem::path>& own_core_paths,
    CoreFormatKind fmt) {
  std::vector<std::string> stems;
  std::error_code ec;
  if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return stems;
  auto is_own_file = [&](const std::filesystem::path& p) {
    for (const auto& own_p : own_core_paths) {
      if (paths_refer_to_same_file(p, own_p)) return true;
    }
    return false;
  };
  for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
    if (!ent.is_regular_file(ec)) continue;
    const auto p = ent.path();
    const std::string fn = to_lower_ascii(p.filename().string());
    bool is_core = false;
    if (fmt == CoreFormatKind::VtqGguf) {
      is_core = ends_with(fn, ".gguf") && !is_sidecar_gguf_filename(fn);
    } else if (fmt == CoreFormatKind::Vxds) {
      is_core = ends_with(fn, ".vxds") && fn.find("dspark") == std::string::npos;
    } else {
      is_core = (ends_with(fn, ".gguf") && !is_sidecar_gguf_filename(fn)) ||
                (ends_with(fn, ".vxds") && fn.find("dspark") == std::string::npos);
    }
    if (!is_core || is_own_file(p)) continue;
    const std::string st = core_stem_lower_from_path(p);
    if (!st.empty()) stems.push_back(st);
  }
  std::sort(stems.begin(), stems.end());
  stems.erase(std::unique(stems.begin(), stems.end()), stems.end());
  return stems;
}

// Longest-prefix owner classification matching `vxds_format.cpp` loader rules 1:1.
// If `ambiguous_cands_out` is non-null, populates the competing candidate paths on ambiguity.
inline bool pick_unambiguous_sidecar(const std::vector<std::filesystem::path>& hits,
                                     const std::vector<std::string>& own_core_stems_lower,
                                     const std::vector<std::string>& other_core_stems_lower,
                                     const char* role_label,
                                     const std::filesystem::path& dir,
                                     std::filesystem::path* out_path,
                                     std::string* err,
                                     std::vector<std::filesystem::path>* ambiguous_cands_out = nullptr) {
  out_path->clear();
  if (hits.empty()) return true;
  std::vector<std::filesystem::path> sorted = hits;
  std::sort(sorted.begin(), sorted.end());

  std::vector<std::filesystem::path> exact_owned;
  std::vector<std::filesystem::path> prefix_owned;
  std::vector<std::filesystem::path> shared_unowned;

  for (const auto& p : sorted) {
    const std::string cstem = to_lower_ascii(p.stem().string());
    bool matches_self = false;
    bool exact_self = false;
    size_t best_self_len = 0;
    for (const auto& sst : own_core_stems_lower) {
      if (sidecar_matches_stem_exact_or_delim(cstem, sst)) {
        matches_self = true;
        if (cstem == sst) exact_self = true;
        if (sst.size() > best_self_len) best_self_len = sst.size();
      }
    }

    size_t best_other_len = 0;
    for (const auto& ost : other_core_stems_lower) {
      if (sidecar_matches_stem_exact_or_delim(cstem, ost) && ost.size() > best_other_len) {
        best_other_len = ost.size();
      }
    }

    if (matches_self && best_self_len > best_other_len) {
      if (exact_self) exact_owned.push_back(p);
      else prefix_owned.push_back(p);
    } else if (best_other_len > 0) {
      continue;
    } else {
      shared_unowned.push_back(p);
    }
  }

  auto fail_ambiguous = [&](const std::vector<std::filesystem::path>& cands, const char* kind_msg) -> bool {
    if (ambiguous_cands_out) {
      ambiguous_cands_out->insert(ambiguous_cands_out->end(), cands.begin(), cands.end());
    }
    if (err) {
      std::string core_label;
      for (size_t i = 0; i < own_core_stems_lower.size(); ++i) {
        if (i > 0) core_label += ", ";
        core_label += own_core_stems_lower[i];
      }
      *err = std::string("Ambiguous ") + role_label + " sidecar (" + kind_msg + ") for core '" +
             core_label + "' in '" + dir.string() + "': (";
      for (size_t i = 0; i < cands.size(); ++i) {
        if (i > 0) *err += ", ";
        *err += cands[i].filename().string();
      }
      *err += ")";
    }
    return false;
  };

  if (exact_owned.size() == 1) {
    *out_path = exact_owned.front();
    return true;
  }
  if (exact_owned.size() > 1) return fail_ambiguous(exact_owned, "multiple exact stem matches");

  if (prefix_owned.size() == 1) {
    *out_path = prefix_owned.front();
    return true;
  }
  if (prefix_owned.size() > 1) return fail_ambiguous(prefix_owned, "multiple core-matching files");

  if (shared_unowned.size() == 1) {
    *out_path = shared_unowned.front();
    return true;
  }
  if (shared_unowned.size() > 1) return fail_ambiguous(shared_unowned, "multiple shared candidates");

  return true;
}

inline std::filesystem::path strip_trailing_separators(const std::filesystem::path& p) {
  std::filesystem::path out = p;
  while (!out.has_filename() && out.has_parent_path() && out.parent_path() != out) {
    out = out.parent_path();
  }
  return out;
}

inline bool find_sidecar_gguf(const std::filesystem::path& raw_dir,
                              const std::vector<const char*>& needles_lower,
                              const std::vector<std::filesystem::path>& own_core_paths,
                              const std::vector<std::string>& own_core_stems_lower,
                              const std::vector<std::string>& other_core_stems_lower,
                              const char* role_label,
                              std::filesystem::path* out_path,
                              std::string* err,
                              std::vector<std::filesystem::path>* ambiguous_cands_out = nullptr) {
  out_path->clear();
  const std::filesystem::path dir = strip_trailing_separators(raw_dir);
  std::error_code ec;
  auto collect_dir = [&](const std::filesystem::path& d) -> std::vector<std::filesystem::path> {
    std::vector<std::filesystem::path> hits;
    if (d.empty() || !std::filesystem::is_directory(d, ec)) return hits;
    for (const auto& ent : std::filesystem::directory_iterator(d, ec)) {
      if (!ent.is_regular_file(ec)) continue;
      const auto p = ent.path();
      const std::string fn = to_lower_ascii(p.filename().string());
      if (!ends_with(fn, ".gguf")) continue;
      for (const char* needle : needles_lower) {
        if (fn.find(needle) != std::string::npos) {
          hits.push_back(p);
          break;
        }
      }
    }
    return hits;
  };

  if (auto local_hits = collect_dir(dir); !local_hits.empty()) {
    if (!pick_unambiguous_sidecar(local_hits, own_core_stems_lower, other_core_stems_lower,
                                  role_label, dir, out_path, err, ambiguous_cands_out)) {
      return false;
    }
    if (!out_path->empty()) return true;
  }

  const auto parent = dir.parent_path();
  if (!parent.empty() && parent != dir && std::filesystem::is_directory(parent, ec)) {
    std::vector<std::filesystem::path> shared_dirs;
    for (const auto& ent : std::filesystem::directory_iterator(parent, ec)) {
      if (!ent.is_directory(ec)) continue;
      if (paths_refer_to_same_file(ent.path(), dir)) continue;
      const std::string dn = to_lower_ascii(ent.path().filename().string());
      if (dn.find("deepseek") != std::string::npos && dn.find("shared") != std::string::npos) {
        shared_dirs.push_back(ent.path());
      }
    }
    std::sort(shared_dirs.begin(), shared_dirs.end());
    std::vector<std::filesystem::path> shared_hits;
    std::vector<std::string> shared_other = other_core_stems_lower;
    for (const auto& sd : shared_dirs) {
      auto h = collect_dir(sd);
      shared_hits.insert(shared_hits.end(), h.begin(), h.end());
      auto sd_other = collect_other_core_stems_lower(sd, own_core_paths, CoreFormatKind::VtqGguf);
      shared_other.insert(shared_other.end(), sd_other.begin(), sd_other.end());
    }
    if (!shared_hits.empty()) {
      std::sort(shared_other.begin(), shared_other.end());
      shared_other.erase(std::unique(shared_other.begin(), shared_other.end()), shared_other.end());
      return pick_unambiguous_sidecar(shared_hits, own_core_stems_lower, shared_other,
                                      role_label, parent, out_path, err, ambiguous_cands_out);
    }
  }
  return true;
}

// Per-role independent auxiliary resolution for deletion ownership & shared-reference checks (R13 P0-4/P0-5/P0-6/P1-2).
// Ambiguity in one optional role (e.g. Vision) NEVER discards valid resolved references for another role (e.g. Engram)!
struct IndependentAuxResolution {
  std::filesystem::path dspark_path;
  std::filesystem::path engram_path;
  std::filesystem::path vision_path;
  std::vector<std::filesystem::path> ambiguous_refs;
};

inline IndependentAuxResolution resolve_aux_roles_independent(
    const std::filesystem::path& raw_dir,
    const std::vector<std::filesystem::path>& own_core_paths,
    CoreFormatKind fmt) {
  IndependentAuxResolution res;
  const std::filesystem::path dir = strip_trailing_separators(raw_dir);
  if (dir.empty() || own_core_paths.empty()) return res;
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec) || ec) return res;

  std::filesystem::path explicit_engram_override;
  if (const char* ep = std::getenv("VXDS_ENGRAM_PATH"); ep && *ep) {
    const std::filesystem::path p(ep);
    if (std::filesystem::is_regular_file(p, ec) && !ec) explicit_engram_override = p;
  }

  if (fmt == CoreFormatKind::Vxds) {
    std::vector<std::filesystem::path> engram_hits, vision_hits, dspark_hits;
    for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
      if (!ent.is_regular_file(ec)) continue;
      const auto p = ent.path();
      const std::string fn = to_lower_ascii(p.filename().string());
      if (ends_with(fn, ".vxengram")) engram_hits.push_back(p);
      else if (ends_with(fn, ".vxvis")) vision_hits.push_back(p);
      else if (ends_with(fn, ".vxds") && fn.find("dspark") != std::string::npos) {
        bool is_own = false;
        for (const auto& op : own_core_paths) {
          if (paths_refer_to_same_file(p, op)) { is_own = true; break; }
        }
        if (!is_own) dspark_hits.push_back(p);
      }
    }
    std::vector<std::string> own_cores;
    own_cores.reserve(own_core_paths.size());
    for (const auto& vc : own_core_paths) {
      const std::string st = core_stem_lower_from_path(vc);
      if (!st.empty()) own_cores.push_back(st);
    }
    std::sort(own_cores.begin(), own_cores.end());
    own_cores.erase(std::unique(own_cores.begin(), own_cores.end()), own_cores.end());
    const auto other_cores = collect_other_core_stems_lower(dir, own_core_paths, CoreFormatKind::Vxds);
    if (!explicit_engram_override.empty()) {
      res.engram_path = explicit_engram_override;
    } else {
      (void)pick_unambiguous_sidecar(engram_hits, own_cores, other_cores, "Engram", dir,
                                     &res.engram_path, nullptr, &res.ambiguous_refs);
    }
    (void)pick_unambiguous_sidecar(vision_hits, own_cores, other_cores, "Vision", dir,
                                   &res.vision_path, nullptr, &res.ambiguous_refs);
    (void)pick_unambiguous_sidecar(dspark_hits, own_cores, other_cores, "DSpark", dir,
                                   &res.dspark_path, nullptr, &res.ambiguous_refs);
    return res;
  }

  // VtqGguf: exact same per-core local + sibling `DeepSeek-Shared` selection as `vxds_format.cpp:1202-1216`,
  // invoked per role independently!
  const std::vector<std::string> own_cores = {core_stem_lower_from_path(own_core_paths.front())};
  const auto other_cores = collect_other_core_stems_lower(dir, own_core_paths, CoreFormatKind::VtqGguf);
  (void)find_sidecar_gguf(dir, {"dspark"}, own_core_paths, own_cores, other_cores, "DSpark",
                          &res.dspark_path, nullptr, &res.ambiguous_refs);
  if (!explicit_engram_override.empty()) {
    res.engram_path = explicit_engram_override;
  } else {
    (void)find_sidecar_gguf(dir, {"engram"}, own_core_paths, own_cores, other_cores, "Engram",
                            &res.engram_path, nullptr, &res.ambiguous_refs);
  }
  (void)find_sidecar_gguf(dir, {"vision", "mmproj"}, own_core_paths, own_cores, other_cores, "Vision",
                          &res.vision_path, nullptr, &res.ambiguous_refs);
  return res;
}

// P1-1 (R17) + P0-3/P0-4 (R18): Single canonical DS41 model_type & complete-JSON manifest validator shared
// identically by `bundle_discovery.cpp` (manifest + config + discovery + deletion) AND `vxds_format.cpp`
// (`is_deepseek_v41_model_path()` + `dir_has_explicit_non_ds41_config_json()`), active in BOTH ON & OFF builds!
inline bool is_verified_ds41_model_type(std::string_view raw, bool allow_vxds_format = false) {
  const std::string lo = to_lower_ascii(std::string(raw));
  if (lo == "deepseek_v4" || lo == "deepseek_v41" || lo == "deepseek_v4_1" ||
      lo == "deepseek-v4" || lo == "deepseek-v4.1" || lo == "deepseek_v4.1" ||
      lo == "deepseek-v41" || lo == "deepseek-v4_1" ||
      lo == "deepseekv4" || lo == "deepseekv41" ||
      lo == "deepseek_v41_flash" || lo == "ds41" ||
      starts_with(lo, "deepseek_v4") || starts_with(lo, "deepseek-v4")) {
    return true;
  }
  return allow_vxds_format && lo == "vxds";
}

inline constexpr size_t kMaxDs41ManifestBytes = 4 * 1024 * 1024;
inline constexpr size_t kMaxDs41ConfigBytes = 1024 * 1024;

enum class ManifestCheckStatus {
  NotDs41,
  ValidDs41,
  CorruptDs41,
};

enum class ConfigCheckStatus {
  NoneOrUnknown,
  VerifiedDs41,
  ExplicitNonDs41,
  Unreadable,
};

namespace detail {

struct StrictJsonReader {
  const std::string& raw;
  size_t pos = 0;
  size_t n = 0;

  explicit StrictJsonReader(const std::string& s) : raw(s), pos(0), n(s.size()) {
    if (n >= 3 &&
        static_cast<unsigned char>(raw[0]) == 0xEF &&
        static_cast<unsigned char>(raw[1]) == 0xBB &&
        static_cast<unsigned char>(raw[2]) == 0xBF) {
      pos = 3;
    }
  }

  void skip_ws() {
    while (pos < n && (raw[pos] == ' ' || raw[pos] == '\t' || raw[pos] == '\r' || raw[pos] == '\n')) ++pos;
  }

  static bool is_hex(char ch) {
    return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
  }

  bool parse_str(std::string& out) {
    skip_ws();
    if (pos >= n || raw[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < n) {
      const unsigned char uc = static_cast<unsigned char>(raw[pos]);
      const char c = raw[pos++];
      if (c == '"') return true;
      if (uc < 0x20) return false;
      if (c == '\\') {
        if (pos >= n) return false;
        const char e = raw[pos++];
        switch (e) {
          case '"': case '\\': case '/': out.push_back(e); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u':
            if (pos + 4 > n) return false;
            for (size_t k = 0; k < 4; ++k) {
              if (!is_hex(raw[pos + k])) return false;
            }
            pos += 4;
            out.push_back('?');
            break;
          default: return false;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }

  bool skip_number() {
    if (pos < n && raw[pos] == '-') ++pos;
    if (pos >= n) return false;
    if (raw[pos] == '0') {
      ++pos;
    } else if (raw[pos] >= '1' && raw[pos] <= '9') {
      while (pos < n && raw[pos] >= '0' && raw[pos] <= '9') ++pos;
    } else {
      return false;
    }
    if (pos < n && raw[pos] == '.') {
      ++pos;
      if (pos >= n || raw[pos] < '0' || raw[pos] > '9') return false;
      while (pos < n && raw[pos] >= '0' && raw[pos] <= '9') ++pos;
    }
    if (pos < n && (raw[pos] == 'e' || raw[pos] == 'E')) {
      ++pos;
      if (pos < n && (raw[pos] == '+' || raw[pos] == '-')) ++pos;
      if (pos >= n || raw[pos] < '0' || raw[pos] > '9') return false;
      while (pos < n && raw[pos] >= '0' && raw[pos] <= '9') ++pos;
    }
    return true;
  }

  bool skip_val(int depth) {
    if (depth > 32) return false;
    skip_ws();
    if (pos >= n) return false;
    const char c = raw[pos];
    if (c == '"') {
      std::string dummy;
      return parse_str(dummy);
    }
    if (c == '{') {
      ++pos;
      skip_ws();
      if (pos < n && raw[pos] == '}') { ++pos; return true; }
      while (pos < n) {
        std::string dk;
        if (!parse_str(dk)) return false;
        skip_ws();
        if (pos >= n || raw[pos] != ':') return false;
        ++pos;
        if (!skip_val(depth + 1)) return false;
        skip_ws();
        if (pos < n && raw[pos] == ',') { ++pos; continue; }
        if (pos < n && raw[pos] == '}') { ++pos; return true; }
        return false;
      }
      return false;
    }
    if (c == '[') {
      ++pos;
      skip_ws();
      if (pos < n && raw[pos] == ']') { ++pos; return true; }
      while (pos < n) {
        if (!skip_val(depth + 1)) return false;
        skip_ws();
        if (pos < n && raw[pos] == ',') { ++pos; continue; }
        if (pos < n && raw[pos] == ']') { ++pos; return true; }
        return false;
      }
      return false;
    }
    if (c == 't' && pos + 4 <= n && raw.compare(pos, 4, "true") == 0) { pos += 4; return true; }
    if (c == 'f' && pos + 5 <= n && raw.compare(pos, 5, "false") == 0) { pos += 5; return true; }
    if (c == 'n' && pos + 4 <= n && raw.compare(pos, 4, "null") == 0) { pos += 4; return true; }
    return skip_number();
  }
};

// P0-7 (R22): Distinguish definitely absent files from existing files whose stat/open fails
// (e.g. Windows `FileShare.None` lock, POSIX `chmod 000`, or broken symlink).
inline bool is_path_definitely_absent(const std::filesystem::path& p,
                                      bool* is_regular_out,
                                      bool* access_err_out) {
  *is_regular_out = false;
  *access_err_out = false;
  std::error_code lec;
  const std::filesystem::file_status lst = std::filesystem::symlink_status(p, lec);
  if (lec) {
    if (lec == std::errc::no_such_file_or_directory || lec == std::errc::not_a_directory ||
        lst.type() == std::filesystem::file_type::not_found) {
      return true;
    }
    *access_err_out = true;
    return false;
  }
  if (lst.type() == std::filesystem::file_type::not_found) {
    return true;
  }
  if (lst.type() == std::filesystem::file_type::directory) {
    return false;
  }
  std::error_code sec;
  const std::filesystem::file_status st = std::filesystem::status(p, sec);
  if (sec) {
    *access_err_out = true;
    return false;
  }
  *is_regular_out = std::filesystem::is_regular_file(st);
  return false;
}

// P0-3 (R20) + P0-4 (R21) + P0-6 (R22): Complete, strict RFC 8259 streaming O(1)-memory JSON validator
// for oversized (>4 MiB) manifests. Validates EVERY string, number, literal, nested object, and nested
// array cleanly (rejecting missing commas like `1"model_type"`, bad numbers `01`/`1.`, bad literals,
// trailing garbage, nesting > 64, and I/O errors), returning `NotDs41` ONLY on complete clean EOF!
inline ManifestCheckStatus stream_oversized_manifest_for_ds41(std::ifstream& in,
                                                              bool is_explicit_ds41_fname) {
  if (is_explicit_ds41_fname) return ManifestCheckStatus::CorruptDs41;
  constexpr uint64_t kMaxStreamScanBytes = 128ULL * 1024 * 1024;
  constexpr size_t kBufSz = 64 * 1024;
  in.clear();
  in.seekg(0, std::ios::beg);
  std::string buf(kBufSz, '\0');
  size_t bpos = 0;
  size_t blen = 0;
  uint64_t total_read = 0;
  bool hit_cap = false;

  auto refill = [&]() -> bool {
    if (total_read >= kMaxStreamScanBytes) {
      hit_cap = true;
      return false;
    }
    const size_t want = static_cast<size_t>(std::min<uint64_t>(kBufSz, kMaxStreamScanBytes - total_read));
    in.read(buf.data(), static_cast<std::streamsize>(want));
    blen = static_cast<size_t>(in.gcount());
    bpos = 0;
    total_read += blen;
    return blen > 0;
  };
  auto peek_ch = [&](char& out) -> bool {
    if (bpos >= blen && !refill()) return false;
    out = buf[bpos];
    return true;
  };
  auto next_ch = [&](char& out) -> bool {
    if (bpos >= blen && !refill()) return false;
    out = buf[bpos++];
    return true;
  };
  auto is_ws = [](char ch) {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
  };
  auto is_delim = [&](char ch) {
    return is_ws(ch) || ch == ',' || ch == '}' || ch == ']';
  };
  auto skip_ws = [&]() {
    char c = '\0';
    while (peek_ch(c) && is_ws(c)) ++bpos;
  };
  auto is_hex = [](char ch) {
    return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
  };
  auto read_str = [&](std::string* out, size_t max_keep) -> bool {
    skip_ws();
    char c = '\0';
    if (!next_ch(c) || c != '"') return false;
    if (out) out->clear();
    while (next_ch(c)) {
      if (c == '"') return true;
      if (static_cast<unsigned char>(c) < 0x20) return false;
      if (c == '\\') {
        char e = '\0';
        if (!next_ch(e)) return false;
        char decoded = '\0';
        switch (e) {
          case '"': case '\\': case '/': decoded = e; break;
          case 'b': decoded = '\b'; break;
          case 'f': decoded = '\f'; break;
          case 'n': decoded = '\n'; break;
          case 'r': decoded = '\r'; break;
          case 't': decoded = '\t'; break;
          case 'u':
            for (int k = 0; k < 4; ++k) {
              char hx = '\0';
              if (!next_ch(hx) || !is_hex(hx)) return false;
            }
            decoded = '?';
            break;
          default: return false;
        }
        if (out && out->size() < max_keep) out->push_back(decoded);
      } else if (out && out->size() < max_keep) {
        out->push_back(c);
      }
    }
    return false;
  };
  auto skip_strict_number = [&]() -> bool {
    char c = '\0';
    if (peek_ch(c) && c == '-') (void)next_ch(c);
    if (!next_ch(c)) return false;
    if (c == '0') {
      if (peek_ch(c) && c >= '0' && c <= '9') return false;  // Reject leading zero e.g. `01`
    } else if (c >= '1' && c <= '9') {
      while (peek_ch(c) && c >= '0' && c <= '9') ++bpos;
    } else {
      return false;
    }
    if (peek_ch(c) && c == '.') {
      (void)next_ch(c);
      if (!next_ch(c) || c < '0' || c > '9') return false;
      while (peek_ch(c) && c >= '0' && c <= '9') ++bpos;
    }
    if (peek_ch(c) && (c == 'e' || c == 'E')) {
      (void)next_ch(c);
      if (peek_ch(c) && (c == '+' || c == '-')) (void)next_ch(c);
      if (!next_ch(c) || c < '0' || c > '9') return false;
      while (peek_ch(c) && c >= '0' && c <= '9') ++bpos;
    }
    // P0-6 (R22): Number MUST terminate on JSON delimiter or EOF (reject `1"model_type"`!)
    if (peek_ch(c) && !is_delim(c)) return false;
    return true;
  };
  auto skip_strict_literal = [&](std::string_view lit) -> bool {
    for (char want : lit) {
      char c = '\0';
      if (!next_ch(c) || c != want) return false;
    }
    char c = '\0';
    if (peek_ch(c) && !is_delim(c)) return false;
    return true;
  };
  auto skip_strict_value = [&]() -> bool {
    enum class ContainerKind : uint8_t { Object, Array };
    std::vector<ContainerKind> stk;
    stk.reserve(16);
    bool expect_value = true;
    while (true) {
      if (expect_value) {
        skip_ws();
        char c = '\0';
        if (!peek_ch(c)) return false;
        if (c == '"') {
          if (!read_str(nullptr, 0)) return false;
          expect_value = false;
        } else if (c == '{') {
          (void)next_ch(c);
          if (stk.size() >= 64) return false;
          skip_ws();
          if (peek_ch(c) && c == '}') {
            (void)next_ch(c);
            expect_value = false;
          } else {
            stk.push_back(ContainerKind::Object);
            if (!read_str(nullptr, 0)) return false;
            skip_ws();
            if (!next_ch(c) || c != ':') return false;
            expect_value = true;
          }
        } else if (c == '[') {
          (void)next_ch(c);
          if (stk.size() >= 64) return false;
          skip_ws();
          if (peek_ch(c) && c == ']') {
            (void)next_ch(c);
            expect_value = false;
          } else {
            stk.push_back(ContainerKind::Array);
            expect_value = true;
          }
        } else if (c == 't') {
          if (!skip_strict_literal("true")) return false;
          expect_value = false;
        } else if (c == 'f') {
          if (!skip_strict_literal("false")) return false;
          expect_value = false;
        } else if (c == 'n') {
          if (!skip_strict_literal("null")) return false;
          expect_value = false;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
          if (!skip_strict_number()) return false;
          expect_value = false;
        } else {
          return false;
        }
      } else {
        if (stk.empty()) return true;
        skip_ws();
        char c = '\0';
        if (!next_ch(c)) return false;
        if (stk.back() == ContainerKind::Object) {
          if (c == '}') {
            stk.pop_back();
          } else if (c == ',') {
            if (!read_str(nullptr, 0)) return false;
            skip_ws();
            if (!next_ch(c) || c != ':') return false;
            expect_value = true;
          } else {
            return false;
          }
        } else {
          if (c == ']') {
            stk.pop_back();
          } else if (c == ',') {
            expect_value = true;
          } else {
            return false;
          }
        }
      }
    }
  };

  if (!refill()) return ManifestCheckStatus::CorruptDs41;
  if (blen >= 3 &&
      static_cast<unsigned char>(buf[0]) == 0xEF &&
      static_cast<unsigned char>(buf[1]) == 0xBB &&
      static_cast<unsigned char>(buf[2]) == 0xBF) {
    bpos = 3;
  }

  skip_ws();
  char c = '\0';
  if (!next_ch(c) || c != '{') return ManifestCheckStatus::CorruptDs41;
  skip_ws();
  if (peek_ch(c) && c == '}') {
    (void)next_ch(c);
    skip_ws();
    return (!peek_ch(c) && !hit_cap && !in.bad())
        ? ManifestCheckStatus::NotDs41
        : ManifestCheckStatus::CorruptDs41;
  }

  while (true) {
    std::string key;
    if (!read_str(&key, 64)) break;
    skip_ws();
    if (!next_ch(c) || c != ':') break;
    skip_ws();
    const bool is_type_key = (key == "model_type" || key == "architecture" || key == "arch" || key == "format");
    const bool is_array_key = (key == "engram_layer_ids" || key == "csa_kv_source_layer_ids");
    if (is_type_key && peek_ch(c) && c == '"') {
      std::string val;
      if (!read_str(&val, 128)) break;
      if (is_verified_ds41_model_type(val, /*allow_vxds_format=*/true)) {
        return ManifestCheckStatus::CorruptDs41;
      }
    } else if (is_array_key && peek_ch(c) && c == '[') {
      (void)next_ch(c);
      skip_ws();
      if (peek_ch(c) && c == ']') {
        (void)next_ch(c);
      } else if (peek_ch(c)) {
        return ManifestCheckStatus::CorruptDs41;
      } else {
        break;
      }
    } else {
      if (!skip_strict_value()) break;
    }
    skip_ws();
    if (peek_ch(c) && c == ',') {
      (void)next_ch(c);
      continue;
    }
    if (peek_ch(c) && c == '}') {
      (void)next_ch(c);
      skip_ws();
      // P0-4 (R21) + P0-6 (R22): Return `NotDs41` ONLY when the entire oversized JSON root object closed cleanly
      // with trailing whitespace-only EOF, zero parse errors, zero I/O errors, and within scan cap!
      return (!peek_ch(c) && !hit_cap && !in.bad())
          ? ManifestCheckStatus::NotDs41
          : ManifestCheckStatus::CorruptDs41;
    }
    break;
  }
  return ManifestCheckStatus::CorruptDs41;
}

}  // namespace detail

// P0-2 (R19) + P0-3 (R20) + P0-6/P0-7 (R22): Validates the ENTIRE JSON manifest cleanly up to
// `kMaxDs41ManifestBytes` (4 MiB), strictly streams oversized (>4 MiB) manifests across ALL top-level keys,
// and fails closed (`CorruptDs41`) on ANY existing unreadable/locked/malformed manifest file!
inline ManifestCheckStatus inspect_ds41_manifest_file(const std::filesystem::path& jp) {
  const bool is_explicit_ds41_fname = (to_lower_ascii(jp.filename().string()) == "ds41_manifest.json");
  bool is_reg = false;
  bool access_err = false;
  if (detail::is_path_definitely_absent(jp, &is_reg, &access_err)) {
    return ManifestCheckStatus::NotDs41;
  }
  if (access_err) {
    return ManifestCheckStatus::CorruptDs41;
  }
  if (!is_reg) {
    return is_explicit_ds41_fname ? ManifestCheckStatus::CorruptDs41 : ManifestCheckStatus::NotDs41;
  }
  std::ifstream in(jp, std::ios::binary);
  if (!in) {
    // P0-7 (R22): Existing manifest file failed to open (e.g. Windows `FileShare.None` lock or chmod 000) ->
    // MUST fail closed so `vx rm` never skips deletion protection and falls through to a backup alias!
    return ManifestCheckStatus::CorruptDs41;
  }

  std::error_code szec;
  const uintmax_t fsz = std::filesystem::file_size(jp, szec);
  if (!szec && fsz > kMaxDs41ManifestBytes) {
    return detail::stream_oversized_manifest_for_ds41(in, is_explicit_ds41_fname);
  }

  const size_t read_cap = (!szec && fsz > 0 && fsz <= kMaxDs41ManifestBytes)
      ? static_cast<size_t>(fsz)
      : kMaxDs41ManifestBytes;
  std::string raw(read_cap + 1, '\0');
  in.read(raw.data(), static_cast<std::streamsize>(raw.size()));
  const size_t n_read = static_cast<size_t>(in.gcount());
  if (in.bad()) return ManifestCheckStatus::CorruptDs41;
  if (n_read == 0) {
    return ManifestCheckStatus::CorruptDs41;
  }
  if (n_read > kMaxDs41ManifestBytes) {
    return detail::stream_oversized_manifest_for_ds41(in, is_explicit_ds41_fname);
  }
  raw.resize(n_read);

  detail::StrictJsonReader jr(raw);
  bool saw_ds41_type = false;

  jr.skip_ws();
  if (jr.pos >= jr.n || raw[jr.pos] != '{') return ManifestCheckStatus::CorruptDs41;
  ++jr.pos;
  jr.skip_ws();
  if (jr.pos < jr.n && raw[jr.pos] == '}') {
    ++jr.pos;
    jr.skip_ws();
    return (jr.pos == jr.n) ? ManifestCheckStatus::NotDs41 : ManifestCheckStatus::CorruptDs41;
  }
  while (jr.pos < jr.n) {
    std::string key;
    if (!jr.parse_str(key)) return ManifestCheckStatus::CorruptDs41;
    jr.skip_ws();
    if (jr.pos >= jr.n || raw[jr.pos] != ':') return ManifestCheckStatus::CorruptDs41;
    ++jr.pos;
    jr.skip_ws();
    const bool is_type_key = (key == "model_type" || key == "architecture" || key == "arch" || key == "format");
    if (is_type_key && jr.pos < jr.n && raw[jr.pos] == '"') {
      std::string val;
      if (!jr.parse_str(val)) return ManifestCheckStatus::CorruptDs41;
      if (is_verified_ds41_model_type(val, /*allow_vxds_format=*/true)) saw_ds41_type = true;
    } else {
      if (!jr.skip_val(0)) return ManifestCheckStatus::CorruptDs41;
    }
    jr.skip_ws();
    if (jr.pos < jr.n && raw[jr.pos] == ',') { ++jr.pos; continue; }
    if (jr.pos < jr.n && raw[jr.pos] == '}') {
      ++jr.pos;
      jr.skip_ws();
      if (jr.pos != jr.n) return ManifestCheckStatus::CorruptDs41;
      return saw_ds41_type ? ManifestCheckStatus::ValidDs41 : ManifestCheckStatus::NotDs41;
    }
    return ManifestCheckStatus::CorruptDs41;
  }
  return ManifestCheckStatus::CorruptDs41;
}

// P1-1 (R19) + P0-7 (R22): Single canonical structural `config.json` classifier shared by BOTH
// `bundle_discovery.cpp` AND `vxds_format.cpp`, distinguishing absent vs unreadable/locked config files!
inline ConfigCheckStatus inspect_ds41_config_file(const std::filesystem::path& cfg) {
  bool is_reg = false;
  bool access_err = false;
  if (detail::is_path_definitely_absent(cfg, &is_reg, &access_err)) {
    return ConfigCheckStatus::NoneOrUnknown;
  }
  if (access_err) return ConfigCheckStatus::Unreadable;
  if (!is_reg) return ConfigCheckStatus::NoneOrUnknown;
  std::error_code szec;
  const uintmax_t fsz = std::filesystem::file_size(cfg, szec);
  if (!szec && fsz > kMaxDs41ConfigBytes) return ConfigCheckStatus::Unreadable;
  if (!szec && fsz == 0) return ConfigCheckStatus::NoneOrUnknown;
  std::ifstream in(cfg, std::ios::binary);
  if (!in) return ConfigCheckStatus::Unreadable;
  const size_t read_cap = (!szec && fsz > 0) ? static_cast<size_t>(fsz) : kMaxDs41ConfigBytes;
  std::string raw(read_cap + 1, '\0');
  in.read(raw.data(), static_cast<std::streamsize>(raw.size()));
  const size_t n_read = static_cast<size_t>(in.gcount());
  if (in.bad() || n_read > kMaxDs41ConfigBytes || (!szec && fsz > 0 && n_read == 0)) {
    return ConfigCheckStatus::Unreadable;
  }
  if (n_read == 0) return ConfigCheckStatus::NoneOrUnknown;
  raw.resize(n_read);

  detail::StrictJsonReader jr(raw);
  bool has_ds41 = false;
  bool has_non_ds41 = false;

  auto parse_cfg_obj = [&](bool allow_text_config, int depth, auto&& self) -> bool {
    if (depth > 4) return false;
    jr.skip_ws();
    if (jr.pos >= jr.n || raw[jr.pos] != '{') return false;
    ++jr.pos;
    jr.skip_ws();
    if (jr.pos < jr.n && raw[jr.pos] == '}') { ++jr.pos; return true; }
    while (jr.pos < jr.n) {
      std::string key;
      if (!jr.parse_str(key)) return false;
      jr.skip_ws();
      if (jr.pos >= jr.n || raw[jr.pos] != ':') return false;
      ++jr.pos;
      jr.skip_ws();
      if (key == "engram_layer_ids" || key == "csa_kv_source_layer_ids") {
        if (jr.pos < jr.n && raw[jr.pos] == '[') {
          ++jr.pos;
          jr.skip_ws();
          if (jr.pos < jr.n && raw[jr.pos] == ']') {
            ++jr.pos;
          } else {
            has_ds41 = true;
            while (jr.pos < jr.n) {
              if (!jr.skip_val(depth + 1)) return false;
              jr.skip_ws();
              if (jr.pos < jr.n && raw[jr.pos] == ',') { ++jr.pos; continue; }
              if (jr.pos < jr.n && raw[jr.pos] == ']') { ++jr.pos; break; }
              return false;
            }
          }
        } else if (!jr.skip_val(depth + 1)) {
          return false;
        }
      } else if (key == "model_type") {
        if (jr.pos < jr.n && raw[jr.pos] == '"') {
          std::string mt;
          if (!jr.parse_str(mt)) return false;
          if (!mt.empty()) {
            if (is_verified_ds41_model_type(mt, /*allow_vxds_format=*/false)) has_ds41 = true;
            else has_non_ds41 = true;
          }
        } else if (!jr.skip_val(depth + 1)) {
          return false;
        }
      } else if (key == "architectures") {
        if (jr.pos < jr.n && raw[jr.pos] == '[') {
          ++jr.pos;
          jr.skip_ws();
          if (jr.pos < jr.n && raw[jr.pos] == ']') {
            ++jr.pos;
          } else {
            while (jr.pos < jr.n) {
              jr.skip_ws();
              if (jr.pos < jr.n && raw[jr.pos] == '"') {
                std::string arch;
                if (!jr.parse_str(arch)) return false;
                const std::string lo = to_lower_ascii(arch);
                if (starts_with(lo, "deepseekv4") || starts_with(lo, "deepseek_v4") || starts_with(lo, "deepseek-v4")) {
                  has_ds41 = true;
                } else if (!lo.empty()) {
                  has_non_ds41 = true;
                }
              } else if (!jr.skip_val(depth + 1)) {
                return false;
              }
              jr.skip_ws();
              if (jr.pos < jr.n && raw[jr.pos] == ',') { ++jr.pos; continue; }
              if (jr.pos < jr.n && raw[jr.pos] == ']') { ++jr.pos; break; }
              return false;
            }
          }
        } else if (!jr.skip_val(depth + 1)) {
          return false;
        }
      } else if (allow_text_config && key == "text_config" && jr.pos < jr.n && raw[jr.pos] == '{') {
        if (!self(false, depth + 1, self)) return false;
      } else {
        if (!jr.skip_val(depth + 1)) return false;
      }
      jr.skip_ws();
      if (jr.pos < jr.n && raw[jr.pos] == ',') { ++jr.pos; continue; }
      if (jr.pos < jr.n && raw[jr.pos] == '}') { ++jr.pos; return true; }
      return false;
    }
    return false;
  };

  if (!parse_cfg_obj(/*allow_text_config=*/true, 0, parse_cfg_obj)) {
    return ConfigCheckStatus::NoneOrUnknown;
  }
  jr.skip_ws();
  if (jr.pos != jr.n) return ConfigCheckStatus::NoneOrUnknown;
  if (has_ds41) return ConfigCheckStatus::VerifiedDs41;
  if (has_non_ds41) return ConfigCheckStatus::ExplicitNonDs41;
  return ConfigCheckStatus::NoneOrUnknown;
}

inline bool dir_has_verified_ds41_config(const std::filesystem::path& dir) {
  return inspect_ds41_config_file(dir / "config.json") == ConfigCheckStatus::VerifiedDs41;
}

inline bool dir_has_explicit_non_ds41_config(const std::filesystem::path& dir) {
  return inspect_ds41_config_file(dir / "config.json") == ConfigCheckStatus::ExplicitNonDs41;
}

inline bool dir_has_unreadable_config(const std::filesystem::path& dir) {
  return inspect_ds41_config_file(dir / "config.json") == ConfigCheckStatus::Unreadable;
}

inline bool is_verified_ds41_manifest_file(const std::filesystem::path& jp) {
  return inspect_ds41_manifest_file(jp) == ManifestCheckStatus::ValidDs41;
}

inline bool dir_has_verified_ds41_manifest(const std::filesystem::path& dir) {
  return is_verified_ds41_manifest_file(dir / "ds41_manifest.json") ||
         is_verified_ds41_manifest_file(dir / "manifest.json");
}

inline bool dir_has_corrupt_ds41_manifest(const std::filesystem::path& dir) {
  return inspect_ds41_manifest_file(dir / "ds41_manifest.json") == ManifestCheckStatus::CorruptDs41 ||
         inspect_ds41_manifest_file(dir / "manifest.json") == ManifestCheckStatus::CorruptDs41;
}

}  // namespace vx::ds41::sidecar
