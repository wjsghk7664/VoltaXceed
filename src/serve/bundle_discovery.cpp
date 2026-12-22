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

#include "gguf/gguf.h"
#include "platform/platform.h"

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

bool contains_ci(std::string_view haystack, std::string_view needle) {
  if (needle.empty()) return true;
  return to_lower_ascii(haystack).find(to_lower_ascii(needle)) != std::string::npos;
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

bool is_reparse_or_symlink(const fs::path& p) {
  std::error_code ec;
  const fs::file_status st = fs::symlink_status(p, ec);
  if (!ec && fs::is_symlink(st)) return true;
#if defined(_WIN32)
  const DWORD attrs = ::GetFileAttributesW(p.c_str());
  if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
    return true;
  }
#endif
  return false;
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

// Component-wise canonical prefix verification (immune to `/cache_evil` string-prefix tricks).
bool path_has_canonical_prefix(const fs::path& canon_path, const fs::path& canon_root, bool allow_equal) {
  const fs::path c = strip_trailing_separators(canon_path);
  const fs::path r = strip_trailing_separators(canon_root);
  if (c.empty() || r.empty()) return false;
  std::vector<fs::path> rc(r.begin(), r.end());
  std::vector<fs::path> cc(c.begin(), c.end());
  if (cc.size() < rc.size()) return false;
  if (!allow_equal && cc.size() == rc.size()) return false;
  fs::path prefix;
  for (size_t i = 0; i < rc.size(); ++i) prefix /= cc[i];
  if (prefix == r) return true;
  std::error_code ec;
  return fs::equivalent(prefix, r, ec) && !ec;
}

// Strict cache-containment check for deletion targets:
// 1) Inspects fs::symlink_status / Win32 reparse attributes on the target and EVERY directory
//    component from target.parent_path() up to canon_root (refusing any symlink/junction).
// 2) Canonicalizes target.parent_path() and verifies component-prefix containment inside canon_root.
// 3) Canonicalizes target itself and verifies strict containment inside canon_root.
bool is_safe_delete_target_under_root(const fs::path& raw_target,
                                      const fs::path& canon_root,
                                      bool forbid_target_reparse = true) {
  const fs::path r = strip_trailing_separators(canon_root);
  const fs::path target = strip_trailing_separators(raw_target);
  if (r.empty() || target.empty()) return false;
  std::error_code ec;
  if (target == r || (fs::equivalent(target, r, ec) && !ec)) return false;
  if (!target.has_parent_path()) return false;
  if (forbid_target_reparse && is_reparse_or_symlink(target)) return false;

  bool reached_root = false;
  fs::path cur = strip_trailing_separators(target.parent_path());
  while (!cur.empty()) {
    ec.clear();
    if (cur == r || (fs::equivalent(cur, r, ec) && !ec)) {
      reached_root = true;
      break;
    }
    if (is_reparse_or_symlink(cur)) return false;
    const fs::path next = strip_trailing_separators(cur.parent_path());
    if (next.empty() || next == cur) break;
    cur = next;
  }
  if (!reached_root) return false;

  ec.clear();
  const fs::path canon_parent = strip_trailing_separators(fs::canonical(target.parent_path(), ec));
  if (ec || !path_has_canonical_prefix(canon_parent, r, /*allow_equal=*/true)) return false;

  ec.clear();
  const fs::path canon_target = strip_trailing_separators(fs::canonical(target, ec));
  if (ec || !path_has_canonical_prefix(canon_target, r, /*allow_equal=*/false)) return false;
  return true;
}

// Guard for directory traversal inside scan_serve_models_dir: never descend into a symlink/junction
// whose canonical destination escapes canon_root.
bool is_safe_scan_subdir_under_root(const fs::path& sub, const fs::path& canon_root) {
  const fs::path r = strip_trailing_separators(canon_root);
  const fs::path s = strip_trailing_separators(sub);
  if (r.empty() || s.empty()) return false;
  std::error_code ec;
  if (is_reparse_or_symlink(s)) {
    const fs::path canon_sub = strip_trailing_separators(fs::canonical(s, ec));
    if (ec || !path_has_canonical_prefix(canon_sub, r, /*allow_equal=*/false)) return false;
  }
  const fs::path canon_parent = strip_trailing_separators(fs::canonical(s.parent_path(), ec));
  if (ec || !path_has_canonical_prefix(canon_parent, r, /*allow_equal=*/true)) return false;
  const fs::path canon_sub = strip_trailing_separators(fs::canonical(s, ec));
  return !ec && path_has_canonical_prefix(canon_sub, r, /*allow_equal=*/false);
}

std::string dir_label_for_model_id(const fs::path& dir) {
  const fs::path clean = strip_trailing_separators(dir);
  const std::string fn = vx::platform::path_to_utf8(clean.filename());
  if (fn.empty() || fn == "." || fn == "..") return {};
  return fn;
}

std::string rel_dir_from_canonical_root(const fs::path& dir, const fs::path& canon_root) {
  const fs::path d = strip_trailing_separators(dir);
  const fs::path r = strip_trailing_separators(canon_root);
  std::error_code ec;
  if (d.empty() || r.empty() || d == r || (fs::equivalent(d, r, ec) && !ec)) return {};
  const fs::path rel = fs::relative(d, r, ec);
  if (ec || rel.empty() || rel == ".") return {};
  std::string s = vx::platform::path_to_utf8(rel);
  std::replace(s.begin(), s.end(), '\\', '/');
  while (!s.empty() && s.front() == '/') s.erase(s.begin());
  while (!s.empty() && s.back() == '/') s.pop_back();
  if (s == "." || s.starts_with("..")) return {};
  return s;
}

struct SplitShardInfo {
  bool is_split = false;
  std::string base_stem;
  int shard_idx = 1;
  int shard_total = 1;
};

SplitShardInfo parse_split_gguf_name(std::string_view fname) {
  SplitShardInfo info;
  static const std::regex kSplitRe(R"(^(.+)-([0-9]{5})-of-([0-9]{5})\.gguf$)", std::regex::icase);
  std::cmatch m;
  if (std::regex_match(fname.data(), fname.data() + fname.size(), m, kSplitRe)) {
    info.is_split = true;
    info.base_stem = m[1].str();
    info.shard_idx = std::atoi(m[2].str().c_str());
    info.shard_total = std::atoi(m[3].str().c_str());
  }
  return info;
}

std::string format_shard1_stem(const std::string& base_stem, int shard_total) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "-00001-of-%05d", shard_total);
  return base_stem + buf;
}

bool is_vision_filename(std::string_view fname) {
  const std::string lo = to_lower_ascii(fname);
  return ends_with_ci(lo, ".gguf") &&
         (lo.find("mmproj") != std::string::npos || lo.find("vision_proj") != std::string::npos ||
          lo.find("vision-proj") != std::string::npos);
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

bool is_ds41_bundle_dir(const fs::path& dir) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return false;
  if (fs::is_regular_file(dir / "ds41_manifest.json", ec)) return true;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (entry.is_regular_file(ec) && ends_with_ci(vx::platform::path_to_utf8(entry.path().filename()), ".vxds")) {
      return true;
    }
  }
  if (fs::is_regular_file(dir / "config.json", ec) &&
      (fs::is_regular_file(dir / "model.safetensors.index.json", ec) ||
       fs::is_regular_file(dir / "model.safetensors", ec))) {
    std::ifstream f(dir / "config.json");
    std::string head(4096, '\0');
    f.read(head.data(), static_cast<std::streamsize>(head.size()));
    head.resize(static_cast<size_t>(f.gcount()));
    if (contains_ci(head, "deepseek_v41") || contains_ci(head, "deepseek_v3") || contains_ci(head, "ds41")) {
      return true;
    }
  }
  return false;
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
                     DiscoveredServeBundle& out) {
  std::error_code ec;
  if (dir.empty() || !fs::is_directory(dir, ec)) return;
  std::vector<fs::path> entries;
  for (const auto& e : fs::directory_iterator(dir, ec)) entries.push_back(e.path());
  std::sort(entries.begin(), entries.end());

  for (const auto& p : entries) {
    if (p == main_model) continue;
    const std::string fname = vx::platform::path_to_utf8(p.filename());
    if (fs::is_regular_file(p, ec)) {
      if (!no_vision && out.vision_path.empty() && is_vision_filename(fname)) {
        out.vision_path = p;
      } else if (!no_drafter && out.drafter_path.empty() && is_drafter_filename(fname)) {
        out.drafter_path = p;
      }
    } else if (fs::is_directory(p, ec)) {
      if (!no_drafter && out.drafter_path.empty() && is_hf_dflash_dir(p)) {
        out.drafter_path = p;
      }
    }
  }
}

struct ScannedServeEntry {
  fs::path path;  // Primary file (shard 1 for split GGUF) or DS41 dir
  std::vector<fs::path> shard_paths;  // Exact 1-per-index verified shard paths for split GGUF
  std::string base_name;
  uint64_t total_bytes = 0;
  int shard_count = 1;
  bool is_split = false;
  bool is_fitq = false;
  bool is_ds41_dir = false;
};

struct RejectedSplitGroup {
  fs::path dir;
  std::string base_stem;
  int shard_total = 0;
  bool duplicate_shard_idx = false;
};

// Scans a single directory for complete, runnable model entries:
// - Split GGUF groups are keyed strictly by `(base_stem, shard_total)` and MUST have exact 1-per-index
//   shards `1..shard_total` with ZERO duplicate shard indices (e.g. `.gguf` + `.GGUF`)!
// - Incomplete, out-of-range, or duplicate-shard split groups are rejected rather than returned.
std::vector<ScannedServeEntry> scan_runnable_entries_in_dir(
    const fs::path& dir,
    const fs::path* enforce_canon_root = nullptr,
    std::vector<RejectedSplitGroup>* rejected_splits = nullptr) {
  std::vector<ScannedServeEntry> out;
  std::error_code ec;
  if (dir.empty() || !fs::is_directory(dir, ec)) return out;

  struct SplitGroup {
    fs::path shard1_path;
    uint64_t total_bytes = 0;
    std::map<int, fs::path> shard_paths;
    bool inconsistent = false;
    bool duplicate_shard = false;
  };
  std::map<std::pair<std::string, int>, SplitGroup> split_groups;
  std::vector<fs::path> single_files;

  for (const auto& e : fs::directory_iterator(dir, ec)) {
    if (!e.is_regular_file(ec)) continue;
    if (enforce_canon_root && is_reparse_or_symlink(e.path())) {
      std::error_code cec;
      const fs::path cf = strip_trailing_separators(fs::canonical(e.path(), cec));
      if (cec || !path_has_canonical_prefix(cf, *enforce_canon_root, /*allow_equal=*/false)) {
        continue;  // Never list or traverse a symlink pointing outside canonical root
      }
    }
    const std::string fname = vx::platform::path_to_utf8(e.path().filename());
    if (is_vision_filename(fname) || is_drafter_filename(fname)) continue;
    if (ends_with_ci(fname, ".fitq")) {
      single_files.push_back(e.path());
    } else if (ends_with_ci(fname, ".gguf")) {
      if (is_lora_filename_or_header(e.path(), fname)) continue;
      const SplitShardInfo sp = parse_split_gguf_name(fname);
      const uint64_t fsz = fs::file_size(e.path(), ec);
      if (sp.is_split) {
        auto& g = split_groups[{sp.base_stem, sp.shard_total}];
        if (sp.shard_idx < 1 || sp.shard_idx > sp.shard_total || sp.shard_total < 1) {
          g.inconsistent = true;
        } else {
          auto [it, inserted] = g.shard_paths.emplace(sp.shard_idx, e.path());
          if (!inserted) {
            g.inconsistent = true;
            g.duplicate_shard = true;
          } else {
            g.total_bytes += ec ? 0ull : fsz;
            if (sp.shard_idx == 1) g.shard1_path = e.path();
          }
        }
      } else {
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
    const bool valid = !g.inconsistent && shard_total >= 1 && !g.shard1_path.empty() &&
                       static_cast<int>(g.shard_paths.size()) == shard_total &&
                       g.shard_paths.begin()->first == 1 &&
                       g.shard_paths.rbegin()->first == shard_total;
    if (!valid) {
      if (rejected_splits) {
        rejected_splits->push_back(RejectedSplitGroup{dir, stem, shard_total, g.duplicate_shard});
      }
      continue;
    }
    ScannedServeEntry e;
    e.path = g.shard1_path;
    e.shard_paths.reserve(static_cast<size_t>(shard_total));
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

  if (out.empty() && is_ds41_bundle_dir(dir)) {
    uint64_t sum = 0;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
      if (e.is_regular_file(ec)) {
        const auto sz = fs::file_size(e.path(), ec);
        if (!ec) sum += sz;
      }
    }
    ScannedServeEntry ds;
    ds.path = strip_trailing_separators(dir);
    ds.base_name = dir_label_for_model_id(ds.path);
    ds.total_bytes = sum;
    ds.shard_count = 1;
    ds.is_ds41_dir = true;
    out.push_back(std::move(ds));
  }
  return out;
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
    return vx::platform::utf8_path(la) / "VoltaXceed" / "models";
  }
  if (const char* up = std::getenv("USERPROFILE"); up && *up) {
    return vx::platform::utf8_path(up) / ".cache" / "voltaxceed" / "models";
  }
  return fs::path("models");
#else
  if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
    return vx::platform::utf8_path(xdg) / "voltaxceed" / "models";
  }
  if (const char* home = std::getenv("HOME"); home && *home) {
    return vx::platform::utf8_path(home) / ".cache" / "voltaxceed" / "models";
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
    if (!ends_with_ci(fname, ".gguf") && !ends_with_ci(fname, ".fitq") && !ends_with_ci(fname, ".vxds")) return out;
    const fs::path parent = input.has_parent_path() ? input.parent_path() : fs::path(".");
    const SplitShardInfo sp = parse_split_gguf_name(fname);
    out.is_fitq = ends_with_ci(fname, ".fitq");
    const bool is_vxds = ends_with_ci(fname, ".vxds");
    out.source_dir = vx::platform::path_to_utf8(strip_trailing_separators(parent));

    if (sp.is_split) {
      // Require exact complete, duplicate-free `(base_stem, shard_total)` split group on disk!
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
    if (is_vxds && out.quant_tag.empty()) out.quant_tag = "DS41";
    if (!is_vxds) {
      attach_siblings(parent, out.model_path, no_drafter, no_vision, out);
    }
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
      strip_trailing_separators(best.path.parent_path()));
  out.quant_tag = best.is_ds41_dir ? std::string("DS41") : infer_quant_tag(out.display_name);
  if (out.is_fitq && out.quant_tag.empty()) out.quant_tag = "FITQ";
  if (!best.is_ds41_dir) {
    attach_siblings(input, out.model_path, no_drafter, no_vision, out);
  }
  return out;
}

namespace {

std::vector<DiscoveredServeBundle> scan_serve_models_dir_impl(
    const fs::path& dir,
    bool no_drafter,
    bool no_vision,
    std::vector<RejectedSplitGroup>* rejected_splits_out) {
  std::vector<DiscoveredServeBundle> out;
  std::error_code ec;
  const fs::path root = resolve_existing_dir_canonical(dir);
  if (root.empty()) return out;

  std::set<std::string> seen_paths;
  std::set<std::string> used_ids;

  auto collect_dir = [&](const fs::path& raw_d, bool is_root_dir) {
    const fs::path d = strip_trailing_separators(raw_d);
    if (!is_root_dir && !is_safe_scan_subdir_under_root(d, root)) return;
    const auto entries = scan_runnable_entries_in_dir(d, &root, rejected_splits_out);
    if (entries.empty()) return;

    // Stable canonical IDs (P0-2 + Codex R4-R12):
    // - Root files (`is_root_dir`): single -> `raw_stem` (or `raw_filename` on same-dir dup ext);
    //   split GGUF -> shard-1 stem (`m-00001-of-00002`), never shifting when siblings are added/removed!
    // - Subdirectory files (`!is_root_dir`): ALWAYS directory-qualified `<rel_dir>/<stem>` (or
    //   `<rel_dir>/<raw_filename>` on same-dir dup ext) even when alone, so adding `a__repo/m.gguf`
    //   alongside `b__repo/m.gguf` NEVER shifts `b__repo/m`'s ID!
    std::unordered_map<std::string, int> single_stem_counts;
    for (const auto& e : entries) {
      if (!e.is_split && !e.is_ds41_dir) {
        single_stem_counts[vx::platform::path_to_utf8(e.path.stem())]++;
      }
    }
    const std::string rel_dir = is_root_dir ? std::string{} : rel_dir_from_canonical_root(d, root);
    for (const auto& e : entries) {
      const fs::path canon = fs::weakly_canonical(e.path, ec);
      const std::string pkey = vx::platform::path_to_utf8(ec ? e.path : canon);
      if (!seen_paths.insert(pkey).second) continue;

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

      const std::string raw_stem = e.is_ds41_dir ? e.base_name : vx::platform::path_to_utf8(e.path.stem());
      const std::string raw_filename = e.is_ds41_dir ? e.base_name : vx::platform::path_to_utf8(e.path.filename());
      const bool dup_ext_single = (!e.is_split && !e.is_ds41_dir && single_stem_counts[raw_stem] > 1);

      std::string intrinsic_name;
      if (e.is_ds41_dir) {
        intrinsic_name = rel_dir.empty() ? e.base_name : rel_dir;
      } else if (!rel_dir.empty()) {
        intrinsic_name = rel_dir + "/" + (dup_ext_single ? raw_filename : raw_stem);
      } else {
        intrinsic_name = dup_ext_single ? raw_filename : raw_stem;
      }

      std::string id = intrinsic_name;
      if (!used_ids.insert(id).second) {
        int suffix = 2;
        do {
          id = intrinsic_name + "-" + std::to_string(suffix++);
        } while (!used_ids.insert(id).second);
      }
      if (!e.is_split && !e.is_ds41_dir) {
        if (rel_dir.empty()) {
          used_ids.insert(raw_filename);
          if (dup_ext_single) used_ids.insert(raw_stem);
        } else {
          used_ids.insert(rel_dir + "/" + raw_filename);
          if (dup_ext_single) used_ids.insert(rel_dir + "/" + raw_stem);
        }
      }
      b.model_id = id;
      if (!e.is_ds41_dir) {
        attach_siblings(d, b.model_path, no_drafter, no_vision, b);
      }
      out.push_back(std::move(b));
    }
  };

  // Level 0: direct files in `root`
  collect_dir(root, /*is_root_dir=*/true);

  // Level 1 & Level 2 subdirectories (sorted deterministically, skipping symlinks/junctions escaping `root`)
  std::vector<fs::path> level1;
  for (const auto& e : fs::directory_iterator(root, ec)) {
    const fs::path cand = root / e.path().filename();
    if (!fs::is_directory(cand, ec)) continue;
    if (!is_safe_scan_subdir_under_root(cand, root)) continue;
    level1.push_back(cand);
  }
  std::sort(level1.begin(), level1.end());
  for (const auto& sub : level1) {
    if (is_hf_dflash_dir(sub)) continue;
    const size_t before = out.size();
    collect_dir(sub, /*is_root_dir=*/false);
    if (out.size() > before) continue;
    std::vector<fs::path> level2;
    for (const auto& e2 : fs::directory_iterator(sub, ec)) {
      const fs::path cand2 = sub / e2.path().filename();
      if (!fs::is_directory(cand2, ec)) continue;
      if (!is_safe_scan_subdir_under_root(cand2, root)) continue;
      level2.push_back(cand2);
    }
    std::sort(level2.begin(), level2.end());
    for (const auto& sub2 : level2) {
      if (is_hf_dflash_dir(sub2)) continue;
      collect_dir(sub2, /*is_root_dir=*/false);
    }
  }

  return out;
}

}  // namespace

std::vector<DiscoveredServeBundle> scan_serve_models_dir(const std::filesystem::path& dir,
                                                         bool no_drafter,
                                                         bool no_vision) {
  return scan_serve_models_dir_impl(dir, no_drafter, no_vision, nullptr);
}

std::vector<CachedServeModelInfo> list_cached_serve_models(
    const std::vector<std::filesystem::path>& extra_dirs,
    const std::filesystem::path& cache_dir_override) {
  std::vector<fs::path> roots;
  roots.push_back(default_vx_cache_dir(cache_dir_override));
  for (const auto& d : extra_dirs) {
    if (!d.empty()) roots.push_back(d);
  }

  std::vector<CachedServeModelInfo> out;
  std::set<std::string> seen_canon;
  std::error_code ec;

  for (const auto& raw_root : roots) {
    const fs::path root = resolve_existing_dir_canonical(raw_root);
    if (root.empty()) continue;
    const auto bundles = scan_serve_models_dir(root, false, false);
    for (const auto& b : bundles) {
      std::error_code cec;
      const fs::path canon = fs::weakly_canonical(b.model_path, cec);
      const std::string ckey = vx::platform::path_to_utf8(cec ? b.model_path : canon);
      if (!seen_canon.insert(ckey).second) continue;

      CachedServeModelInfo info;
      info.id = b.model_id;
      info.entry_path = b.model_path;
      info.bundle = b;
      info.modified_unix = file_mtime_unix(b.model_path);
      out.push_back(std::move(info));
    }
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
                               const std::filesystem::path& cache_dir_override) {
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
      const fs::path cand = root / ent.path().filename();
      if (!fs::is_directory(cand, ec)) continue;
      const std::string dn_exact = vx::platform::path_to_utf8(cand.filename());
      const std::string dn_low = to_lower_ascii(dn_exact);
      if (dn_exact == q || dn_exact == q_slug) repo_exact_matches.push_back(cand);
      if (dn_low == q_low || dn_low == q_slug_low) repo_ci_matches.push_back(cand);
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

  if (is_hf_prefix) {
    const fs::path rd = resolve_unique_repo_dir(err_out);
    if (!err_out.empty()) return false;
    if (rd.empty()) {
      err_out = "no cached repository matched '" + std::string(query) + "'";
      return false;
    }
    if (!is_safe_delete_target_under_root(rd, root, /*forbid_target_reparse=*/true)) {
      err_out = "refusing to delete path or symlink/junction outside cache directory";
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

  std::vector<RejectedSplitGroup> rejected_splits;
  const auto bundles = scan_serve_models_dir_impl(root, false, false, &rejected_splits);

  // Two-pass ID/alias resolution (P0-2 + Codex R4-R12):
  // Pass 1 finalizes ALL display IDs and global/per-dir stem & filename counts so NO alias shadows a listed ID!
  std::set<std::string> all_display_ids_exact;
  std::set<std::string> all_display_ids_ci;
  std::unordered_map<std::string, int> global_stem_counts_exact;
  std::unordered_map<std::string, int> global_stem_counts_ci;
  std::unordered_map<std::string, int> single_filename_counts_exact;
  std::unordered_map<std::string, int> single_filename_counts_ci;
  std::map<std::pair<std::string, std::string>, int> dir_stem_counts;
  for (const auto& b : bundles) {
    all_display_ids_exact.insert(b.model_id);
    all_display_ids_ci.insert(to_lower_ascii(b.model_id));
    global_stem_counts_exact[b.display_name]++;
    global_stem_counts_ci[to_lower_ascii(b.display_name)]++;
    if (b.shard_count == 1 && !b.is_ds41_dir) {
      const std::string fn = vx::platform::path_to_utf8(b.model_path.filename());
      single_filename_counts_exact[fn]++;
      single_filename_counts_ci[to_lower_ascii(fn)]++;
    }
    dir_stem_counts[{b.source_dir, b.display_name}]++;
  }

  std::vector<const DiscoveredServeBundle*> display_exact_matches;
  std::vector<const DiscoveredServeBundle*> alias_exact_matches;
  std::vector<const DiscoveredServeBundle*> combined_ci_matches;
  bool has_repo_conflict_model = false;

  for (const auto& b : bundles) {
    const fs::path sd = vx::platform::utf8_path(b.source_dir);
    const std::string rel_dir = b.is_ds41_dir ? rel_dir_from_canonical_root(b.model_path, root)
                                              : rel_dir_from_canonical_root(sd, root);
    const bool in_subdir = !rel_dir.empty();
    const std::string shard1_stem = b.is_ds41_dir ? b.display_name : vx::platform::path_to_utf8(b.model_path.stem());
    const std::string raw_filename = b.is_ds41_dir ? b.display_name : vx::platform::path_to_utf8(b.model_path.filename());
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

    if (in_subdir && !b.is_ds41_dir) {
      add_alias(rel_dir + "/" + shard1_stem, true, true);
      if (stem_unique_in_dir) {
        add_alias(rel_dir + "/" + b.display_name, true, true);
      }
      // Bare short stem for subdirectory models (P0-2): allowed ONLY if it does not shadow an exact
      // root model_id AND resolves uniquely across the entire cache; multiple subdir matches trigger
      // an explicit ambiguity refusal rather than silently deleting the wrong repo's model!
      add_alias(shard1_stem, true, true);
      if (b.shard_count == 1) {
        add_exact_only_alias(rel_dir + "/" + raw_filename);
        add_exact_only_alias(raw_filename);
      }
    } else if (!b.is_ds41_dir && b.shard_count == 1) {
      add_exact_only_alias(raw_filename);
    }

    if (b.shard_count > 1) {
      const std::string low_dn = to_lower_ascii(b.display_name);
      const bool glob_exact = (single_filename_counts_exact.count(b.display_name) == 0);
      const bool glob_ci = (single_filename_counts_ci.count(low_dn) == 0);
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
    // when ANY colliding model exists!
    if (!has_repo_conflict_model) {
      if (exact_aliases.count(q) > 0 || exact_only_aliases.count(q) > 0 || ci_aliases.count(q_low) > 0) {
        has_repo_conflict_model = true;
      } else {
        std::set<std::string> conflict_ids;
        conflict_ids.insert(b.model_id);
        conflict_ids.insert(b.display_name);
        if (b.shard_count == 1 && !b.is_ds41_dir) conflict_ids.insert(raw_filename);
        if (in_subdir && !b.is_ds41_dir) {
          conflict_ids.insert(rel_dir + "/" + shard1_stem);
          conflict_ids.insert(rel_dir + "/" + b.display_name);
          if (b.shard_count == 1) conflict_ids.insert(rel_dir + "/" + raw_filename);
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

  const DiscoveredServeBundle* target = nullptr;
  if (display_exact_matches.size() == 1) {
    target = display_exact_matches[0];
  } else if (display_exact_matches.size() > 1) {
    err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
              std::to_string(display_exact_matches.size()) +
              " cached models; use the exact listed ID or 'hf:org/repo'";
    return false;
  } else if (alias_exact_matches.size() == 1) {
    const DiscoveredServeBundle* cand = alias_exact_matches[0];
    if (q.find('/') == std::string::npos) {
      size_t split_stem_conflicts = 0;
      for (const auto& other : bundles) {
        if (&other != cand && other.shard_count > 1 && other.display_name == q) {
          ++split_stem_conflicts;
        }
      }
      if (split_stem_conflicts > 0) {
        err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
                  std::to_string(split_stem_conflicts + 1) +
                  " cached models; use the exact listed ID or 'hf:org/repo'";
        return false;
      }
    }
    target = cand;
  } else if (alias_exact_matches.size() > 1) {
    err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
              std::to_string(alias_exact_matches.size()) +
              " cached models; use the exact listed ID or 'hf:org/repo'";
    return false;
  } else if (combined_ci_matches.size() == 1) {
    const DiscoveredServeBundle* cand = combined_ci_matches[0];
    size_t ci_conflicts = 0;
    for (const auto& other : bundles) {
      if (&other == cand) continue;
      const fs::path osd = vx::platform::utf8_path(other.source_dir);
      const std::string odir = other.is_ds41_dir ? std::string{} : rel_dir_from_canonical_root(osd, root);
      const std::string ofn = other.is_ds41_dir ? other.display_name : vx::platform::path_to_utf8(other.model_path.filename());
      bool collides = (to_lower_ascii(other.display_name) == q_low) || (to_lower_ascii(ofn) == q_low);
      if (!collides && !odir.empty()) {
        collides = (to_lower_ascii(odir + "/" + other.display_name) == q_low) ||
                   (to_lower_ascii(odir + "/" + ofn) == q_low);
      }
      if (collides) ++ci_conflicts;
    }
    if (ci_conflicts > 0) {
      err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
                std::to_string(ci_conflicts + 1) +
                " cached models with different casing; specify exact case or 'hf:org/repo'";
      return false;
    }
    target = cand;
  } else if (combined_ci_matches.size() > 1) {
    err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
              std::to_string(combined_ci_matches.size()) +
              " cached models with different casing; specify exact case or 'hf:org/repo'";
    return false;
  }

  if (target != nullptr) {
    if (!is_safe_delete_target_under_root(target->model_path, root, /*forbid_target_reparse=*/true)) {
      err_out = "refusing to delete path or symlink/junction outside cache directory";
      return false;
    }
    if (target->is_ds41_dir) {
      fs::remove_all(target->model_path, ec);
      if (ec) {
        err_out = "failed to remove '" + vx::platform::path_to_utf8(target->model_path) + "': " + ec.message();
        return false;
      }
      removed_id_out = target->model_id;
      return true;
    }
    const fs::path sd = strip_trailing_separators(vx::platform::utf8_path(target->source_dir));
    const std::string main_fn = vx::platform::path_to_utf8(target->model_path.filename());
    const SplitShardInfo target_si = parse_split_gguf_name(main_fn);
    bool removed_any = false;
    auto remove_sidecars = [&](const fs::path& p) {
      std::error_code rec;
      for (const char* ext : {".vx_rev", ".bxd_rev"}) {
        fs::path sp = p;
        sp += ext;
        if (fs::exists(fs::symlink_status(sp, rec)) && !rec &&
            is_safe_delete_target_under_root(sp, root, /*forbid_target_reparse=*/true)) {
          (void)fs::remove(sp, rec);
        }
      }
    };
    if (target_si.is_split) {
      // P0-3: Verify exact 1-per-index shard list AND no duplicate shard appeared on disk before deleting!
      if (static_cast<int>(target->shard_paths.size()) != target->shard_count || target->shard_paths.empty()) {
        err_out = "refusing to delete split GGUF '" + target->model_id + "': shard list mismatch";
        return false;
      }
      for (const auto& spath : target->shard_paths) {
        if (!is_safe_delete_target_under_root(spath, root, /*forbid_target_reparse=*/true)) {
          err_out = "refusing to delete split shard or symlink/junction outside cache directory";
          return false;
        }
      }
      for (const auto& spath : target->shard_paths) {
        std::error_code rec;
        if (fs::remove(spath, rec) && !rec) {
          removed_any = true;
          remove_sidecars(spath);
        }
      }
    } else {
      std::error_code rec;
      removed_any = fs::remove(target->model_path, rec) && !rec;
      if (removed_any) remove_sidecars(target->model_path);
    }
    if (removed_any) {
      // Prune now-empty subdirectories strictly inside canonical root (never crossing symlinks/junctions).
      fs::path cur_dir = sd;
      while (!cur_dir.empty() && is_safe_delete_target_under_root(cur_dir, root, /*forbid_target_reparse=*/true)) {
        std::error_code eec;
        if (!fs::is_empty(cur_dir, eec) || eec) break;
        if (!fs::remove(cur_dir, eec) || eec) break;
        cur_dir = strip_trailing_separators(cur_dir.parent_path());
      }
      removed_id_out = target->model_id;
      return true;
    }
    err_out = "failed removing files for '" + target->model_id + "'";
    return false;
  }

  // P0-3: If the query explicitly targeted a rejected duplicate/inconsistent split GGUF group, report clearly.
  for (const auto& rs : rejected_splits) {
    const std::string rdir = rel_dir_from_canonical_root(rs.dir, root);
    const std::string s1 = format_shard1_stem(rs.base_stem, rs.shard_total);
    std::vector<std::string> names = {s1, rs.base_stem};
    if (!rdir.empty()) {
      names.push_back(rdir + "/" + s1);
      names.push_back(rdir + "/" + rs.base_stem);
    }
    for (const auto& nm : names) {
      if (nm == q || to_lower_ascii(nm) == q_low) {
        err_out = rs.duplicate_shard_idx
                      ? ("refusing to delete split GGUF '" + std::string(query) +
                         "': duplicate shard index detected in directory")
                      : ("refusing to delete incomplete/inconsistent split GGUF '" + std::string(query) + "'");
        return false;
      }
    }
  }

  if (has_repo_candidate) {
    const fs::path rd = resolve_unique_repo_dir(err_out);
    if (!err_out.empty()) return false;
    if (rd.empty()) {
      err_out = "no cached model matched '" + std::string(query) + "'";
      return false;
    }
    if (!is_safe_delete_target_under_root(rd, root, /*forbid_target_reparse=*/true)) {
      err_out = "refusing to delete path or symlink/junction outside cache directory";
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
            std::string joined;
            for (const auto& elem : v) {
              if (!joined.empty()) joined.push_back(',');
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

  std::istringstream lines(raw);
  std::string line;
  int line_no = 0;
  while (std::getline(lines, line)) {
    ++line_no;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    bool in_sq = false, in_dq = false, esc = false;
    size_t comment_pos = std::string::npos;
    for (size_t i = 0; i < line.size(); ++i) {
      const char c = line[i];
      if (esc) { esc = false; continue; }
      if (in_dq && c == '\\') { esc = true; continue; }
      if (!in_sq && c == '"') { in_dq = !in_dq; continue; }
      if (!in_dq && c == '\'') { in_sq = !in_sq; continue; }
      if (!in_sq && !in_dq && c == '#') { comment_pos = i; break; }
    }
    if (comment_pos != std::string::npos) line.resize(comment_pos);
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
      std::string inner = val.substr(1, val.size() - 2);
      std::string joined;
      size_t p = 0;
      while (p < inner.size()) {
        size_t q = inner.find(',', p);
        std::string_view tok = (q == std::string::npos) ? std::string_view(inner).substr(p)
                                                        : std::string_view(inner).substr(p, q - p);
        std::string uq = unquote(tok);
        if (!uq.empty()) {
          if (!joined.empty()) joined.push_back(',');
          joined += uq;
        }
        if (q == std::string::npos) break;
        p = q + 1;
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
