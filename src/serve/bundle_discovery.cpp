#include "serve/bundle_discovery.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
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

#include "ds41/vxds_format.h"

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
  size_t idx_width = 5;
  size_t cnt_width = 5;
};

// Unified with `src/gguf/gguf.cpp:293-317`: matches 4..6 digit split indices and counts
// with case-insensitive `-of-` and `.gguf` (e.g., `demo-0001-OF-0002.GGUF` or `m-00001-of-00002.gguf`).
SplitShardInfo parse_split_gguf_name(std::string_view name) {
  SplitShardInfo info;
  auto is_digit = [](char c) { return c >= '0' && c <= '9'; };
  auto ieq_ch = [](char a, char b) {
    if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
    if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
    return a == b;
  };
  if (name.size() < 19) return info;  // shortest with non-empty prefix: "a-0001-of-0001.gguf" (19)
  const size_t ext_pos = name.size() - 5;
  if (name[ext_pos] != '.' || !ieq_ch(name[ext_pos + 1], 'g') || !ieq_ch(name[ext_pos + 2], 'g') ||
      !ieq_ch(name[ext_pos + 3], 'u') || !ieq_ch(name[ext_pos + 4], 'f')) {
    return info;
  }
  size_t cnt_start = ext_pos;
  while (cnt_start > 0 && is_digit(name[cnt_start - 1])) --cnt_start;
  const size_t cnt_len = ext_pos - cnt_start;
  if (cnt_len < 4 || cnt_len > 6 || cnt_start < 4) return info;
  const size_t of_start = cnt_start - 4;
  if (name[of_start] != '-' || !ieq_ch(name[of_start + 1], 'o') || !ieq_ch(name[of_start + 2], 'f') ||
      name[of_start + 3] != '-') {
    return info;
  }
  size_t idx_start = of_start;
  while (idx_start > 0 && is_digit(name[idx_start - 1])) --idx_start;
  const size_t idx_len = of_start - idx_start;
  if (idx_len < 4 || idx_len > 6 || idx_start < 2 || name[idx_start - 1] != '-') return info;

  const std::string idx_str(name.substr(idx_start, idx_len));
  const std::string cnt_str(name.substr(cnt_start, cnt_len));
  info.is_split = true;
  info.base_stem = std::string(name.substr(0, idx_start - 1));
  info.shard_idx = std::atoi(idx_str.c_str());
  info.shard_total = std::atoi(cnt_str.c_str());
  info.idx_width = idx_len;
  info.cnt_width = cnt_len;
  return info;
}

std::string format_shard1_stem(const std::string& base_stem, int shard_total,
                               size_t idx_width = 5, size_t cnt_width = 5) {
  auto zpad = [](int v, size_t w) {
    std::string s = std::to_string(v);
    if (s.size() < w) s.insert(0, w - s.size(), '0');
    return s;
  };
  return base_stem + "-" + zpad(1, idx_width) + "-of-" + zpad(shard_total, cnt_width);
}

bool is_vision_filename(std::string_view fname) {
  const std::string lo = to_lower_ascii(fname);
  return ends_with_ci(lo, ".gguf") &&
         (lo.find("mmproj") != std::string::npos || lo.find("vision_proj") != std::string::npos ||
          lo.find("vision-proj") != std::string::npos);
}

// Separator/word-bounded ASCII token check so `"vision"` matches `"-vision."` / `"_vision_"`
// without matching inside unrelated words like `"revision"` (`Qwen4-Revision2-Q4_K_M.gguf`)!
bool has_sep_token_ci(std::string_view lo, std::string_view tok) {
  if (tok.empty() || lo.size() < tok.size()) return false;
  auto is_sep = [](char ch) {
    return ch == '-' || ch == '_' || ch == '.' || ch == '/' || ch == '\\' || ch == ' ';
  };
  size_t pos = 0;
  while ((pos = lo.find(tok, pos)) != std::string_view::npos) {
    const bool left_ok = (pos == 0) || is_sep(lo[pos - 1]);
    const size_t end = pos + tok.size();
    const bool right_ok = (end == lo.size()) || is_sep(lo[end]);
    if (left_ok && right_ok) return true;
    ++pos;
  }
  return false;
}

// P1-6: Metadata-first DS41 auxiliary file check mirroring `src/ds41/vxds_format.cpp:176-181, 867`.
// Inspects GGUF `general.architecture` / `general.type` FIRST so normal LLMs (e.g. `Qwen4-Revision2-Q4_K_M.gguf`)
// are NEVER falsely excluded, and falls back to strict separator-bounded DS41 component tokens when unreadable.
bool is_ds41_aux_file(const fs::path& p, std::string_view fname) {
  const std::string lo = to_lower_ascii(fname);
  if (ends_with_ci(lo, ".vxengram") || ends_with_ci(lo, ".vxvis")) return true;
  if (ends_with_ci(lo, ".vxds")) {
    return has_sep_token_ci(lo, "dspark");
  }
  if (!ends_with_ci(lo, ".gguf")) return false;

  try {
    const auto sh = vx::gguf::read_shard(p, 0);
    std::string arch;
    std::string gtype;
    bool has_clip_kv = false;
    for (const auto& [kk, vv] : sh.kv) {
      if (kk == "general.architecture" && vv.type == vx::gguf::ValueType::STRING) {
        arch = to_lower_ascii(vv.s);
      } else if (kk == "general.type" && vv.type == vx::gguf::ValueType::STRING) {
        gtype = to_lower_ascii(vv.s);
      } else if (kk.rfind("clip.", 0) == 0) {
        has_clip_kv = true;
      }
    }
    if (gtype == "mmproj" || gtype == "projector" || gtype == "adapter") return true;
    if (arch == "clip" || arch == "mmproj" || arch == "projector" || arch == "vision") return true;
    if (arch.find("engram") != std::string::npos || arch.find("dspark") != std::string::npos ||
        arch.find("ds41_vision") != std::string::npos || arch.find("deepseek_v41_vision") != std::string::npos) {
      return true;
    }
    if (!arch.empty()) {
      // Valid runnable LLM GGUF architecture (e.g. qwen3moe, qwen4, llama, mistral, deepseek2): NEVER exclude!
      return false;
    }
    if (has_clip_kv) return true;
  } catch (const std::exception&) {
    // Non-GGUF placeholder / unreadable header: fall back to strict separator-bounded component tokens.
  }

  return has_sep_token_ci(lo, "dspark") ||
         has_sep_token_ci(lo, "engram") ||
         has_sep_token_ci(lo, "mmproj") ||
         has_sep_token_ci(lo, "vision");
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

// Collects ONLY the recognized DS41 model files directly owned by a DS41 bundle directory
// (never unrelated user files like `notes.txt`, never unreferenced `.safetensors` like `adapter_model.safetensors`,
// and never subdirectories like `other/B.gguf`).
// Raw Safetensors selection mirrors `src/ds41/vxds_format.cpp:2013-2062`:
// - If `model.safetensors.index.json` exists, parse `weight_map` and own ONLY those exact referenced shard filenames
//   (+ index/config/tokenizer sidecars); refuse ownership if index is malformed/empty/traversal.
// - Else if single-file `model.safetensors` exists, own ONLY `model.safetensors` (+ config/tokenizer sidecars).
std::string_view strip_utf8_bom_sv(std::string_view s) {
  if (s.size() >= 3 &&
      static_cast<unsigned char>(s[0]) == 0xEF &&
      static_cast<unsigned char>(s[1]) == 0xBB &&
      static_cast<unsigned char>(s[2]) == 0xBF) {
    return s.substr(3);
  }
  return s;
}

bool inspect_ds41_manifest_json(const fs::path& manifest_path) {
  try {
    std::ifstream mf(manifest_path, std::ios::binary);
    if (!mf) return false;
    std::ostringstream ss;
    ss << mf.rdbuf();
    const std::string raw = ss.str();
    const std::string_view sv = strip_utf8_bom_sv(raw);
    if (sv.empty()) return false;
    const auto j = nlohmann::ordered_json::parse(sv.begin(), sv.end());
    if (j.is_object()) {
      for (const char* key : {"format", "model_type", "arch", "architecture", "family", "model"}) {
        if (j.contains(key) && j[key].is_string()) {
          const std::string val = to_lower_ascii(j[key].get<std::string>());
          if (val == "ds41" || val.starts_with("deepseek_v4") || val.starts_with("deepseekv4") ||
              val.find("deepseek_v41") != std::string::npos || val.find("deepseek-v4.1") != std::string::npos) {
            return true;
          }
        }
      }
      if (j.contains("engram_layer_ids") || j.contains("csa_kv_source_layer_ids")) return true;
    }
    return false;
  } catch (const std::exception&) {
    std::ifstream mf(manifest_path, std::ios::binary);
    std::string mhead(65536, '\0');
    mf.read(mhead.data(), static_cast<std::streamsize>(mhead.size()));
    mhead.resize(static_cast<size_t>(mf.gcount()));
    return contains_ci(mhead, "deepseek_v41");
  }
}

bool collect_ds41_bundle_files(const fs::path& dir,
                               std::vector<fs::path>& owned_files,
                               uint64_t& total_bytes,
                               bool* damaged_ds41_out = nullptr,
                               bool* can_serve_ds41_out = nullptr,
                               bool* has_ds41_evidence_out = nullptr) {
  owned_files.clear();
  total_bytes = 0;
  if (damaged_ds41_out) *damaged_ds41_out = false;
  if (can_serve_ds41_out) *can_serve_ds41_out = false;
  if (has_ds41_evidence_out) *has_ds41_evidence_out = false;
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return false;

  bool has_core_vxds = false;
  bool has_manifest = fs::is_regular_file(dir / "ds41_manifest.json", ec);
  bool has_ds41_safetensors = false;
  bool ds41_st_uses_index = false;
  bool damaged_raw_safetensors = false;
  std::set<std::string> owned_st_filenames;

  const fs::path cfg_path = dir / "config.json";
  const fs::path idx_path = dir / "model.safetensors.index.json";
  const fs::path single_st_path = dir / "model.safetensors";
  const fs::path manifest_path = dir / "manifest.json";
  const bool has_idx_file = fs::is_regular_file(idx_path, ec);
  const bool has_single_st = fs::is_regular_file(single_st_path, ec);

  // R8 P1-2 & P1-3: Share ONE unified UTF-8 BOM-safe structural `config.json` inspector with `vxds_format.cpp`!
  const vx::ds41::Ds41ConfigInspection cfg_info = vx::ds41::inspect_ds41_config_json(cfg_path);
  const bool has_cfg_file = cfg_info.file_exists;
  const bool cfg_json_valid = cfg_info.json_valid;
  const bool cfg_identifies_ds41 = cfg_info.identifies_ds41;
  const bool cfg_corrupt = has_cfg_file && !cfg_json_valid;

  bool manifest_identifies_ds41 = false;
  if (fs::is_regular_file(manifest_path, ec)) {
    manifest_identifies_ds41 = inspect_ds41_manifest_json(manifest_path);
  }

  std::vector<fs::path> entries;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (entry.is_regular_file(ec)) entries.push_back(entry.path());
  }
  std::sort(entries.begin(), entries.end());

  bool has_split_safetensors = false;
  bool has_ds41_gguf = false;
  for (const auto& p : entries) {
    const std::string fn = vx::platform::path_to_utf8(p.filename());
    const std::string lo = to_lower_ascii(fn);
    if (ends_with_ci(lo, ".vxds") && !has_sep_token_ci(lo, "dspark")) {
      has_core_vxds = true;
    }
    if (ends_with_ci(lo, ".safetensors") && lo.find("-of-") != std::string::npos) {
      has_split_safetensors = true;
    }
    if (!has_ds41_gguf && ends_with_ci(lo, ".gguf") && !is_ds41_aux_file(p, fn) &&
        vx::ds41::is_deepseek_v41_model_path(p)) {
      has_ds41_gguf = true;
    }
  }

  const bool has_ds41_evidence =
      has_core_vxds || has_manifest || manifest_identifies_ds41 || cfg_identifies_ds41 || has_ds41_gguf;

  if (has_idx_file) {
    // Parse `weight_map` from `model.safetensors.index.json` strictly matching `vxds_format.cpp` (BOM-safe).
    bool index_valid = false;
    try {
      std::ifstream idxf(idx_path, std::ios::binary);
      std::ostringstream ss;
      ss << idxf.rdbuf();
      const std::string raw_idx = ss.str();
      const std::string_view sv_idx = strip_utf8_bom_sv(raw_idx);
      const auto j = nlohmann::ordered_json::parse(sv_idx.begin(), sv_idx.end());
      if (j.is_object() && j.contains("weight_map") && j["weight_map"].is_object() && !j["weight_map"].empty()) {
        index_valid = true;
        for (const auto& [_, fv] : j["weight_map"].items()) {
          if (!fv.is_string()) {
            index_valid = false;
            break;
          }
          const std::string sfn = fv.get<std::string>();
          if (sfn.empty() || !ends_with_ci(sfn, ".safetensors") ||
              sfn.find('/') != std::string::npos || sfn.find('\\') != std::string::npos ||
              sfn == "." || sfn == ".." || sfn.find("..") != std::string::npos) {
            index_valid = false;
            break;
          }
          owned_st_filenames.insert(sfn);
        }
        // R7 P1-1: Verify EVERY shard referenced in `weight_map` actually exists on disk!
        if (index_valid && !owned_st_filenames.empty()) {
          for (const auto& sfn : owned_st_filenames) {
            std::error_code sec;
            if (!fs::is_regular_file(dir / vx::platform::utf8_path(sfn), sec) || sec) {
              index_valid = false;
              break;
            }
          }
        }
      }
    } catch (const std::exception&) {
      index_valid = false;
    }
    if (has_cfg_file && cfg_json_valid && cfg_identifies_ds41 && index_valid && !owned_st_filenames.empty()) {
      has_ds41_safetensors = true;
      ds41_st_uses_index = true;
    } else {
      owned_st_filenames.clear();
      // R7 P0-3 & P1-1: Protect ANY dir with corrupt/invalid index, missing referenced shard,
      // missing `config.json` alongside an index, corrupt/truncated `config.json` alongside an index
      // (EVEN WITHOUT `manifest.json` or `.vxds`!), or DS41 config with bad index!
      if (!index_valid || !has_cfg_file || cfg_corrupt || cfg_identifies_ds41) {
        damaged_raw_safetensors = true;
      }
    }
  } else if (has_cfg_file && cfg_json_valid && cfg_identifies_ds41) {
    if (has_split_safetensors) {
      // R5 P0-2 & R6 P1-2: DS41 config + split safetensors shards missing `model.safetensors.index.json`!
      damaged_raw_safetensors = true;
    } else if (has_single_st) {
      has_ds41_safetensors = true;
      ds41_st_uses_index = false;
      owned_st_filenames.insert("model.safetensors");
    }
  } else if (cfg_corrupt && (has_ds41_evidence || has_split_safetensors || has_single_st)) {
    // R6 P0-4 & R7 P0-3: Corrupt/truncated `config.json` alongside raw `.safetensors` weights or DS41 evidence!
    damaged_raw_safetensors = true;
  } else if (has_ds41_evidence && !has_cfg_file && has_split_safetensors) {
    damaged_raw_safetensors = true;
  }

  // R8 P1-2 & R9 P0-8: Share the EXACT format-selection decision with `vx::ds41::resolve_deepseek_v41_paths()`,
  // AND decouple deletion protection (`*damaged_ds41_out`) from servability (`*can_serve_ds41_out`):
  // - If the real loader selects `SourceFormat::Vxds`, keep the VXDS model discoverable even when co-located raw
  //   SafeTensors are incomplete (while `vx rm` still refuses deletion safely).
  // - Conversely, if DS41 core/evidence exists (e.g. `core.vxds` + incomplete DS41 GGUF shard `Q4-00001-of-00002.gguf`)
  //   and unified DS41 resolution fails for ANY reason, ALWAYS mark `*damaged_ds41_out = true` so the directory is
  //   registered in `RejectedDs41Dir` and `vx rm <dir>` NEVER falls through to deleting an unrelated `other/<dir>.gguf`!
  bool can_serve = false;
  bool ds41_resolution_failed = false;
  if (has_core_vxds || has_ds41_safetensors || has_manifest || has_ds41_gguf) {
    vx::ds41::ResolvedDs41Paths rp;
    std::string rerr;
    const vx::ds41::ResolveDs41Options core_only{/*discover_dspark=*/false, /*discover_engram=*/false,
                                                 /*discover_vision=*/false};
    const bool resolved_ok = vx::ds41::resolve_deepseek_v41_paths(dir, &rp, &rerr, core_only);
    if (resolved_ok && rp.format == vx::ds41::SourceFormat::Vxds) {
      can_serve = true;
    } else if (resolved_ok && rp.format == vx::ds41::SourceFormat::RawSafetensors) {
      can_serve = has_ds41_safetensors && !damaged_raw_safetensors;
    } else if (resolved_ok && rp.format == vx::ds41::SourceFormat::VtqGguf) {
      // Complete VTQ GGUF shards are already exposed as normal GGUF entries; not a damaged DS41 dir.
      can_serve = false;
    } else if (has_manifest && !damaged_raw_safetensors && !has_ds41_gguf && !has_core_vxds) {
      can_serve = true;
    } else {
      ds41_resolution_failed = true;
    }
  }
  if (damaged_ds41_out) *damaged_ds41_out = damaged_raw_safetensors || ds41_resolution_failed;
  if (can_serve_ds41_out) *can_serve_ds41_out = can_serve;
  if (has_ds41_evidence_out) *has_ds41_evidence_out = has_ds41_evidence || has_ds41_safetensors;

  if (!has_core_vxds && !has_manifest && !has_ds41_safetensors) return false;

  for (const auto& p : entries) {
    const std::string fn = vx::platform::path_to_utf8(p.filename());
    const std::string lo = to_lower_ascii(fn);
    bool owned = false;
    if (ends_with_ci(lo, ".vxds") || ends_with_ci(lo, ".vxengram") || ends_with_ci(lo, ".vxvis") ||
        lo == "ds41_manifest.json" || ((has_core_vxds || manifest_identifies_ds41) && lo == "manifest.json")) {
      owned = true;
    } else if (has_ds41_safetensors) {
      // Owned ONLY when `config.json` itself structurally identifies DS41 (`cfg_identifies_ds41`), NEVER via `manifest.json` alone!
      if (owned_st_filenames.count(fn) > 0 ||
          (ds41_st_uses_index && lo == "model.safetensors.index.json") ||
          lo == "config.json" || lo == "tokenizer.json" || lo == "tokenizer_config.json" ||
          lo == "generation_config.json") {
        owned = true;
      }
    }
    if (owned) {
      owned_files.push_back(p);
      const auto sz = fs::file_size(p, ec);
      if (!ec) total_bytes += sz;
    }
  }
  return !owned_files.empty();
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

bool is_compatible_vision_projector(const fs::path& p, std::string_view fname, const fs::path& main_model) {
  if (!is_vision_filename(fname)) return false;
  if (!ends_with_ci(fname, ".gguf")) return true;
  try {
    const auto proj = vx::gguf::read_shard(p, 0);
    bool is_projector = false;
    int64_t proj_dim = 0;
    for (const auto& [kk, vv] : proj.kv) {
      if (kk.rfind("clip.", 0) == 0 || kk.rfind("vision.", 0) == 0) is_projector = true;
      if (kk == "general.architecture" && vv.type == vx::gguf::ValueType::STRING) {
        const std::string a = to_lower_ascii(vv.s);
        if (a == "clip" || a == "mmproj" || a == "projector" || a == "vision") is_projector = true;
      }
      if (kk == "general.type" && vv.type == vx::gguf::ValueType::STRING) {
        const std::string t = to_lower_ascii(vv.s);
        if (t == "mmproj" || t == "projector") is_projector = true;
      }
      if (kk == "clip.vision.projection_dim" && vv.is_int()) {
        proj_dim = vv.as_int();
      }
    }
    if (!is_projector) return false;
    // If both main model and projector are readable GGUFs with hidden dims, require projection_dim == embedding_length.
    if (proj_dim > 0 && !main_model.empty() && ends_with_ci(vx::platform::path_to_utf8(main_model.filename()), ".gguf")) {
      try {
        const auto main_sh = vx::gguf::read_shard(main_model, 0);
        std::string arch;
        for (const auto& [kk, vv] : main_sh.kv) {
          if (kk == "general.architecture" && vv.type == vx::gguf::ValueType::STRING) {
            arch = vv.s;
            break;
          }
        }
        if (!arch.empty()) {
          const std::string emb_key = arch + ".embedding_length";
          for (const auto& [kk, vv] : main_sh.kv) {
            if (kk == emb_key && vv.is_int()) {
              const int64_t main_dim = vv.as_int();
              if (main_dim > 0 && main_dim != proj_dim) return false;
              break;
            }
          }
        }
      } catch (const std::exception&) {
      }
    }
    return true;
  } catch (const std::exception&) {
    // Unparseable tiny placeholder file (e.g. unit test fixture): fall back to filename match.
    return true;
  }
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
      if (!no_vision && out.vision_path.empty() && is_compatible_vision_projector(p, fname, main_model)) {
        out.vision_path = p;
      } else if (!no_drafter && out.drafter_path.empty() && is_drafter_filename(fname)) {
        out.drafter_path = p;
      }
    } else if (fs::is_directory(p, ec)) {
      // P1-8: Keep HuggingFace DFlash2 directories strictly separate from file-based MTP `--drafter`!
      if (!no_drafter && out.dflash_dir.empty() && is_hf_dflash_dir(p)) {
        out.dflash_dir = p;
      }
    }
  }
}

struct ScannedServeEntry {
  fs::path path;  // Primary file (shard 1 for split GGUF) or DS41 dir
  std::vector<fs::path> shard_paths;  // Exact 1-per-index verified shard paths (split GGUF) or owned DS41 files
  std::string base_name;
  uint64_t total_bytes = 0;
  int shard_count = 1;
  bool is_split = false;
  bool is_fitq = false;
  bool is_ds41_dir = false;
};

struct RejectedSplitGroup {
  fs::path dir;
  fs::path discovery_root;
  std::string discovery_root_label;
  std::string base_stem;
  int shard_total = 0;
  size_t idx_width = 5;
  size_t cnt_width = 5;
  bool duplicate_shard_idx = false;
};

struct RejectedDs41Dir {
  fs::path dir;
  fs::path discovery_root;
  std::string discovery_root_label;
  std::string base_name;
};

// Scans a single directory for complete, runnable model entries:
// - Split GGUF groups support 4..6 digit indices/counts (matching src/gguf/gguf.cpp), keyed strictly by
//   `(base_stem, shard_total)`, and MUST have exact 1-per-index shards `1..shard_total` with ZERO duplicates!
// - DS41 auxiliary files (`DSpark`, `Engram`, `Vision`, `mmproj`) are excluded from standalone runnable models.
std::vector<ScannedServeEntry> scan_runnable_entries_in_dir(
    const fs::path& dir,
    const fs::path* enforce_canon_root = nullptr,
    std::vector<RejectedSplitGroup>* rejected_splits = nullptr,
    std::vector<RejectedDs41Dir>* rejected_ds41 = nullptr) {
  std::vector<ScannedServeEntry> out;
  std::error_code ec;
  if (dir.empty() || !fs::is_directory(dir, ec)) return out;

  struct SplitGroup {
    fs::path shard1_path;
    uint64_t total_bytes = 0;
    std::map<int, fs::path> shard_paths;
    size_t idx_width = 5;
    size_t cnt_width = 5;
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
    if (is_vision_filename(fname) || is_drafter_filename(fname) || is_ds41_aux_file(e.path(), fname)) continue;
    if (ends_with_ci(fname, ".fitq")) {
      single_files.push_back(e.path());
    } else if (ends_with_ci(fname, ".gguf")) {
      if (is_lora_filename_or_header(e.path(), fname)) continue;
      const SplitShardInfo sp = parse_split_gguf_name(fname);
      const uint64_t fsz = fs::file_size(e.path(), ec);
      if (sp.is_split) {
        auto& g = split_groups[{sp.base_stem, sp.shard_total}];
        g.idx_width = sp.idx_width;
        g.cnt_width = sp.cnt_width;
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
        rejected_splits->push_back(
            RejectedSplitGroup{dir, {}, {}, stem, shard_total, g.idx_width, g.cnt_width, g.duplicate_shard});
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

  if (out.empty()) {
    std::vector<fs::path> ds_files;
    uint64_t ds_sum = 0;
    bool damaged_ds41 = false;
    bool can_serve_ds41 = false;
    bool has_ds41_evidence = false;
    const bool has_ds41 =
        collect_ds41_bundle_files(dir, ds_files, ds_sum, &damaged_ds41, &can_serve_ds41, &has_ds41_evidence);
    const bool exposed_as_ds41_dir = has_ds41 && can_serve_ds41;
    // R5 P0-2, R6 P0-4/P1-2 & R10 P0-1: Protect directory-level DS41 IDs in `rejected_ds41` whenever the dir
    // is damaged OR contains DS41 evidence (e.g. `cfg_identifies_ds41` incomplete checkpoint) without being
    // exposed as a runnable directory bundle!
    if ((damaged_ds41 || (has_ds41_evidence && !exposed_as_ds41_dir)) && rejected_ds41) {
      const fs::path clean_dir = strip_trailing_separators(dir);
      rejected_ds41->push_back(RejectedDs41Dir{clean_dir, {}, {}, dir_label_for_model_id(clean_dir)});
    }
    if (exposed_as_ds41_dir) {
      ScannedServeEntry ds;
      ds.path = strip_trailing_separators(dir);
      ds.shard_paths = std::move(ds_files);
      ds.base_name = dir_label_for_model_id(ds.path);
      ds.total_bytes = ds_sum;
      ds.shard_count = 1;
      ds.is_ds41_dir = true;
      out.push_back(std::move(ds));
    }
  } else if (rejected_ds41) {
    std::vector<fs::path> unused_files;
    uint64_t unused_sum = 0;
    bool damaged_ds41 = false;
    bool has_ds41_evidence = false;
    (void)collect_ds41_bundle_files(dir, unused_files, unused_sum, &damaged_ds41, nullptr, &has_ds41_evidence);
    // R10 P0-1: Even when complete VTQ GGUF (or other GGUF) entries take precedence in `out`, any directory
    // containing a DS41 core / DS41 config MUST retain its directory-level ID in `rejected_ds41` so
    // `vx rm <dir>` NEVER falls through to alias-deleting an unrelated `other/<dir>.gguf`!
    if (damaged_ds41 || has_ds41_evidence) {
      const fs::path clean_dir = strip_trailing_separators(dir);
      rejected_ds41->push_back(RejectedDs41Dir{clean_dir, {}, {}, dir_label_for_model_id(clean_dir)});
    }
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
    if (is_ds41_aux_file(input, fname)) return out;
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
    std::vector<RejectedSplitGroup>* rejected_splits_out,
    std::vector<RejectedDs41Dir>* rejected_ds41_out = nullptr) {
  std::vector<DiscoveredServeBundle> out;
  std::error_code ec;
  const fs::path root = resolve_existing_dir_canonical(dir);
  if (root.empty()) return out;

  std::set<std::string> seen_paths;
  std::set<std::string> used_ids;

  auto collect_dir = [&](const fs::path& raw_d, bool is_root_dir) {
    const fs::path d = strip_trailing_separators(raw_d);
    if (!is_root_dir && !is_safe_scan_subdir_under_root(d, root)) return;
    const auto entries = scan_runnable_entries_in_dir(d, &root, rejected_splits_out, rejected_ds41_out);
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
    collect_dir(sub, /*is_root_dir=*/false);
    // Also inspect level-2 child directories (e.g. `ds/other/B.gguf` alongside `ds/core.vxds`, or `org/repo/m.gguf`)
    // skipping HF DFlash2 companion dirs so nested models are always visible and never silently shadowed!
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

struct UnifiedScannedBundle {
  size_t root_idx = 0;
  std::string root_label;
  bool is_cache = false;
  std::string raw_model_id;
  DiscoveredServeBundle bundle;
};

// R7 P0-4: Shared root-label computation used identically by `scan_serve_models_dirs_unified()` (`list`)
// and `remove_cached_serve_model()` (`rm`), including relative roots like `.` or `..` (even after contents disappear)!
std::string compute_root_label(const fs::path& dir, size_t fallback_index_1based = 0) {
  std::error_code ec;
  fs::path resolved = resolve_existing_dir_canonical(dir);
  if (resolved.empty()) {
    fs::path abs_p = fs::weakly_canonical(dir, ec);
    if (ec || abs_p.empty()) {
      ec.clear();
      abs_p = fs::absolute(dir, ec);
      if (!ec && !abs_p.empty()) abs_p = abs_p.lexically_normal();
    }
    resolved = strip_trailing_separators(abs_p);
  }
  std::string lbl = vx::platform::path_to_utf8(resolved.filename());
  if (lbl.empty() || lbl == "." || lbl == "..") {
    if (fallback_index_1based > 0) return "dir" + std::to_string(fallback_index_1based);
    return {};
  }
  return lbl;
}

// P0-2 & P1-5: Single unified multi-root catalog scanner shared by `scan_serve_models_dirs()`,
// `list_cached_serve_models()`, and `remove_cached_serve_model()` so final disambiguated IDs, physical paths,
// cache membership, and rejected cache entries are NEVER recomputed inconsistently!
std::vector<UnifiedScannedBundle> scan_serve_models_dirs_unified(
    const std::vector<std::filesystem::path>& dirs,
    bool no_drafter,
    bool no_vision,
    const fs::path* cache_canon_root = nullptr,
    std::vector<RejectedSplitGroup>* cache_rejected_splits = nullptr,
    std::vector<RejectedDs41Dir>* cache_rejected_ds41 = nullptr) {
  std::vector<UnifiedScannedBundle> items;
  std::set<std::string> seen_canon;
  std::map<std::string, int> raw_counts;

  for (size_t ri = 0; ri < dirs.size(); ++ri) {
    const fs::path root = resolve_existing_dir_canonical(dirs[ri]);
    if (root.empty()) continue;
    const std::string rlabel = compute_root_label(root, ri + 1);
    // R8 P0-4: Collect rejected DS41/split entries across EVERY search root (cache, nested --models-dir, AND
    // external --models-dir), stamping each entry's discovery root and root label so damaged models NEVER fall
    // through to deleting unrelated cached models via alias resolution!
    const size_t prev_rs = cache_rejected_splits ? cache_rejected_splits->size() : 0;
    const size_t prev_rd = cache_rejected_ds41 ? cache_rejected_ds41->size() : 0;
    auto found = scan_serve_models_dir_impl(
        root, no_drafter, no_vision,
        cache_rejected_splits,
        cache_rejected_ds41);
    if (cache_rejected_splits) {
      for (size_t i = prev_rs; i < cache_rejected_splits->size(); ++i) {
        (*cache_rejected_splits)[i].discovery_root = root;
        (*cache_rejected_splits)[i].discovery_root_label = rlabel;
      }
    }
    if (cache_rejected_ds41) {
      for (size_t i = prev_rd; i < cache_rejected_ds41->size(); ++i) {
        (*cache_rejected_ds41)[i].discovery_root = root;
        (*cache_rejected_ds41)[i].discovery_root_label = rlabel;
      }
    }
    for (auto& b : found) {
      std::error_code cec;
      const fs::path cp = strip_trailing_separators(fs::weakly_canonical(b.model_path, cec));
      const std::string ckey = vx::platform::path_to_utf8(cec ? b.model_path : cp);
      if (!seen_canon.insert(ckey).second) continue;
      const bool in_cache =
          (cache_canon_root != nullptr && !cache_canon_root->empty() && !cec &&
           path_has_canonical_prefix(cp, *cache_canon_root, /*allow_equal=*/b.is_ds41_dir));
      raw_counts[b.model_id]++;
      UnifiedScannedBundle u;
      u.root_idx = ri;
      u.root_label = rlabel;
      u.is_cache = in_cache;
      u.raw_model_id = b.model_id;
      u.bundle = std::move(b);
      items.push_back(std::move(u));
    }
  }

  std::set<std::string> reserved_ids;
  for (const auto& it : items) {
    if (raw_counts[it.bundle.model_id] == 1) {
      reserved_ids.insert(it.bundle.model_id);
    }
  }

  std::set<std::string> used_final_ids;
  for (auto& it : items) {
    std::string final_id = it.bundle.model_id;
    if (raw_counts[final_id] > 1 || used_final_ids.count(final_id) > 0) {
      std::string cand = it.root_label + "/" + final_id;
      if (reserved_ids.count(cand) > 0 || used_final_ids.count(cand) > 0) {
        cand = it.root_label + "#" + std::to_string(it.root_idx + 1) + "/" + final_id;
        for (int n = 2; reserved_ids.count(cand) > 0 || used_final_ids.count(cand) > 0; ++n) {
          cand = it.root_label + "#" + std::to_string(it.root_idx + 1) + "_" + std::to_string(n) + "/" + final_id;
        }
      }
      final_id = std::move(cand);
      it.bundle.model_id = final_id;
    }
    used_final_ids.insert(final_id);
  }
  return items;
}

}  // namespace

std::vector<DiscoveredServeBundle> scan_serve_models_dir(const std::filesystem::path& dir,
                                                         bool no_drafter,
                                                         bool no_vision) {
  return scan_serve_models_dir_impl(dir, no_drafter, no_vision, nullptr, nullptr);
}

// P1-5: Globally unique multi-root catalog disambiguation.
// Reserves every non-colliding raw ID upfront so prefixing a colliding root entry (e.g. `local/m.gguf` + `mirror/m.gguf`)
// NEVER collides with an existing subdir ID in another root (e.g. `mirror/local/m.gguf` -> `local/m`)!
std::vector<DiscoveredServeBundle> scan_serve_models_dirs(const std::vector<std::filesystem::path>& dirs,
                                                          bool no_drafter,
                                                          bool no_vision) {
  auto items = scan_serve_models_dirs_unified(dirs, no_drafter, no_vision);
  std::vector<DiscoveredServeBundle> out;
  out.reserve(items.size());
  for (auto& it : items) out.push_back(std::move(it.bundle));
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

  const auto bundles = scan_serve_models_dirs(roots, false, false);
  std::vector<CachedServeModelInfo> out;
  out.reserve(bundles.size());
  for (const auto& b : bundles) {
    CachedServeModelInfo info;
    info.id = b.model_id;
    info.entry_path = b.model_path;
    info.bundle = b;
    info.modified_unix = file_mtime_unix(b.model_path);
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
                               const std::vector<std::filesystem::path>& extra_dirs) {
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

  // P0-1 & P0-2: Resolve strictly against ONE unified catalog (`final_id`, `model_path`, `is_cache`) produced by
  // `scan_serve_models_dirs_unified()` — identical to `vx list`! Never drop cache entries and rescan cache separately!
  std::vector<fs::path> scan_roots;
  scan_roots.push_back(root);
  for (const auto& ed : extra_dirs) {
    if (!ed.empty()) scan_roots.push_back(ed);
  }
  std::vector<RejectedSplitGroup> rejected_splits;
  std::vector<RejectedDs41Dir> rejected_ds41;
  const auto unified = scan_serve_models_dirs_unified(
      scan_roots, false, false, &root, &rejected_splits, &rejected_ds41);
  const std::string cache_root_label = compute_root_label(root, 1);
  // R4 P0-2, R7 P0-4 & R8 P0-5: Register BOTH canonical AND lexical/configured basenames for EVERY root
  // (so `--models-dir .` inside `mirror/` protects `"mirror"`, AND symlinked `./models -> ./weights` protects
  // BOTH `"models"` AND `"weights"`!) and always keep default `"models"` protected when implicit.
  std::set<std::string> root_labels_ci;
  auto record_root_label = [&](const fs::path& p, size_t idx_1based) {
    const std::string canon_lbl = compute_root_label(p, idx_1based);
    if (!canon_lbl.empty()) root_labels_ci.insert(to_lower_ascii(canon_lbl));
    const fs::path lex_clean = strip_trailing_separators(p);
    const std::string lex_lbl = vx::platform::path_to_utf8(lex_clean.filename());
    if (!lex_lbl.empty() && lex_lbl != "." && lex_lbl != "..") {
      root_labels_ci.insert(to_lower_ascii(lex_lbl));
    }
    std::error_code aec;
    const fs::path abs_lex = strip_trailing_separators(fs::absolute(p, aec).lexically_normal());
    if (!aec) {
      const std::string abs_lbl = vx::platform::path_to_utf8(abs_lex.filename());
      if (!abs_lbl.empty() && abs_lbl != "." && abs_lbl != "..") {
        root_labels_ci.insert(to_lower_ascii(abs_lbl));
      }
    }
  };
  // R9 P0-9: Also register the un-canonicalized `--cache-dir` (`raw_root`) so when `--cache-dir local` is a
  // symlink/junction to `weights`, BOTH `"local"` and `"weights"` stay in `root_labels_ci`!
  record_root_label(raw_root, 1);
  for (size_t ri = 0; ri < scan_roots.size(); ++ri) {
    record_root_label(scan_roots[ri], ri + 1);
  }
  // R5 P0-3 & R8 P0-5: Preserve the default implicit `./models` search root label even when `./models` is absent/unmounted!
  if (extra_dirs.empty()) {
    root_labels_ci.insert("models");
  }
  auto has_root_label_prefix = [&](const std::string& s_low) -> bool {
    const size_t sl = s_low.find('/');
    if (sl == std::string::npos || sl == 0) return false;
    std::string head = s_low.substr(0, sl);
    if (const size_t hash = head.find('#'); hash != std::string::npos) head.resize(hash);
    return root_labels_ci.count(head) > 0;
  };
  const bool query_has_root_prefix = has_root_label_prefix(q_low);

  // Pass 1: Finalize ALL listed final IDs (cache + external), external raw IDs, and global filename/dir stem counts
  // so NO cache alias can shadow any exact listed ID or external model.
  std::set<std::string> all_display_ids_exact;
  std::set<std::string> all_display_ids_ci;
  std::unordered_map<std::string, int> single_filename_counts_exact;
  std::unordered_map<std::string, int> single_filename_counts_ci;
  std::map<std::pair<std::string, std::string>, int> dir_stem_counts;
  for (const auto& u : unified) {
    const auto& b = u.bundle;
    all_display_ids_exact.insert(b.model_id);
    all_display_ids_ci.insert(to_lower_ascii(b.model_id));
    if (b.shard_count == 1 && !b.is_ds41_dir) {
      const std::string fn = vx::platform::path_to_utf8(b.model_path.filename());
      single_filename_counts_exact[fn]++;
      single_filename_counts_ci[to_lower_ascii(fn)]++;
    }
    if (u.is_cache) {
      dir_stem_counts[{b.source_dir, b.display_name}]++;
    }
  }

  std::vector<const UnifiedScannedBundle*> final_exact_matches;
  std::vector<const UnifiedScannedBundle*> alias_exact_matches;
  std::vector<const UnifiedScannedBundle*> combined_ci_matches;
  const UnifiedScannedBundle* external_ci_or_raw_match = nullptr;
  bool has_repo_conflict_model = false;

  for (const auto& u : unified) {
    const auto& b = u.bundle;
    if (b.model_id == q) final_exact_matches.push_back(&u);

    if (!u.is_cache) {
      if (!external_ci_or_raw_match &&
          (to_lower_ascii(b.model_id) == q_low || u.raw_model_id == q || to_lower_ascii(u.raw_model_id) == q_low)) {
        external_ci_or_raw_match = &u;
      }
      if (!has_repo_conflict_model &&
          (b.model_id == q || to_lower_ascii(b.model_id) == q_low ||
           u.raw_model_id == q || to_lower_ascii(u.raw_model_id) == q_low)) {
        has_repo_conflict_model = true;
      }
      continue;
    }

    const fs::path sd = vx::platform::utf8_path(b.source_dir);
    const std::string rel_dir = b.is_ds41_dir ? rel_dir_from_canonical_root(b.model_path, root)
                                              : rel_dir_from_canonical_root(sd, root);
    const bool in_subdir = !rel_dir.empty();
    const std::string shard1_stem = b.is_ds41_dir ? b.display_name : vx::platform::path_to_utf8(b.model_path.stem());
    const std::string raw_filename = b.is_ds41_dir ? b.display_name : vx::platform::path_to_utf8(b.model_path.filename());
    const bool stem_unique_in_dir = (dir_stem_counts[{b.source_dir, b.display_name}] == 1);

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
      // R6 P0-5: Never register root-label-prefixed aliases (single OR split!) for nested subdirectories whose
      // leading component matches any configured/default root label (e.g. `models/...`), so an unmounted external
      // root ID like `models/m.gguf` or `models/m` NEVER hijacks `cache/models/m.gguf` or split shards!
      const bool rel_dir_is_root_label = has_root_label_prefix(to_lower_ascii(rel_dir) + "/x");
      if (!rel_dir_is_root_label) {
        add_alias(rel_dir + "/" + shard1_stem, true, true);
        if (stem_unique_in_dir) {
          add_alias(rel_dir + "/" + b.display_name, true, true);
        }
        if (b.shard_count == 1) {
          add_exact_only_alias(rel_dir + "/" + raw_filename);
        }
      }
      // Bare short stem for subdirectory models (P0-2): allowed ONLY if it does not shadow an exact
      // listed model_id (cache or external), rejected DS41/split ID, AND resolves uniquely across all models.
      add_alias(shard1_stem, true, true);
      if (b.shard_count == 1) {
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
      alias_exact_matches.push_back(&u);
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
    if (hit_ci) combined_ci_matches.push_back(&u);

    // Unified root/subdir repo-conflict protection so bare `org__demo` or `org/m` NEVER wipes a repo directory
    // when ANY colliding model exists!
    if (!has_repo_conflict_model) {
      if (exact_aliases.count(q) > 0 || exact_only_aliases.count(q) > 0 || ci_aliases.count(q_low) > 0) {
        has_repo_conflict_model = true;
      } else {
        std::set<std::string> conflict_ids;
        conflict_ids.insert(b.model_id);
        conflict_ids.insert(u.raw_model_id);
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

  // Tier 1: Exact `final_id` match directly against the unified catalog (cache + external).
  const DiscoveredServeBundle* target = nullptr;
  if (final_exact_matches.size() == 1) {
    if (!final_exact_matches[0]->is_cache) {
      err_out = "model '" + std::string(query) + "' matches a non-cache model ('" +
                vx::platform::path_to_utf8(final_exact_matches[0]->bundle.model_path) +
                "') visible to `vx list`; refusing ambiguous cache deletion — pass the exact cache model ID or remove the external file manually";
      return false;
    }
    const DiscoveredServeBundle* matched = &final_exact_matches[0]->bundle;
    // R6 P1-2: Even when a DS41 dir is servable via `core.vxds`, refuse deletion if co-located raw SafeTensors/config are damaged/incomplete!
    if (matched->is_ds41_dir) {
      const fs::path matched_dir = strip_trailing_separators(matched->model_path);
      for (const auto& rd : rejected_ds41) {
        if (strip_trailing_separators(rd.dir) == matched_dir) {
          const std::string rdir = rel_dir_from_canonical_root(rd.dir, root);
          err_out = "refusing to delete DS41 bundle '" + std::string(query) +
                    "': damaged or incomplete raw safetensors/config in directory '" +
                    (rdir.empty() ? rd.base_name : rdir) + "'";
          return false;
        }
      }
    }
    target = matched;
  } else if (final_exact_matches.size() > 1) {
    err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
              std::to_string(final_exact_matches.size()) +
              " models; use the exact listed ID or 'hf:org/repo'";
    return false;
  }

  // Tier 2 (P0-1, P0-3 & R8 P0-4): Check rejected/damaged DS41 directories and rejected duplicate/incomplete split GGUFs
  // across ALL search roots (cache, nested --models-dir, AND external --models-dir) STRICTLY BEFORE alias fallback!
  if (target == nullptr) {
    for (const auto& rd : rejected_ds41) {
      const std::string rdir_cache = rel_dir_from_canonical_root(rd.dir, root);
      const std::string rdir_disc = !rd.discovery_root.empty()
                                        ? rel_dir_from_canonical_root(rd.dir, rd.discovery_root)
                                        : std::string{};
      std::vector<std::string> names;
      auto push_unique = [&](const std::string& s) {
        if (!s.empty()) names.push_back(s);
      };
      push_unique(rdir_cache);
      push_unique(rdir_disc);
      push_unique(rd.base_name);
      if (!cache_root_label.empty()) {
        if (!rdir_cache.empty()) push_unique(cache_root_label + "/" + rdir_cache);
        if (!rd.base_name.empty()) push_unique(cache_root_label + "/" + rd.base_name);
      }
      if (!rd.discovery_root_label.empty()) {
        if (!rdir_disc.empty()) push_unique(rd.discovery_root_label + "/" + rdir_disc);
        if (!rd.base_name.empty()) push_unique(rd.discovery_root_label + "/" + rd.base_name);
      }
      for (const auto& nm : names) {
        if (nm == q || to_lower_ascii(nm) == q_low) {
          const std::string shown = !rdir_disc.empty() ? rdir_disc : (!rdir_cache.empty() ? rdir_cache : rd.base_name);
          err_out = "refusing to delete DS41 bundle '" + std::string(query) +
                    "': damaged or incomplete DS41 files/model.safetensors.index.json/config in directory '" + shown + "'";
          return false;
        }
      }
    }
    for (const auto& rs : rejected_splits) {
      const std::string rdir_cache = rel_dir_from_canonical_root(rs.dir, root);
      const std::string rdir_disc = !rs.discovery_root.empty()
                                        ? rel_dir_from_canonical_root(rs.dir, rs.discovery_root)
                                        : std::string{};
      const std::string s1 = format_shard1_stem(rs.base_stem, rs.shard_total, rs.idx_width, rs.cnt_width);
      std::vector<std::string> names = {s1, rs.base_stem};
      auto add_dir_variants = [&](const std::string& rdir, const std::string& rlbl) {
        if (!rdir.empty()) {
          names.push_back(rdir + "/" + s1);
          names.push_back(rdir + "/" + rs.base_stem);
        }
        if (!rlbl.empty()) {
          names.push_back(rlbl + "/" + (rdir.empty() ? s1 : (rdir + "/" + s1)));
          names.push_back(rlbl + "/" + (rdir.empty() ? rs.base_stem : (rdir + "/" + rs.base_stem)));
        }
      };
      add_dir_variants(rdir_cache, cache_root_label);
      add_dir_variants(rdir_disc, rs.discovery_root_label);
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
  }

  // Tier 3 (P0-2): Refuse if query collides with a non-cache external model's final ID (CI) or pre-disambiguation raw ID
  // before attempting cache alias fallback!
  if (target == nullptr && external_ci_or_raw_match != nullptr) {
    err_out = "model '" + std::string(query) + "' matches a non-cache model ('" +
              vx::platform::path_to_utf8(external_ci_or_raw_match->bundle.model_path) +
              "') visible to `vx list`; refusing ambiguous cache deletion — pass the exact cache model ID or remove the external file manually";
    return false;
  }

  // Tier 4 & Tier 5: Alias exact match -> case-insensitive match (only when NO exact `final_id` matched).
  // R6 P0-5: Unconditionally reject root-label-prefixed queries (single AND split!) that did not match an exact
  // `final_id` in Tier 1, so unmounted external IDs like `models/m.gguf` or `models/m` NEVER fall back to cache aliases!
  if (target == nullptr && query_has_root_prefix) {
    err_out = "no cached model matched '" + std::string(query) +
              "'; pass the exact listed ID from `vx list`";
    return false;
  }
  if (target == nullptr) {
    if (alias_exact_matches.size() == 1) {
      const UnifiedScannedBundle* cand = alias_exact_matches[0];
      if (q.find('/') == std::string::npos) {
        // BX P0-1: Check physical stem / display_name across ALL unified bundles (including root duplicate-ext singles
        // like `m.gguf` + `m.fitq`, split short stems, and external entries) so `vx rm m` NEVER deletes `org/m.gguf`
        // when another model shares stem `m`!
        size_t stem_conflicts = 0;
        for (const auto& other : unified) {
          if (&other == cand) continue;
          const std::string ostem = other.bundle.is_ds41_dir ? other.bundle.display_name
                                                             : vx::platform::path_to_utf8(other.bundle.model_path.stem());
          if (other.bundle.display_name == q || ostem == q) {
            ++stem_conflicts;
          }
        }
        if (stem_conflicts > 0) {
          err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
                    std::to_string(stem_conflicts + 1) +
                    " models; use the exact listed ID or 'hf:org/repo'";
          return false;
        }
      }
      target = &cand->bundle;
    } else if (alias_exact_matches.size() > 1) {
      err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
                std::to_string(alias_exact_matches.size()) +
                " cached models; use the exact listed ID or 'hf:org/repo'";
      return false;
    } else if (combined_ci_matches.size() == 1) {
      const UnifiedScannedBundle* cand = combined_ci_matches[0];
      size_t ci_conflicts = 0;
      for (const auto& other : unified) {
        if (&other == cand) continue;
        const fs::path osd = vx::platform::utf8_path(other.bundle.source_dir);
        const std::string odir = (!other.is_cache || other.bundle.is_ds41_dir)
                                     ? std::string{}
                                     : rel_dir_from_canonical_root(osd, root);
        const std::string ofn = other.bundle.is_ds41_dir ? other.bundle.display_name
                                                         : vx::platform::path_to_utf8(other.bundle.model_path.filename());
        bool collides = (to_lower_ascii(other.bundle.model_id) == q_low) ||
                        (to_lower_ascii(other.raw_model_id) == q_low) ||
                        (to_lower_ascii(other.bundle.display_name) == q_low) ||
                        (to_lower_ascii(ofn) == q_low);
        if (!collides && !odir.empty()) {
          collides = (to_lower_ascii(odir + "/" + other.bundle.display_name) == q_low) ||
                     (to_lower_ascii(odir + "/" + ofn) == q_low);
        }
        if (collides) ++ci_conflicts;
      }
      if (ci_conflicts > 0) {
        err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
                  std::to_string(ci_conflicts + 1) +
                  " models with different casing; specify exact case or 'hf:org/repo'";
        return false;
      }
      target = &cand->bundle;
    } else if (combined_ci_matches.size() > 1) {
      err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
                std::to_string(combined_ci_matches.size()) +
                " cached models with different casing; specify exact case or 'hf:org/repo'";
      return false;
    }
  }

  if (target != nullptr) {
    if (!is_safe_delete_target_under_root(target->model_path, root, /*forbid_target_reparse=*/true)) {
      err_out = "refusing to delete path or symlink/junction outside cache directory";
      return false;
    }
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
    auto prune_empty_ancestors = [&](fs::path cur_dir) {
      while (!cur_dir.empty() && is_safe_delete_target_under_root(cur_dir, root, /*forbid_target_reparse=*/true)) {
        std::error_code eec;
        if (!fs::is_empty(cur_dir, eec) || eec) break;
        if (!fs::remove(cur_dir, eec) || eec) break;
        cur_dir = strip_trailing_separators(cur_dir.parent_path());
      }
    };

    // P0-1 & R7 P0-5: For DS41 bundle directories, NEVER call `fs::remove_all()`, AND always re-validate the
    // target directory directly before deleting so damaged raw safetensors/config discovered via ANY root are refused!
    if (target->is_ds41_dir) {
      std::vector<fs::path> recheck_files;
      uint64_t recheck_bytes = 0;
      bool target_damaged = false;
      (void)collect_ds41_bundle_files(target->model_path, recheck_files, recheck_bytes, &target_damaged, nullptr);
      if (target_damaged) {
        err_out = "refusing to delete DS41 bundle '" + target->model_id +
                  "': damaged or incomplete raw safetensors/config in directory";
        return false;
      }
      auto sorted_paths = [](std::vector<fs::path> v) {
        std::sort(v.begin(), v.end());
        return v;
      };
      if (recheck_files.empty() || sorted_paths(recheck_files) != sorted_paths(target->shard_paths)) {
        err_out = "refusing to delete DS41 bundle '" + target->model_id +
                  "': bundle file set changed during verification";
        return false;
      }
      if (target->shard_paths.empty()) {
        err_out = "refusing to remove DS41 bundle '" + target->model_id + "': no owned bundle files identified";
        return false;
      }
      for (const auto& fpath : target->shard_paths) {
        if (!is_safe_delete_target_under_root(fpath, root, /*forbid_target_reparse=*/true)) {
          err_out = "refusing to delete DS41 bundle file or symlink/junction outside cache directory";
          return false;
        }
      }
      std::vector<std::string> failed_files;
      for (const auto& fpath : target->shard_paths) {
        std::error_code rec;
        const bool ok = fs::remove(fpath, rec);
        if (rec || !ok) {
          failed_files.push_back(vx::platform::path_to_utf8(fpath) + (rec ? (" (" + rec.message() + ")") : ""));
        } else {
          remove_sidecars(fpath);
        }
      }
      if (!failed_files.empty()) {
        std::string joined;
        for (size_t i = 0; i < failed_files.size(); ++i) {
          if (i > 0) joined += ", ";
          joined += failed_files[i];
        }
        err_out = "failed to remove all files for DS41 bundle '" + target->model_id + "': " + joined;
        return false;
      }
      prune_empty_ancestors(target->model_path);
      removed_id_out = target->model_id;
      return true;
    }

    const fs::path sd = strip_trailing_separators(vx::platform::utf8_path(target->source_dir));
    const std::string main_fn = vx::platform::path_to_utf8(target->model_path.filename());
    const SplitShardInfo target_si = parse_split_gguf_name(main_fn);

    if (target_si.is_split) {
      // P0-3: Verify exact 1-per-index shard list AND require EVERY shard to delete cleanly (fail on partial delete!).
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
      std::vector<std::string> failed_shards;
      for (const auto& spath : target->shard_paths) {
        std::error_code rec;
        const bool ok = fs::remove(spath, rec);
        if (rec || !ok) {
          failed_shards.push_back(vx::platform::path_to_utf8(spath) + (rec ? (" (" + rec.message() + ")") : " (missing)"));
        } else {
          remove_sidecars(spath);
        }
      }
      if (!failed_shards.empty()) {
        std::string joined;
        for (size_t i = 0; i < failed_shards.size(); ++i) {
          if (i > 0) joined += ", ";
          joined += failed_shards[i];
        }
        err_out = "partial split GGUF deletion failed for '" + target->model_id + "': could not remove " + joined;
        return false;
      }
      prune_empty_ancestors(sd);
      removed_id_out = target->model_id;
      return true;
    }

    std::error_code rec;
    const bool removed_ok = fs::remove(target->model_path, rec) && !rec;
    if (!removed_ok) {
      err_out = "failed removing '" + vx::platform::path_to_utf8(target->model_path) + "'" +
                (rec ? (": " + rec.message()) : "");
      return false;
    }
    remove_sidecars(target->model_path);
    prune_empty_ancestors(sd);
    removed_id_out = target->model_id;
    return true;
  }

  // P0-1: Reserve recursive whole-directory removal strictly for explicit `hf:org/repo` queries!
  if (has_repo_candidate) {
    err_out = "'" + std::string(query) +
              "' matches a cached repository directory; use explicit 'hf:org/repo' to delete an entire repository directory";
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
            // AX P1-13: `models_dir` arrays join with `\n` matching repeated `--models-dir` CLI options!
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

  std::istringstream lines(raw);
  std::string line;
  int line_no = 0;
  auto strip_toml_comment = [](std::string s) -> std::string {
    if (!s.empty() && s.back() == '\r') s.pop_back();
    bool in_sq = false, in_dq = false, esc = false;
    for (size_t i = 0; i < s.size(); ++i) {
      const char c = s[i];
      if (esc) { esc = false; continue; }
      if (in_dq && c == '\\') { esc = true; continue; }
      if (!in_sq && c == '"') { in_dq = !in_dq; continue; }
      if (!in_dq && c == '\'') { in_sq = !in_sq; continue; }
      if (!in_sq && !in_dq && c == '#') {
        s.resize(i);
        break;
      }
    }
    return s;
  };
  auto array_brackets_balanced = [](std::string_view sv) -> bool {
    bool in_sq = false, in_dq = false, esc = false;
    int depth = 0;
    for (size_t i = 0; i < sv.size(); ++i) {
      const char c = sv[i];
      if (esc) { esc = false; continue; }
      if (in_dq && c == '\\') { esc = true; continue; }
      if (!in_sq && c == '"') { in_dq = !in_dq; continue; }
      if (!in_dq && c == '\'') { in_sq = !in_sq; continue; }
      if (!in_sq && !in_dq) {
        if (c == '[') ++depth;
        else if (c == ']') {
          --depth;
          if (depth <= 0) return true;
        }
      }
    }
    return false;
  };
  while (std::getline(lines, line)) {
    ++line_no;
    line = strip_toml_comment(std::move(line));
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
    // P1-6: Support multi-line TOML arrays (`models_dir = [\n  "A",\n  "B",\n]`).
    if (!val.empty() && val.front() == '[' && !array_brackets_balanced(val)) {
      const int start_line = line_no;
      std::string next_line;
      while (!array_brackets_balanced(val) && std::getline(lines, next_line)) {
        ++line_no;
        const std::string nt = trim_ws(strip_toml_comment(std::move(next_line)));
        if (!nt.empty()) {
          val.push_back(' ');
          val += nt;
        }
      }
      val = trim_ws(val);
      if (!array_brackets_balanced(val) || val.back() != ']') {
        err_out = "TOML syntax error at line " + std::to_string(start_line) + ": unterminated array";
        return false;
      }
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
      size_t p = 0;
      while (p < inner.size()) {
        // Respect quotes when splitting TOML array items so paths containing commas don't split!
        bool aq_s = false, aq_d = false, a_esc = false;
        size_t q = std::string::npos;
        for (size_t i = p; i < inner.size(); ++i) {
          const char ch = inner[i];
          if (a_esc) { a_esc = false; continue; }
          if (aq_d && ch == '\\') { a_esc = true; continue; }
          if (!aq_s && ch == '"') { aq_d = !aq_d; continue; }
          if (!aq_d && ch == '\'') { aq_s = !aq_s; continue; }
          if (!aq_s && !aq_d && ch == ',') { q = i; break; }
        }
        std::string_view tok = (q == std::string::npos) ? std::string_view(inner).substr(p)
                                                        : std::string_view(inner).substr(p, q - p);
        std::string uq = unquote(tok);
        if (!uq.empty()) {
          if (!joined.empty()) joined.push_back(sep);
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
