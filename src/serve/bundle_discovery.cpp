#include "serve/bundle_discovery.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>

#include <nlohmann/json.hpp>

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

struct SplitShardInfo {
  bool is_split = false;
  std::string prefix;
  int shard_idx = 1;
  int shard_total = 1;
};

SplitShardInfo parse_split_gguf_name(std::string_view fname) {
  SplitShardInfo info;
  static const std::regex kSplitRe(R"(^(.+)-([0-9]{5})-of-([0-9]{5})\.gguf$)", std::regex::icase);
  std::cmatch m;
  if (std::regex_match(fname.data(), fname.data() + fname.size(), m, kSplitRe)) {
    info.is_split = true;
    info.prefix = m[1].str();
    info.shard_idx = std::atoi(m[2].str().c_str());
    info.shard_total = std::atoi(m[3].str().c_str());
  }
  return info;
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
  return lo.find("dflash") != std::string::npos || lo.find("drafter") != std::string::npos ||
         lo.find("-draft") != std::string::npos || lo.find("_draft") != std::string::npos ||
         lo.find("mtp") != std::string::npos;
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
    // Only treat as DS41 if config.json mentions deepseek_v41 or ds41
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
  const std::string up = [&]() {
    std::string s(stem);
    for (char& c : s) {
      if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    }
    return s;
  }();
  for (const char* tag : kKnown) {
    if (up.find(tag) != std::string::npos) return tag;
  }
  return {};
}

std::string derive_model_id(const fs::path& model_path, bool is_split, std::string_view split_prefix) {
  if (is_split && !split_prefix.empty()) return std::string(split_prefix);
  std::string stem = vx::platform::path_to_utf8(model_path.stem());
  if (stem.empty()) stem = vx::platform::path_to_utf8(model_path.filename());
  return stem;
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

uint64_t compute_split_total_bytes(const fs::path& dir, std::string_view prefix, int& shard_count_out) {
  std::error_code ec;
  uint64_t sum = 0;
  int cnt = 0;
  for (const auto& e : fs::directory_iterator(dir, ec)) {
    if (!e.is_regular_file(ec)) continue;
    const auto sp = parse_split_gguf_name(vx::platform::path_to_utf8(e.path().filename()));
    if (sp.is_split && to_lower_ascii(sp.prefix) == to_lower_ascii(prefix)) {
      const auto sz = fs::file_size(e.path(), ec);
      if (!ec) sum += sz;
      ++cnt;
    }
  }
  shard_count_out = std::max(1, cnt);
  return sum;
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
    out.model_path = input;
    out.is_fitq = ends_with_ci(fname, ".fitq");
    const bool is_vxds = ends_with_ci(fname, ".vxds");
    const auto sp = parse_split_gguf_name(fname);
    if (sp.is_split) {
      // Normalize shard >1 back to shard 00001 if present in the same directory
      char s1[64];
      std::snprintf(s1, sizeof(s1), "-00001-of-%05d.gguf", sp.shard_total);
      const fs::path cand1 = input.parent_path() / vx::platform::utf8_path(sp.prefix + s1);
      if (fs::is_regular_file(cand1, ec)) out.model_path = cand1;
      out.total_bytes = compute_split_total_bytes(input.parent_path(), sp.prefix, out.shard_count);
      out.model_id = derive_model_id(out.model_path, true, sp.prefix);
    } else {
      const auto sz = fs::file_size(input, ec);
      out.total_bytes = ec ? 0ull : sz;
      out.shard_count = 1;
      out.model_id = derive_model_id(input, false, {});
    }
    out.quant_tag = infer_quant_tag(out.model_id);
    if (out.is_fitq && out.quant_tag.empty()) out.quant_tag = "FITQ";
    if (is_vxds && out.quant_tag.empty()) out.quant_tag = "DS41";
    if (!is_vxds) {
      attach_siblings(input.parent_path(), out.model_path, no_drafter, no_vision, out);
    }
    return out;
  }

  if (!fs::is_directory(input, ec)) return out;

  // Prefer .gguf / .fitq primary model inside directory
  struct Candidate {
    fs::path path;
    uint64_t total_bytes = 0;
    int shards = 1;
    bool is_fitq = false;
    bool is_split = false;
    std::string split_prefix;
  };
  std::vector<Candidate> cands;
  std::set<std::string> seen_splits;

  for (const auto& e : fs::directory_iterator(input, ec)) {
    if (!e.is_regular_file(ec)) continue;
    const std::string fname = vx::platform::path_to_utf8(e.path().filename());
    if (is_vision_filename(fname) || is_drafter_filename(fname)) continue;
    if (ends_with_ci(fname, ".fitq")) {
      const auto sz = fs::file_size(e.path(), ec);
      cands.push_back(Candidate{e.path(), ec ? 0ull : sz, 1, true, false, {}});
    } else if (ends_with_ci(fname, ".gguf")) {
      const auto sp = parse_split_gguf_name(fname);
      if (sp.is_split) {
        const std::string key = to_lower_ascii(sp.prefix);
        if (!seen_splits.insert(key).second) continue;
        char s1[64];
        std::snprintf(s1, sizeof(s1), "-00001-of-%05d.gguf", sp.shard_total);
        fs::path shard1 = input / vx::platform::utf8_path(sp.prefix + s1);
        if (!fs::is_regular_file(shard1, ec)) shard1 = e.path();
        int sc = 1;
        const uint64_t tot = compute_split_total_bytes(input, sp.prefix, sc);
        cands.push_back(Candidate{shard1, tot, sc, false, true, sp.prefix});
      } else {
        const auto sz = fs::file_size(e.path(), ec);
        cands.push_back(Candidate{e.path(), ec ? 0ull : sz, 1, false, false, {}});
      }
    }
  }

  if (!cands.empty()) {
    // Pick the largest main model bundle (tie-break deterministically by path)
    std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
      if (a.total_bytes != b.total_bytes) return a.total_bytes > b.total_bytes;
      return a.path < b.path;
    });
    const auto& best = cands.front();
    out.model_path = best.path;
    out.total_bytes = best.total_bytes;
    out.shard_count = best.shards;
    out.is_fitq = best.is_fitq;
    out.model_id = derive_model_id(best.path, best.is_split, best.split_prefix);
    out.quant_tag = infer_quant_tag(out.model_id);
    if (out.is_fitq && out.quant_tag.empty()) out.quant_tag = "FITQ";
    attach_siblings(input, out.model_path, no_drafter, no_vision, out);
    return out;
  }

  if (is_ds41_bundle_dir(input)) {
    out.model_path = input;
    out.is_ds41_dir = true;
    out.model_id = vx::platform::path_to_utf8(input.filename());
    out.quant_tag = "DS41";
    uint64_t sum = 0;
    for (const auto& e : fs::directory_iterator(input, ec)) {
      if (e.is_regular_file(ec)) {
        const auto sz = fs::file_size(e.path(), ec);
        if (!ec) sum += sz;
      }
    }
    out.total_bytes = sum;
    return out;
  }

  return out;
}

std::vector<DiscoveredServeBundle> scan_serve_models_dir(const std::filesystem::path& dir,
                                                         bool no_drafter,
                                                         bool no_vision) {
  std::vector<DiscoveredServeBundle> out;
  std::error_code ec;
  if (dir.empty() || !fs::is_directory(dir, ec)) return out;

  std::set<std::string> seen_paths;
  std::set<std::string> seen_ids;
  auto push_unique = [&](DiscoveredServeBundle b) {
    if (b.model_path.empty()) return;
    std::error_code cec;
    const fs::path canon = fs::weakly_canonical(b.model_path, cec);
    const std::string key = to_lower_ascii(vx::platform::path_to_utf8(cec ? b.model_path : canon));
    if (!seen_paths.insert(key).second) return;
    std::string id = b.model_id;
    int suffix = 2;
    while (seen_ids.count(id)) {
      id = b.model_id + "-" + std::to_string(suffix++);
    }
    b.model_id = id;
    seen_ids.insert(id);
    out.push_back(std::move(b));
  };

  std::vector<fs::path> level1;
  for (const auto& e : fs::directory_iterator(dir, ec)) level1.push_back(e.path());
  std::sort(level1.begin(), level1.end());

  // 1) Direct model files in `dir`
  for (const auto& p : level1) {
    if (!fs::is_regular_file(p, ec)) continue;
    const std::string fname = vx::platform::path_to_utf8(p.filename());
    if (is_vision_filename(fname) || is_drafter_filename(fname)) continue;
    if (!ends_with_ci(fname, ".gguf") && !ends_with_ci(fname, ".fitq") && !ends_with_ci(fname, ".vxds")) continue;
    push_unique(discover_serve_bundle(p, no_drafter, no_vision));
  }

  // 2) Subdirectories (depth 1 and depth 2)
  for (const auto& sub : level1) {
    if (!fs::is_directory(sub, ec)) continue;
    if (is_hf_dflash_dir(sub)) continue;
    auto b1 = discover_serve_bundle(sub, no_drafter, no_vision);
    if (!b1.model_path.empty()) {
      push_unique(std::move(b1));
      continue;
    }
    std::vector<fs::path> level2;
    for (const auto& e2 : fs::directory_iterator(sub, ec)) {
      if (e2.is_directory(ec)) level2.push_back(e2.path());
    }
    std::sort(level2.begin(), level2.end());
    for (const auto& sub2 : level2) {
      if (is_hf_dflash_dir(sub2)) continue;
      auto b2 = discover_serve_bundle(sub2, no_drafter, no_vision);
      if (!b2.model_path.empty()) push_unique(std::move(b2));
    }
  }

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

  std::vector<CachedServeModelInfo> out;
  std::set<std::string> seen_canon;
  std::error_code ec;

  for (const auto& root : roots) {
    if (!fs::is_directory(root, ec)) continue;
    const auto bundles = scan_serve_models_dir(root, false, false);
    for (const auto& b : bundles) {
      std::error_code cec;
      const fs::path canon = fs::weakly_canonical(b.model_path, cec);
      const std::string ckey = to_lower_ascii(vx::platform::path_to_utf8(cec ? b.model_path : canon));
      if (!seen_canon.insert(ckey).second) continue;

      // Determine top-level entry directly under `root` for safe removal
      fs::path entry = b.model_path;
      const fs::path rel = fs::relative(b.model_path, root, cec);
      if (!cec && !rel.empty()) {
        auto it = rel.begin();
        if (it != rel.end() && *it != "..") {
          entry = root / *it;
        }
      }
      CachedServeModelInfo info;
      info.id = b.model_id;
      info.entry_path = entry;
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
  const std::string q = trim_ws(query);
  if (q.empty()) {
    err_out = "model name is required";
    return false;
  }
  const fs::path root = default_vx_cache_dir(cache_dir_override);
  std::error_code ec;
  if (!fs::is_directory(root, ec)) {
    err_out = "cache directory does not exist: " + vx::platform::path_to_utf8(root);
    return false;
  }

  const auto items = list_cached_serve_models({}, root);
  if (items.empty()) {
    err_out = "no cached models found in " + vx::platform::path_to_utf8(root);
    return false;
  }

  const std::string q_lo = to_lower_ascii(q);
  std::vector<const CachedServeModelInfo*> exact;
  std::vector<const CachedServeModelInfo*> substr;
  for (const auto& it : items) {
    const std::string id_lo = to_lower_ascii(it.id);
    const std::string dir_lo = to_lower_ascii(vx::platform::path_to_utf8(it.entry_path.filename()));
    if (id_lo == q_lo || dir_lo == q_lo) {
      exact.push_back(&it);
    } else if (id_lo.find(q_lo) != std::string::npos || dir_lo.find(q_lo) != std::string::npos) {
      substr.push_back(&it);
    }
  }

  const CachedServeModelInfo* target = nullptr;
  if (exact.size() == 1) {
    target = exact[0];
  } else if (exact.size() > 1) {
    err_out = "ambiguous exact match for '" + q + "'";
    return false;
  } else if (substr.size() == 1) {
    target = substr[0];
  } else if (substr.size() > 1) {
    err_out = "ambiguous match for '" + q + "' (matches multiple cached models; pass full ID from `vx list`)";
    return false;
  } else {
    err_out = "no cached model matched '" + q + "'";
    return false;
  }

  // Strict containment verification: entry_path must live strictly inside cache root
  const fs::path canon_root = fs::weakly_canonical(root, ec);
  if (ec) {
    err_out = "failed to resolve cache directory";
    return false;
  }
  const fs::path canon_target = fs::weakly_canonical(target->entry_path, ec);
  if (ec || canon_target == canon_root) {
    err_out = "refusing to delete cache root or unresolved path";
    return false;
  }
  const fs::path rel = fs::relative(canon_target, canon_root, ec);
  if (ec || rel.empty() || *rel.begin() == "..") {
    err_out = "refusing to delete path outside cache directory";
    return false;
  }

  fs::remove_all(canon_target, ec);
  if (ec) {
    err_out = "failed to remove '" + vx::platform::path_to_utf8(canon_target) + "': " + ec.message();
    return false;
  }
  removed_id_out = target->id;
  return true;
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

  // Minimal TOML parser supporting sections (`[server]`), comments (`#`), quoted strings, numbers, bools, and flat arrays.
  std::istringstream lines(raw);
  std::string line;
  int line_no = 0;
  while (std::getline(lines, line)) {
    ++line_no;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    // Strip unquoted `#` comments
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
    if (t.front() == '[' && t.back() == ']') continue;  // Section header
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
  // Optimal String Alignment (Damerau-Levenshtein) so adjacent transpositions like `--prot` -> `--port` cost 1.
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
