#include "ds41/vxds_format.h"
#include "ds41/ds41_config.h"
#include "platform/platform.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>

#include <nlohmann/json.hpp>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace vx::ds41 {

namespace {

inline std::string path_u8(const std::filesystem::path& p) {
  return vx::platform::path_to_utf8(p);
}

inline std::filesystem::path utf8_p(std::string_view s) {
  return vx::platform::utf8_path(s);
}

inline std::optional<std::filesystem::path> env_path(const char* name) {
  if (!name || !*name) return std::nullopt;
#if defined(_WIN32)
  const int wlen = ::MultiByteToWideChar(CP_UTF8, 0, name, -1, nullptr, 0);
  if (wlen <= 1) return std::nullopt;
  std::wstring wname(static_cast<size_t>(wlen - 1), L'\0');
  ::MultiByteToWideChar(CP_UTF8, 0, name, -1, wname.data(), wlen);
  const DWORD need = ::GetEnvironmentVariableW(wname.c_str(), nullptr, 0);
  if (need <= 1) return std::nullopt;
  std::wstring wval(static_cast<size_t>(need), L'\0');
  const DWORD got = ::GetEnvironmentVariableW(wname.c_str(), wval.data(), need);
  if (got == 0 || got >= need) return std::nullopt;
  wval.resize(got);
  return std::filesystem::path(wval);
#else
  if (const char* ev = std::getenv(name); ev && *ev) {
    return std::filesystem::path(ev);
  }
  return std::nullopt;
#endif
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

bool ends_with(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool starts_with(const std::string& s, const std::string& pre) {
  return s.size() >= pre.size() && s.compare(0, pre.size(), pre) == 0;
}

std::string read_small_file_text(const std::filesystem::path& p, size_t max_bytes = (1ULL << 20)) {
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) return {};
  std::string out;
  ifs.seekg(0, std::ios::end);
  const auto sz = ifs.tellg();
  if (sz <= 0) return {};
  const size_t n = std::min<size_t>(static_cast<size_t>(sz), max_bytes);
  out.resize(n);
  ifs.seekg(0, std::ios::beg);
  ifs.read(out.data(), static_cast<std::streamsize>(n));
  out.resize(static_cast<size_t>(ifs.gcount()));
  return out;
}

std::filesystem::path find_bundled_asset_impl(const std::filesystem::path& model_dir,
                                              const char* env_name,
                                              const char* filename) {
  std::error_code ec;
  const std::filesystem::path fn_p = utf8_p(filename ? std::string_view(filename) : std::string_view{});
  if (env_name && *env_name) {
    if (const auto ep = env_path(env_name); ep.has_value()) {
      if (std::filesystem::is_regular_file(*ep, ec)) return *ep;
      if (std::filesystem::is_directory(*ep, ec)) {
        const auto cand = *ep / fn_p;
        if (std::filesystem::is_regular_file(cand, ec)) return cand;
      }
    }
  }
  if (!model_dir.empty()) {
    const auto p = model_dir / fn_p;
    if (std::filesystem::is_regular_file(p, ec)) return p;
  }
  if (const auto base = env_path("VX_ASSETS_DIR"); base.has_value()) {
    const auto p = std::filesystem::is_regular_file(*base, ec) ? *base : (*base / fn_p);
    if (std::filesystem::is_regular_file(p, ec)) return p;
  }
  {
    const auto p = std::filesystem::path("assets") / fn_p;
    if (std::filesystem::is_regular_file(p, ec)) return p;
  }
  std::filesystem::path exe_dir;
#if defined(__linux__)
  char exe_buf[4096] = {};
  const ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
  if (n > 0) {
    exe_buf[n] = '\0';
    exe_dir = std::filesystem::path(exe_buf).parent_path();
  }
#elif defined(_WIN32)
  std::wstring wbuf(MAX_PATH, L'\0');
  for (;;) {
    const DWORD n = ::GetModuleFileNameW(nullptr, wbuf.data(), static_cast<DWORD>(wbuf.size()));
    if (n == 0) break;
    if (n < wbuf.size() - 1) {
      wbuf.resize(n);
      exe_dir = std::filesystem::path(wbuf).parent_path();
      break;
    }
    wbuf.resize(wbuf.size() * 2);
  }
#endif
  if (!exe_dir.empty()) {
    std::filesystem::path dir = exe_dir;
    for (int up = 0; up < 4 && !dir.empty(); ++up) {
      for (const auto& cand : {
               dir / "assets" / filename,
               dir / "share" / "voltaxceed" / "assets" / filename,
               dir / "share" / "cudaxceed" / "assets" / filename}) {
        if (std::filesystem::is_regular_file(cand, ec)) return cand;
      }
      const auto parent = dir.parent_path();
      if (parent == dir) break;
      dir = parent;
    }
  }
  return {};
}

// Normalize a file or directory path to an absolute, non-empty directory path without trailing separator.
// Guarantees relative filenames like "model.gguf" and "./model.gguf" resolve to the exact same directory.
std::filesystem::path normalize_existing_dir(const std::filesystem::path& p) {
  std::error_code ec;
  std::filesystem::path d = std::filesystem::is_directory(p, ec) ? p : p.parent_path();
  if (d.empty()) d = ".";
  const auto abs_d = std::filesystem::absolute(d, ec);
  if (!ec && !abs_d.empty()) {
    d = abs_d.lexically_normal();
  } else {
    d = d.lexically_normal();
  }
  while (d.filename().empty() && d.has_parent_path() && d.parent_path() != d) {
    d = d.parent_path();
  }
  return d;
}

bool is_sidecar_gguf_filename(const std::string& fn_lower) {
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

bool parse_gguf_split_filename(const std::string& filename, GgufSplitName* out) {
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

bool gguf_stems_match(const GgufSplitName& a, const GgufSplitName& b) {
#if defined(_WIN32)
  return a.stem_lower == b.stem_lower;
#else
  return a.stem == b.stem;
#endif
}

std::string gguf_stem_key(const std::string& raw) {
#if defined(_WIN32)
  return to_lower_ascii(raw);
#else
  return raw;
#endif
}

struct GgufPeekMeta {
  bool valid_gguf = false;
  std::string arch;
  bool has_split_no = false;
  uint32_t split_no = 0;      // 0-based in GGUF standard
  bool has_split_count = false;
  uint32_t split_count = 0;   // total shard count
};

// Fast GGUF metadata peek without mapping the whole multi-GB file.
GgufPeekMeta peek_gguf_meta(const std::filesystem::path& p, bool scan_for_split) {
  GgufPeekMeta out{};
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) return out;
  char hdr[24];
  if (!ifs.read(hdr, 24)) return out;
  if (std::memcmp(hdr, "GGUF", 4) != 0) return out;
  uint32_t ver = 0;
  uint64_t n_kv = 0;
  std::memcpy(&ver, hdr + 4, 4);
  std::memcpy(&n_kv, hdr + 16, 8);
  if (ver < 2 || ver > 3 || n_kv > (1ULL << 20)) return out;
  out.valid_gguf = true;

  auto skip_bytes = [&](uint64_t n) -> bool {
    if (n <= 4096) {
      ifs.ignore(static_cast<std::streamsize>(n));
    } else {
      ifs.seekg(static_cast<std::streamoff>(n), std::ios::cur);
    }
    return static_cast<bool>(ifs);
  };
  auto r_u8 = [&](uint8_t* v) -> bool { return static_cast<bool>(ifs.read(reinterpret_cast<char*>(v), 1)); };
  auto r_i8 = [&](int8_t* v) -> bool { return static_cast<bool>(ifs.read(reinterpret_cast<char*>(v), 1)); };
  auto r_u16 = [&](uint16_t* v) -> bool { return static_cast<bool>(ifs.read(reinterpret_cast<char*>(v), 2)); };
  auto r_i16 = [&](int16_t* v) -> bool { return static_cast<bool>(ifs.read(reinterpret_cast<char*>(v), 2)); };
  auto r_u32 = [&](uint32_t* v) -> bool { return static_cast<bool>(ifs.read(reinterpret_cast<char*>(v), 4)); };
  auto r_i32 = [&](int32_t* v) -> bool { return static_cast<bool>(ifs.read(reinterpret_cast<char*>(v), 4)); };
  auto r_u64 = [&](uint64_t* v) -> bool { return static_cast<bool>(ifs.read(reinterpret_cast<char*>(v), 8)); };
  auto r_i64 = [&](int64_t* v) -> bool { return static_cast<bool>(ifs.read(reinterpret_cast<char*>(v), 8)); };
  auto r_u32_kv = [&](uint32_t vt, uint32_t* val) -> bool {
    switch (vt) {
      case 0: { uint8_t v = 0; if (!r_u8(&v)) return false; *val = v; return true; }
      case 1: { int8_t v = 0; if (!r_i8(&v) || v < 0) return false; *val = static_cast<uint32_t>(v); return true; }
      case 2: { uint16_t v = 0; if (!r_u16(&v)) return false; *val = v; return true; }
      case 3: { int16_t v = 0; if (!r_i16(&v) || v < 0) return false; *val = static_cast<uint32_t>(v); return true; }
      case 4: return r_u32(val);
      case 5: { int32_t v = 0; if (!r_i32(&v) || v < 0) return false; *val = static_cast<uint32_t>(v); return true; }
      case 10: { uint64_t v = 0; if (!r_u64(&v) || v > 0xFFFFFFFFULL) return false; *val = static_cast<uint32_t>(v); return true; }
      case 11: { int64_t v = 0; if (!r_i64(&v) || v < 0 || v > 0xFFFFFFFFLL) return false; *val = static_cast<uint32_t>(v); return true; }
      default: return false;
    }
  };
  auto r_str = [&](std::string* s) -> bool {
    uint64_t len = 0;
    if (!r_u64(&len) || len > (64ULL << 20)) return false;
    s->resize(static_cast<size_t>(len));
    return static_cast<bool>(ifs.read(s->data(), static_cast<std::streamsize>(len)));
  };
  auto skip_val = [&](auto& self, uint32_t vt) -> bool {
    switch (vt) {
      case 0: case 1: case 7: return skip_bytes(1);
      case 2: case 3: return skip_bytes(2);
      case 4: case 5: case 6: return skip_bytes(4);
      case 10: case 11: case 12: return skip_bytes(8);
      case 8: {
        uint64_t len = 0;
        if (!r_u64(&len) || len > (64ULL << 20)) return false;
        return skip_bytes(len);
      }
      case 9: {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!r_u32(&et) || !r_u64(&cnt) || cnt > (16ULL << 20)) return false;
        if (et == 0 || et == 1 || et == 7) return skip_bytes(cnt);
        if (et == 2 || et == 3) return skip_bytes(cnt * 2);
        if (et == 4 || et == 5 || et == 6) return skip_bytes(cnt * 4);
        if (et >= 10 && et <= 12) return skip_bytes(cnt * 8);
        for (uint64_t i = 0; i < cnt; ++i) {
          if (!self(self, et)) return false;
        }
        return true;
      }
      default: return false;
    }
  };

  const uint64_t limit = scan_for_split ? n_kv : std::min<uint64_t>(n_kv, 256);
  for (uint64_t i = 0; i < limit; ++i) {
    std::string k;
    uint32_t vt = 0;
    if (!r_str(&k) || !r_u32(&vt)) break;
    if (k == "general.architecture" && vt == 8) {
      if (!r_str(&out.arch)) break;
      if (!scan_for_split) return out;
      if (out.has_split_no && out.has_split_count) return out;
      continue;
    }
    if (scan_for_split && k == "split.no") {
      uint32_t v = 0;
      if (r_u32_kv(vt, &v)) {
        out.has_split_no = true;
        out.split_no = v;
        if (!out.arch.empty() && out.has_split_count) return out;
        continue;
      }
      break;
    }
    if (scan_for_split && k == "split.count") {
      uint32_t v = 0;
      if (r_u32_kv(vt, &v)) {
        out.has_split_count = true;
        out.split_count = v;
        if (!out.arch.empty() && out.has_split_no) return out;
        continue;
      }
      break;
    }
    if (!skip_val(skip_val, vt)) break;
  }
  return out;
}

std::string peek_gguf_architecture(const std::filesystem::path& p) {
  return peek_gguf_meta(p, /*scan_for_split=*/false).arch;
}

bool gguf_type_layout(uint32_t ggml_type, const std::string& name, DType* out_dt, uint64_t* out_blk, uint64_t* out_bytes) {
  switch (ggml_type) {
    case 0: *out_dt = DType::F32; *out_blk = 1; *out_bytes = 4; return true;
    case 1: *out_dt = DType::F16; *out_blk = 1; *out_bytes = 2; return true;
    case 8: *out_dt = DType::GGUF_Q8_0; *out_blk = 32; *out_bytes = 34; return true;
    case 24: {
      if (ends_with(name, ".scale")) *out_dt = DType::UE8M0;
      else *out_dt = DType::FP8_E4M3;
      *out_blk = 1;
      *out_bytes = 1;
      return true;
    }
    case 26: *out_dt = DType::I32; *out_blk = 1; *out_bytes = 4; return true;
    case 27: *out_dt = DType::I64; *out_blk = 1; *out_bytes = 8; return true;
    case 30: *out_dt = DType::BF16; *out_blk = 1; *out_bytes = 2; return true;
    case 64: *out_dt = DType::VTQ_T2; *out_blk = 128; *out_bytes = vtq_block_bytes_for(*out_dt); return true;
    case 65: *out_dt = DType::VTQ_T25; *out_blk = 128; *out_bytes = vtq_block_bytes_for(*out_dt); return true;
    case 66: *out_dt = DType::VTQ_T3; *out_blk = 128; *out_bytes = vtq_block_bytes_for(*out_dt); return true;
    case 67: *out_dt = DType::VTQ_T35; *out_blk = 128; *out_bytes = vtq_block_bytes_for(*out_dt); return true;
    case 68: *out_dt = DType::VTQ_T4; *out_blk = 128; *out_bytes = vtq_block_bytes_for(*out_dt); return true;
    case 69: *out_dt = DType::VTQ_T5; *out_blk = 128; *out_bytes = vtq_block_bytes_for(*out_dt); return true;
    default: return false;
  }
}

// Maps GGUF layer suffix (`attn_q_a.weight`, `ffn_gate_exps.weight`, etc.) to canonical `VxdsShard` suffix.
// If `out_expert_w_tag` is non-empty ("w1", "w2", "w3"), this is a 3D stacked expert tensor `[E, N, K]`!
std::string map_gguf_layer_rest(const std::string& rest, std::string* out_expert_w_tag) {
  out_expert_w_tag->clear();
  if (rest == "ffn_gate_exps.weight") { *out_expert_w_tag = "w1"; return {}; }
  if (rest == "ffn_down_exps.weight") { *out_expert_w_tag = "w2"; return {}; }
  if (rest == "ffn_up_exps.weight")   { *out_expert_w_tag = "w3"; return {}; }
  // Single-expert overlay tensors (e.g. `blk.L.ffn_gate_exps.<E>.weight` in a hot-VTQ_T3 priority overlay shard)
  auto map_single_exp = [&](const char* pref, const char* wtag) -> std::string {
    const size_t plen = std::strlen(pref);
    if (starts_with(rest, pref) && ends_with(rest, ".weight") && rest.size() > plen + 7) {
      const std::string eid = rest.substr(plen, rest.size() - plen - 7);
      bool all_digits = !eid.empty();
      for (char ch : eid) {
        if (ch < '0' || ch > '9') { all_digits = false; break; }
      }
      if (all_digits) return "ffn.experts." + eid + "." + wtag + ".weight";
    }
    return {};
  };
  if (auto s = map_single_exp("ffn_gate_exps.", "w1"); !s.empty()) return s;
  if (auto s = map_single_exp("ffn_down_exps.", "w2"); !s.empty()) return s;
  if (auto s = map_single_exp("ffn_up_exps.",   "w3"); !s.empty()) return s;

  if (rest == "engram_embed.weight") return "engram.embed.weight";
  if (rest == "engram_embed.scale")  return "engram.embed.scale";

  if (rest == "attn_sink")                    return "attn.attn_sink";
  if (rest == "attn_q_a.weight")              return "attn.wq_a.weight";
  if (rest == "attn_q_a_norm.weight")         return "attn.q_norm.weight";
  if (rest == "attn_q_b.weight")              return "attn.wq_b.weight";
  if (rest == "attn_kv.weight")               return "attn.wkv.weight";
  if (rest == "attn_kv_norm.weight")          return "attn.kv_norm.weight";
  if (rest == "attn_o_a.weight")              return "attn.wo_a.weight";
  if (rest == "attn_o_b.weight")              return "attn.wo_b.weight";
  if (rest == "attn_compressor_kv.weight")    return "attn.compressor.wkv.weight";
  if (rest == "attn_compressor_gate.weight")  return "attn.compressor.wgate.weight";
  if (rest == "attn_compressor_norm.weight")  return "attn.compressor.norm.weight";
  if (rest == "indexer.q_b.weight")           return "attn.indexer.wq_b.weight";
  if (rest == "indexer.weights_proj.weight")  return "attn.indexer.weights_proj.weight";
  if (rest == "indexer.k.weight")             return "attn.indexer.wk.weight";
  if (rest == "indexer.k_norm.weight")        return "attn.indexer.k_norm.weight";
  if (rest == "engram_kv.weight")             return "engram.wkv.weight";
  if (rest == "engram_q.weight")              return "engram.q_weight";
  if (rest == "engram_k.weight")              return "engram.k_weight";
  if (rest == "ffn_gate_inp.weight")          return "ffn.gate.weight";
  if (rest == "ffn_gate_inp.bias")            return "ffn.gate.bias";
  if (rest == "ffn_gate_inp.bias_vl")         return "ffn.gate.bias_vl";
  if (rest == "ffn_gate_shexp.weight")        return "ffn.shared_experts.w1.weight";
  if (rest == "ffn_down_shexp.weight")        return "ffn.shared_experts.w2.weight";
  if (rest == "ffn_up_shexp.weight")          return "ffn.shared_experts.w3.weight";
  return rest;  // attn_norm.weight, ffn_norm.weight, hc_*, main_norm.weight, main_proj.weight, markov_head.*, etc.
}

std::string canonicalize_gguf_name(const std::string& gname, std::string* out_expert_prefix, std::string* out_expert_w_tag) {
  out_expert_prefix->clear();
  out_expert_w_tag->clear();
  if (gname == "token_embd.weight") return "embed.weight";
  if (gname == "output_norm.weight") return "norm.weight";
  if (gname == "output.weight") return "head.weight";

  if (starts_with(gname, "blk.")) {
    const size_t dot = gname.find('.', 4);
    if (dot != std::string::npos) {
      const std::string lid = gname.substr(4, dot - 4);
      const std::string rest = gname.substr(dot + 1);
      const std::string prefix = "layers." + lid + ".";
      std::string wtag;
      std::string mapped = map_gguf_layer_rest(rest, &wtag);
      if (!wtag.empty()) {
        *out_expert_prefix = prefix + "ffn.experts.";
        *out_expert_w_tag = wtag;
        return {};
      }
      return prefix + mapped;
    }
  }
  if (starts_with(gname, "mtp.")) {
    const size_t dot = gname.find('.', 4);
    if (dot != std::string::npos) {
      const std::string mid = gname.substr(4, dot - 4);
      const std::string rest = gname.substr(dot + 1);
      const std::string prefix = "mtp." + mid + ".";
      std::string wtag;
      std::string mapped = map_gguf_layer_rest(rest, &wtag);
      if (!wtag.empty()) {
        *out_expert_prefix = prefix + "ffn.experts.";
        *out_expert_w_tag = wtag;
        return {};
      }
      return prefix + mapped;
    }
  }
  return gname;
}

// Minimal, zero-dependency JSON cursor for Safetensors headers and `model.safetensors.index.json`.
struct JsonCur {
  const char* p = nullptr;
  const char* end = nullptr;

  // R8 P1-3: Skip leading UTF-8 BOM (0xEF 0xBB 0xBF) so Windows UTF-8 BOM JSON files parse cleanly!
  void skip_bom() {
    if (p && end && (end - p) >= 3 &&
        static_cast<unsigned char>(p[0]) == 0xEF &&
        static_cast<unsigned char>(p[1]) == 0xBB &&
        static_cast<unsigned char>(p[2]) == 0xBF) {
      p += 3;
    }
  }
  void ws() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
  }
  bool consume(char c) {
    ws();
    if (p < end && *p == c) { ++p; return true; }
    return false;
  }
  bool parse_string(std::string* out) {
    ws();
    if (p >= end || *p != '"') return false;
    ++p;
    out->clear();
    while (p < end) {
      const char c = *p++;
      if (c == '"') return true;
      if (c == '\\') {
        if (p >= end) return false;
        const char e = *p++;
        switch (e) {
          case '"': case '\\': case '/': out->push_back(e); break;
          case 'b': out->push_back('\b'); break;
          case 'f': out->push_back('\f'); break;
          case 'n': out->push_back('\n'); break;
          case 'r': out->push_back('\r'); break;
          case 't': out->push_back('\t'); break;
          case 'u': {
            if (end - p < 4) return false;
            p += 4;
            out->push_back('?');
            break;
          }
          default: out->push_back(e); break;
        }
      } else {
        out->push_back(c);
      }
    }
    return false;
  }
  bool parse_u64(uint64_t* out) {
    ws();
    if (p >= end || *p < '0' || *p > '9') return false;
    uint64_t v = 0;
    while (p < end && *p >= '0' && *p > '/' && *p <= '9') {
      v = v * 10 + static_cast<uint64_t>(*p - '0');
      ++p;
    }
    *out = v;
    return true;
  }
  bool skip_value() {
    ws();
    if (p >= end) return false;
    const char c = *p;
    if (c == '"') {
      std::string dummy;
      return parse_string(&dummy);
    }
    if (c == '{') {
      ++p;
      if (consume('}')) return true;
      while (true) {
        std::string k;
        if (!parse_string(&k) || !consume(':') || !skip_value()) return false;
        if (consume('}')) return true;
        if (!consume(',')) return false;
      }
    }
    if (c == '[') {
      ++p;
      if (consume(']')) return true;
      while (true) {
        if (!skip_value()) return false;
        if (consume(']')) return true;
        if (!consume(',')) return false;
      }
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
      ++p;
    }
    return true;
  }
};

bool map_safetensors_dtype(const std::string& dt_str, const std::string& name, DType* out) {
  if (dt_str == "F32") { *out = DType::F32; return true; }
  if (dt_str == "F16") { *out = DType::F16; return true; }
  if (dt_str == "BF16") { *out = DType::BF16; return true; }
  if (dt_str == "F8_E4M3") { *out = DType::FP8_E4M3; return true; }
  if (dt_str == "F8_E8M0") { *out = DType::UE8M0; return true; }
  if (dt_str == "I32") { *out = DType::I32; return true; }
  if (dt_str == "I64") { *out = DType::I64; return true; }
  if (dt_str == "I8" || dt_str == "U8") {
    if (name.find(".experts.") != std::string::npos && ends_with(name, ".weight")) {
      *out = DType::FP4_E2M1_X2;
      return true;
    }
    if (ends_with(name, ".scale")) { *out = DType::UE8M0; return true; }
    *out = DType::FP8_E4M3;
    return true;
  }
  return false;
}

bool validate_split_shard_set(const std::filesystem::path& dir,
                              const GgufSplitName& target,
                              std::vector<std::filesystem::path>* out_shards,
                              std::string* err) {
  std::error_code ec;
  std::vector<std::filesystem::path> ordered(target.shard_cnt);
  for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
    if (!ent.is_regular_file(ec)) continue;
    const auto p = ent.path();
    GgufSplitName sp{};
    if (!parse_gguf_split_filename(path_u8(p.filename()), &sp)) continue;
    if (!gguf_stems_match(sp, target) || sp.shard_cnt != target.shard_cnt) continue;
    const size_t idx = static_cast<size_t>(sp.shard_no_1 - 1u);
    if (!ordered[idx].empty()) {
      if (err) {
        *err = "duplicate GGUF split shard " + std::to_string(sp.shard_no_1) + " of " +
               std::to_string(target.shard_cnt) + " for '" + target.stem + "' in " + path_u8(dir);
      }
      return false;
    }
    ordered[idx] = p;
  }

  uint32_t found_cnt = 0;
  uint32_t first_missing = 0;
  for (uint32_t i = 0; i < target.shard_cnt; ++i) {
    if (!ordered[i].empty()) {
      ++found_cnt;
    } else if (first_missing == 0) {
      first_missing = i + 1u;
    }
  }
  if (found_cnt != target.shard_cnt) {
    if (err) {
      *err = "incomplete split GGUF set '" + target.stem + "': missing shard " +
             std::to_string(first_missing) + " of " + std::to_string(target.shard_cnt) +
             " (found " + std::to_string(found_cnt) + "/" + std::to_string(target.shard_cnt) +
             ") in " + path_u8(dir);
    }
    return false;
  }

  for (uint32_t i = 0; i < target.shard_cnt; ++i) {
    const GgufPeekMeta meta = peek_gguf_meta(ordered[i], /*scan_for_split=*/true);
    if (!meta.valid_gguf) {
      if (err) *err = "invalid GGUF split shard: " + path_u8(ordered[i]);
      return false;
    }
    if (!meta.arch.empty() && !starts_with(meta.arch, "deepseek_v41")) {
      if (err) {
        *err = "incompatible GGUF general.architecture '" + meta.arch + "' in " + path_u8(ordered[i]) +
               " (expected deepseek_v41*)";
      }
      return false;
    }
    if (meta.has_split_count && meta.split_count != target.shard_cnt) {
      if (err) {
        *err = "GGUF split.count mismatch in " + path_u8(ordered[i]) + ": header has " +
               std::to_string(meta.split_count) + ", filename expects " + std::to_string(target.shard_cnt);
      }
      return false;
    }
    if (meta.has_split_no && meta.split_no != i) {
      if (err) {
        *err = "GGUF split.no mismatch in " + path_u8(ordered[i]) + ": header has " +
               std::to_string(meta.split_no) + ", expected " + std::to_string(i);
      }
      return false;
    }
  }

  *out_shards = std::move(ordered);
  return true;
}

// Resolve core GGUF shard(s) for either an explicit .gguf file or a directory.
// Returns true with empty out_shards only in directory mode when no DS4.1 GGUF model is present
// (allowing fallback to RawSafetensors / VXDS detection). Returns false on explicit errors
// (invalid/incompatible GGUF, missing split shards, or ambiguous multi-model directory).
bool resolve_core_gguf_shards(const std::filesystem::path& norm_input,
                              const std::filesystem::path& norm_dir,
                              bool is_dir,
                              std::vector<std::filesystem::path>* out_shards,
                              std::string* err) {
  out_shards->clear();
  std::error_code ec;

  if (!is_dir) {
    const std::string fn = path_u8(norm_input.filename());
    GgufSplitName sp{};
    if (parse_gguf_split_filename(fn, &sp)) {
      return validate_split_shard_set(norm_dir, sp, out_shards, err);
    }
    // Standalone single `.gguf` file: NEVER pull unrelated sibling `.gguf` files from the same directory!
    const GgufPeekMeta meta = peek_gguf_meta(norm_input, /*scan_for_split=*/true);
    if (!meta.valid_gguf) {
      if (err) *err = "invalid GGUF file: " + path_u8(norm_input);
      return false;
    }
    if (!meta.arch.empty() && !starts_with(meta.arch, "deepseek_v41")) {
      if (err) {
        *err = "incompatible GGUF general.architecture '" + meta.arch + "' in " + path_u8(norm_input) +
               " (expected deepseek_v41*)";
      }
      return false;
    }
    if (meta.has_split_count && meta.split_count > 1u) {
      if (err) {
        *err = "GGUF file " + path_u8(norm_input) + " declares split.count=" +
               std::to_string(meta.split_count) + " but filename does not match <stem>-NNNNN-of-MMMMM.gguf";
      }
      return false;
    }
    out_shards->push_back(norm_input);
    return true;
  }

  // Directory mode: discover non-sidecar `.gguf` files and group by distinct model stem.
  struct DirModelGroup {
    bool is_split = false;
    GgufSplitName split_ref{};
    std::string display_name;
    std::vector<std::filesystem::path> files;
  };
  std::map<std::string, DirModelGroup> groups;
  for (const auto& ent : std::filesystem::directory_iterator(norm_dir, ec)) {
    if (!ent.is_regular_file(ec)) continue;
    const auto p = ent.path();
    const std::string fn = path_u8(p.filename());
    const std::string fn_lower = to_lower_ascii(fn);
    if (!ends_with(fn_lower, ".gguf")) continue;
    if (is_sidecar_gguf_filename(fn_lower)) continue;

    GgufSplitName sp{};
    if (parse_gguf_split_filename(fn, &sp)) {
      const std::string key = "split:" + gguf_stem_key(sp.stem) + ":" + std::to_string(sp.shard_cnt);
      auto& g = groups[key];
      if (g.files.empty()) {
        g.is_split = true;
        g.split_ref = sp;
        g.display_name = sp.stem + " (*-of-" + std::to_string(sp.shard_cnt) + ")";
      }
      g.files.push_back(p);
    } else {
      const std::string key = "single:" + gguf_stem_key(fn);
      auto& g = groups[key];
      g.is_split = false;
      g.display_name = fn;
      g.files.push_back(p);
    }
  }

  if (groups.empty()) return true;

  if (groups.size() > 1) {
    // Allow non-GGUF directories (e.g. RawSafetensors with unrelated non-DS4.1 GGUFs) only if NO GGUF is deepseek_v41
    // and Safetensors/VXDS exists; otherwise fail clearly with ambiguity error.
    bool any_ds41 = false;
    for (const auto& kv : groups) {
      if (!kv.second.files.empty() && starts_with(peek_gguf_architecture(kv.second.files.front()), "deepseek_v41")) {
        any_ds41 = true;
        break;
      }
    }
    const bool has_st = std::filesystem::is_regular_file(norm_dir / "model.safetensors.index.json", ec) ||
                        std::filesystem::is_regular_file(norm_dir / "model.safetensors", ec);
    if (!any_ds41 && has_st) return true;

    std::string list;
    for (const auto& kv : groups) {
      if (!list.empty()) list += ", ";
      list += kv.second.display_name;
    }
    if (err) {
      *err = "ambiguous GGUF directory '" + path_u8(norm_dir) + "': found " +
             std::to_string(groups.size()) + " distinct model stems (" + list +
             "); pass an explicit .gguf file path";
    }
    return false;
  }

  const auto& sole = groups.begin()->second;
  if (sole.is_split) {
    // Check whether this split set is DeepSeek-V4.1 before failing on unrelated GGUF models in a mixed dir.
    std::vector<std::filesystem::path> sorted_files = sole.files;
    std::sort(sorted_files.begin(), sorted_files.end());
    bool looks_ds41 = false;
    for (const auto& f : sorted_files) {
      const std::string arch = peek_gguf_architecture(f);
      if (!arch.empty()) {
        looks_ds41 = starts_with(arch, "deepseek_v41");
        break;
      }
    }
    if (!looks_ds41) return true;
    return validate_split_shard_set(norm_dir, sole.split_ref, out_shards, err);
  }

  const auto& sole_file = sole.files.front();
  const GgufPeekMeta meta = peek_gguf_meta(sole_file, /*scan_for_split=*/true);
  if (!meta.valid_gguf || !starts_with(meta.arch, "deepseek_v41")) {
    return true;
  }
  if (meta.has_split_count && meta.split_count > 1u) {
    if (err) {
      *err = "GGUF file " + path_u8(sole_file) + " declares split.count=" +
             std::to_string(meta.split_count) + " but filename does not match <stem>-NNNNN-of-MMMMM.gguf";
    }
    return false;
  }
  out_shards->push_back(sole_file);
  return true;
}

// Extract normalized core model stem (stripping optional `-NNNNN-of-MMMMM` split suffix).
std::string core_stem_lower_from_path(const std::filesystem::path& core_file) {
  const std::string fn = path_u8(core_file.filename());
  GgufSplitName sp {};
  if (parse_gguf_split_filename(fn, &sp)) {
    return sp.stem_lower;
  }
  return to_lower_ascii(path_u8(core_file.stem()));
}

// True if sidecar filename (without extension, lowercase) matches `stem_lower`
// either identically (`A.vxengram` for `A.vxds`) or on a delimiter boundary (`<stem>-...`, `<stem>_...`, `<stem>....`).
bool sidecar_matches_stem_exact_or_delim(const std::string& cand_stem_lower, const std::string& stem_lower) {
  if (stem_lower.empty() || cand_stem_lower.size() < stem_lower.size()) return false;
  if (cand_stem_lower.size() == stem_lower.size()) return cand_stem_lower == stem_lower;
  if (!starts_with(cand_stem_lower, stem_lower)) return false;
  const char sep = cand_stem_lower[stem_lower.size()];
  return sep == '-' || sep == '_' || sep == '.';
}

bool paths_refer_to_same_file(const std::filesystem::path& a, const std::filesystem::path& b) {
  std::error_code ec;
  const bool eq = std::filesystem::equivalent(a, b, ec);
  if (!ec) return eq;
  return a.lexically_normal() == b.lexically_normal();
}

// Collect all other core model stems in `dir` for the given `fmt` (excluding only files that actually refer
// to one of `own_core_paths`), so sidecars owned by a sibling or foreign same-stem model (e.g. `A-Engram.gguf`,
// `A_FT.vxengram`, or a distinct `DeepSeek-Shared/model.gguf` + `model-Engram.gguf`) are never mistakenly attached.
std::vector<std::string> collect_other_core_stems_lower(const std::filesystem::path& dir,
                                                        const std::vector<std::filesystem::path>& own_core_paths,
                                                        SourceFormat fmt) {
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
    const std::string fn = to_lower_ascii(path_u8(p.filename()));
    bool is_core = false;
    if (fmt == SourceFormat::VtqGguf) {
      is_core = ends_with(fn, ".gguf") && !is_sidecar_gguf_filename(fn);
    } else if (fmt == SourceFormat::Vxds) {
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

// Longest-prefix owner classification:
//  - If `cand_stem_lower` matches any stem in `own_core_stems_lower` AND is strictly longer than any match in
//    `other_core_stems_lower`, it belongs to our core (exact stem match takes priority over delimited prefix).
//  - If any stem in `other_core_stems_lower` matches `cand_stem_lower` with equal or greater length (including a
//    distinct foreign core sharing the exact same stem string), it is NOT uniquely ours and MUST be excluded.
//  - Otherwise it is an unowned/shared sidecar candidate.
bool pick_unambiguous_sidecar(const std::vector<std::filesystem::path>& hits,
                              const std::vector<std::string>& own_core_stems_lower,
                              const std::vector<std::string>& other_core_stems_lower,
                              const char* role_label,
                              const std::filesystem::path& dir,
                              std::filesystem::path* out_path,
                              std::string* err) {
  out_path->clear();
  if (hits.empty()) return true;
  std::vector<std::filesystem::path> sorted = hits;
  std::sort(sorted.begin(), sorted.end());

  std::vector<std::filesystem::path> exact_owned;
  std::vector<std::filesystem::path> prefix_owned;
  std::vector<std::filesystem::path> shared_unowned;

  for (const auto& p : sorted) {
    const std::string cstem = to_lower_ascii(path_u8(p.stem()));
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
      // Owned by a sibling model or collides with a distinct same-stem core; exclude from shared candidates.
      continue;
    } else {
      shared_unowned.push_back(p);
    }
  }

  auto fail_ambiguous = [&](const std::vector<std::filesystem::path>& cands, const char* kind_msg) -> bool {
    if (err) {
      std::string core_label;
      for (size_t i = 0; i < own_core_stems_lower.size(); ++i) {
        if (i > 0) core_label += ", ";
        core_label += own_core_stems_lower[i];
      }
      *err = std::string("Ambiguous ") + role_label + " sidecar (" + kind_msg + ") for core '" +
             core_label + "' in '" + path_u8(dir) + "': (";
      for (size_t i = 0; i < cands.size(); ++i) {
        if (i > 0) *err += ", ";
        *err += path_u8(cands[i].filename());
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

bool find_sidecar_gguf(const std::filesystem::path& dir,
                       const std::vector<const char*>& needles_lower,
                       const std::vector<std::filesystem::path>& own_core_paths,
                       const std::vector<std::string>& own_core_stems_lower,
                       const std::vector<std::string>& other_core_stems_lower,
                       const char* role_label,
                       std::filesystem::path* out_path,
                       std::string* err) {
  out_path->clear();
  std::error_code ec;
  auto collect_dir = [&](const std::filesystem::path& d) -> std::vector<std::filesystem::path> {
    std::vector<std::filesystem::path> hits;
    if (d.empty() || !std::filesystem::is_directory(d, ec)) return hits;
    for (const auto& ent : std::filesystem::directory_iterator(d, ec)) {
      if (!ent.is_regular_file(ec)) continue;
      const auto p = ent.path();
      const std::string fn = to_lower_ascii(path_u8(p.filename()));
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
    if (!pick_unambiguous_sidecar(local_hits, own_core_stems_lower, other_core_stems_lower, role_label, dir, out_path, err)) {
      return false;
    }
    if (!out_path->empty()) return true;
  }

  const auto parent = dir.parent_path();
  if (!parent.empty() && parent != dir && std::filesystem::is_directory(parent, ec)) {
    std::vector<std::filesystem::path> shared_dirs;
    for (const auto& ent : std::filesystem::directory_iterator(parent, ec)) {
      if (!ent.is_directory(ec)) continue;
      if (paths_refer_to_same_file(ent.path(), dir)) {
        // Never re-scan the model's own directory as a shared fallback directory.
        continue;
      }
      const std::string dn = to_lower_ascii(path_u8(ent.path().filename()));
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
      auto sd_other = collect_other_core_stems_lower(sd, own_core_paths, SourceFormat::VtqGguf);
      shared_other.insert(shared_other.end(), sd_other.begin(), sd_other.end());
    }
    if (!shared_hits.empty()) {
      std::sort(shared_other.begin(), shared_other.end());
      shared_other.erase(std::unique(shared_other.begin(), shared_other.end()), shared_other.end());
      return pick_unambiguous_sidecar(shared_hits, own_core_stems_lower, shared_other, role_label, parent, out_path, err);
    }
  }
  return true;
}

bool is_safetensors_entrypoint_filename(const std::filesystem::path& p) {
  const std::string fn = to_lower_ascii(path_u8(p.filename()));
  return fn == "model.safetensors.index.json" || fn == "model.safetensors";
}

bool is_dir_metadata_json_filename(const std::filesystem::path& p) {
  const std::string fn = to_lower_ascii(path_u8(p.filename()));
  return fn == "config.json" || fn == "manifest.json";
}

std::string_view strip_utf8_bom_sv(std::string_view s) {
  if (s.size() >= 3 &&
      static_cast<unsigned char>(s[0]) == 0xEF &&
      static_cast<unsigned char>(s[1]) == 0xBB &&
      static_cast<unsigned char>(s[2]) == 0xBF) {
    return s.substr(3);
  }
  return s;
}

bool contains_ci_sv(std::string_view hay, std::string_view needle) {
  if (needle.empty()) return true;
  const std::string h = to_lower_ascii(std::string(hay));
  const std::string n = to_lower_ascii(std::string(needle));
  return h.find(n) != std::string::npos;
}

bool is_ds41_model_type_sv(std::string_view raw) {
  const std::string lo = to_lower_ascii(std::string(raw));
  return lo == "deepseek_v4" || lo == "deepseek_v41" || lo == "deepseek_v4_1" || lo == "deepseek_v4.1" ||
         starts_with(lo, "deepseek_v4");
}

bool is_ds41_arch_sv(std::string_view raw) {
  const std::string lo = to_lower_ascii(std::string(raw));
  return starts_with(lo, "deepseekv4") || starts_with(lo, "deepseek_v4");
}

bool nlohmann_obj_identifies_ds41(const nlohmann::ordered_json& obj) {
  if (!obj.is_object()) return false;
  if (obj.contains("engram_layer_ids") || obj.contains("csa_kv_source_layer_ids")) {
    return true;
  }
  if (obj.contains("model_type") && obj["model_type"].is_string() &&
      is_ds41_model_type_sv(obj["model_type"].get<std::string>())) {
    return true;
  }
  if (obj.contains("architectures") && obj["architectures"].is_array()) {
    for (const auto& item : obj["architectures"]) {
      if (item.is_string() && is_ds41_arch_sv(item.get<std::string>())) {
        return true;
      }
    }
  }
  return false;
}

bool dir_has_vxds_core_file(const std::filesystem::path& dir) {
  std::error_code ec;
  for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
    if (!ent.is_regular_file(ec)) continue;
    const std::string fn = to_lower_ascii(path_u8(ent.path().filename()));
    if (ends_with(fn, ".vxds") && fn.find("dspark") == std::string::npos) return true;
  }
  return false;
}

bool config_json_allows_ds41_raw_safetensors(const std::filesystem::path& dir) {
  const Ds41ConfigInspection cfg = inspect_ds41_config_json(dir / "config.json");
  if (!cfg.file_exists) {
    // Preserve raw-safetensors-only directories without config.json, but prefer `.vxds` cores if present.
    return !dir_has_vxds_core_file(dir);
  }
  return cfg.json_valid && cfg.identifies_ds41;
}

// R12 P1-3 & P1-4: ONE shared non-DS41 special-token list and ONE DeepSeek marker predicate used across
// ALL DS41 tokenizer conflict/identity checks (`tokenizer_dir_has_non_ds41_conflict`, `is_ds41_vocab_tokenizer_json`,
// `is_ds41_compatible_tokenizer_dir`)!
bool has_deepseek_special_token(std::string_view s) {
  return s.find("<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>") != std::string_view::npos ||
         s.find("<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>") != std::string_view::npos ||
         s.find("<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>") != std::string_view::npos ||
         s.find("<\xEF\xBD\x9C" "User\xEF\xBD\x9C>") != std::string_view::npos ||
         s.find("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C>") != std::string_view::npos;
}

bool has_non_ds41_special_token(std::string_view s) {
  static constexpr std::string_view kNonDs41SpecialTokens[] = {
      "<|im_start|>", "<|im_end|>", "[INST]", "[/INST]",
      "<|begin_of_text|>", "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>",
      "<start_of_turn>", "<end_of_turn>",
  };
  for (std::string_view m : kNonDs41SpecialTokens) {
    if (s.find(m) != std::string_view::npos) return true;
  }
  return false;
}

struct TokenizerJsonVerdict {
  bool parsed = false;
  bool recognized_schema = false;
  bool is_exported = false;
  bool exported_ok = false;
  bool has_conflict = false;
  bool has_deepseek_identity = false;
  bool vocab_too_large = false;
  int64_t max_id = -1;
  std::string reason;
};

TokenizerJsonVerdict inspect_ds41_tokenizer_json(const std::filesystem::path& dir) {
  TokenizerJsonVerdict out;
  std::error_code ec;
  const auto tok_path = dir / "tokenizer.json";
  if (!std::filesystem::is_regular_file(tok_path, ec)) {
    out.reason = "tokenizer.json not found";
    return out;
  }
  try {
    const std::string raw_t = read_small_file_text(tok_path, 32ULL << 20);
    const std::string_view sv_t = strip_utf8_bom_sv(raw_t);
    if (sv_t.empty()) {
      out.reason = "empty tokenizer.json";
      return out;
    }
    const auto tj = nlohmann::json::parse(sv_t.begin(), sv_t.end());
    if (!tj.is_object()) {
      out.reason = "tokenizer.json is not a JSON object";
      return out;
    }
    out.parsed = true;
    // Format A: VoltaXceed exported tokenizer (`pre` + `vocab_size`, requires `vocab.json` & `merges.txt`).
    // R13 P1-2/P1-3, R14 P1-3 & R15 P1-2/P1-3:
    // - Separate required exported schema fields (`pre`, `vocab_size`) from optional validated fields (`model`, `n_merges`, `special_ids`):
    //   `"pre": null`, missing/non-string `pre`, or missing/non-integer `vocab_size` MUST reject export auto-selection!
    // - Validate EVERY line in `merges.txt` is a valid `lhs rhs` pair with `lhs`, `rhs`, AND `lhs+rhs` in `vocab.json`
    //   (matching `Tokenizer` constructor rules verbatim!) so truncated/malformed merges fall back cleanly to GGUF vocab!
    const bool is_hf_shape = tj.contains("model") && tj["model"].is_object();
    const bool is_exported_shape =
        !is_hf_shape &&
        (tj.contains("pre") || tj.contains("vocab_size") || tj.contains("n_merges") ||
         tj.contains("special_ids") || std::filesystem::is_regular_file(dir / "vocab.json", ec));
    if (is_exported_shape) {
      out.is_exported = true;
      out.recognized_schema = true;
      if (!tj.contains("pre") || !tj["pre"].is_string() ||
          !tj.contains("vocab_size") || !tj["vocab_size"].is_number_integer()) {
        out.has_conflict = true;
        out.reason = "exported tokenizer.json missing or invalid required field (pre/vocab_size)";
        return out;
      }
      const std::string pre = tj["pre"].get<std::string>();
      const int64_t vsz = tj["vocab_size"].get<int64_t>();
      if (tj.contains("model")) {
        if (!tj["model"].is_string() || tj["model"].get<std::string>() != "gpt2") {
          out.has_conflict = true;
          out.reason = "exported tokenizer model must be string 'gpt2'";
          return out;
        }
      }
      if (!is_deepseek_v3_pre_name(pre) || vsz <= 0 || vsz > Config::kVocabSize) {
        out.has_conflict = true;
        out.vocab_too_large = vsz > Config::kVocabSize;
        out.reason = "exported tokenizer is not deepseek-v3/DS41 compatible or exceeds DS41 kVocabSize";
        return out;
      }
      const auto vocab_path = dir / "vocab.json";
      const auto merges_path = dir / "merges.txt";
      if (!std::filesystem::is_regular_file(vocab_path, ec) ||
          !std::filesystem::is_regular_file(merges_path, ec)) {
        out.reason = "exported tokenizer is missing vocab.json or merges.txt";
        return out;
      }
      try {
        const std::string raw_v = read_small_file_text(vocab_path, 32ULL << 20);
        const std::string_view sv_v = strip_utf8_bom_sv(raw_v);
        if (sv_v.empty()) {
          out.has_conflict = true;
          out.reason = "empty vocab.json in exported tokenizer";
          return out;
        }
        const auto vj = nlohmann::json::parse(sv_v.begin(), sv_v.end());
        if (!vj.is_object() || vj.empty()) {
          out.has_conflict = true;
          out.reason = "vocab.json is not a non-empty JSON object";
          return out;
        }
        if (static_cast<int64_t>(vj.size()) > Config::kVocabSize) {
          out.vocab_too_large = true;
          out.has_conflict = true;
          out.reason = "exported vocab.json size exceeds DS41 kVocabSize";
          return out;
        }
        if (static_cast<int64_t>(vj.size()) != vsz) {
          out.reason = "exported vocab.json entry count does not match declared vocab_size";
          return out;
        }
        std::vector<uint8_t> seen(static_cast<size_t>(vsz), 0);
        for (auto it = vj.begin(); it != vj.end(); ++it) {
          if (!it.value().is_number_integer()) {
            out.has_conflict = true;
            out.reason = "non-integer token id in vocab.json";
            return out;
          }
          const int64_t id = it.value().get<int64_t>();
          if (id < 0 || id >= Config::kVocabSize) {
            out.vocab_too_large = true;
            out.has_conflict = true;
          }
          if (id < 0 || id >= vsz || seen[static_cast<size_t>(id)]) {
            out.reason = "exported vocab.json token ids are not contiguous 0..vocab_size-1";
            return out;
          }
          seen[static_cast<size_t>(id)] = 1;
          if (id > out.max_id) out.max_id = id;
          if (!out.has_deepseek_identity && has_deepseek_special_token(it.key())) out.has_deepseek_identity = true;
          if (has_non_ds41_special_token(it.key())) out.has_conflict = true;
        }
        if (out.vocab_too_large || out.max_id < 0 || (out.max_id + 1) > Config::kVocabSize) {
          out.vocab_too_large = true;
          out.has_conflict = true;
          out.reason = "exported vocab.json size exceeds DS41 kVocabSize";
          return out;
        }
        if (out.has_conflict) {
          out.reason = "conflicting non-DS41 special tokens detected in exported vocab.json";
          return out;
        }
        // R16 P1-2: Validate exported `special_ids` (`bos`/`eos`/`pad`/`unk`) are within `[-1, vocab_size - 1]`
        // BEFORE adopting external exported tokenizer (otherwise fall back cleanly to embedded GGUF vocab!).
        if (tj.contains("special_ids") && !tj["special_ids"].is_null()) {
          if (!tj["special_ids"].is_object()) {
            out.reason = "exported tokenizer.json special_ids must be a JSON object";
            return out;
          }
          const auto& sp = tj["special_ids"];
          for (const char* sk : {"tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
                                 "tokenizer.ggml.padding_token_id", "tokenizer.ggml.unknown_token_id"}) {
            if (!sp.contains(sk) || sp[sk].is_null()) continue;
            if (!sp[sk].is_number_integer()) {
              out.reason = std::string("exported tokenizer.json special_ids.") + sk + " must be an integer";
              return out;
            }
            const int64_t sid = sp[sk].get<int64_t>();
            if (sid < -1 || sid >= vsz) {
              out.reason = std::string("exported tokenizer.json special_ids.") + sk + " is outside vocab_size";
              return out;
            }
          }
        }
        // R14 P1-3: Validate optional `token_type.json` array length matches `vocab_size` (or empty).
        const auto tt_path = dir / "token_type.json";
        if (std::filesystem::is_regular_file(tt_path, ec)) {
          const std::string raw_tt = read_small_file_text(tt_path, 16ULL << 20);
          const std::string_view sv_tt = strip_utf8_bom_sv(raw_tt);
          if (sv_tt.empty()) {
            out.reason = "empty token_type.json in exported tokenizer";
            return out;
          }
          const auto ttj = nlohmann::json::parse(sv_tt.begin(), sv_tt.end());
          if (!ttj.is_array() || (!ttj.empty() && static_cast<int64_t>(ttj.size()) != vsz)) {
            out.reason = "exported token_type.json length does not match vocab_size";
            return out;
          }
          for (const auto& el : ttj) {
            if (!el.is_number_integer()) {
              out.reason = "non-integer entry in exported token_type.json";
              return out;
            }
          }
        }
        // R14 P1-3 & R15 P1-2: Validate EVERY line in `merges.txt` matches `Tokenizer` pair & vocab rules
        // (`lhs rhs` with `lhs`, `rhs`, AND `lhs+rhs` all present in `vocab.json`) AND count == declared `n_merges`!
        {
          std::ifstream mf(merges_path, std::ios::binary);
          if (!mf) {
            out.reason = "cannot open merges.txt in exported tokenizer";
            return out;
          }
          int64_t expected_merges = -1;
          if (tj.contains("n_merges")) {
            if (!tj["n_merges"].is_number_integer() || tj["n_merges"].get<int64_t>() < 0) {
              out.reason = "invalid n_merges in exported tokenizer.json";
              return out;
            }
            expected_merges = tj["n_merges"].get<int64_t>();
          }
          int64_t actual_merges = 0;
          std::string line;
          std::string joined;
          while (std::getline(mf, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (actual_merges == 0 && starts_with(line, "#version")) continue;
            const size_t sp = line.find(' ');
            if (sp == std::string::npos || sp == 0 || sp + 1 >= line.size() ||
                line.find(' ', sp + 1) != std::string::npos) {
              out.reason = "exported merges.txt contains a malformed/truncated non-pair line";
              return out;
            }
            const std::string lhs = line.substr(0, sp);
            const std::string rhs = line.substr(sp + 1);
            joined.assign(lhs).append(rhs);
            if (!vj.contains(lhs) || !vj.contains(rhs) || !vj.contains(joined)) {
              out.reason = "exported merges.txt references a token not present in vocab.json";
              return out;
            }
            ++actual_merges;
          }
          if (expected_merges >= 0 && actual_merges != expected_merges) {
            out.reason = "exported merges.txt rule count does not match declared n_merges";
            return out;
          }
        }
        out.exported_ok = true;
        out.has_deepseek_identity = true;
      } catch (const std::exception&) {
        out.has_conflict = true;
        out.reason = "invalid JSON in exported tokenizer files";
      }
      return out;
    }
    // Format B: HuggingFace `tokenizer.json` (`model.vocab` + `added_tokens`).
    if (!tj.contains("model") || !tj["model"].is_object() ||
        !tj["model"].contains("vocab") || !tj["model"]["vocab"].is_object()) {
      out.reason = "unrecognized tokenizer.json schema";
      return out;
    }
    out.recognized_schema = true;
    const auto& vj = tj["model"]["vocab"];
    for (auto it = vj.begin(); it != vj.end(); ++it) {
      if (it.value().is_number_integer()) {
        const int64_t id = it.value().get<int64_t>();
        if (id > out.max_id) out.max_id = id;
      }
      if (!out.has_deepseek_identity && has_deepseek_special_token(it.key())) out.has_deepseek_identity = true;
      if (has_non_ds41_special_token(it.key())) out.has_conflict = true;
    }
    if (tj.contains("added_tokens") && tj["added_tokens"].is_array()) {
      for (const auto& a : tj["added_tokens"]) {
        if (!a.is_object()) continue;
        if (a.contains("id") && a["id"].is_number_integer()) {
          const int64_t id = a["id"].get<int64_t>();
          if (id > out.max_id) out.max_id = id;
        }
        if (a.contains("content") && a["content"].is_string()) {
          const std::string c = a["content"].get<std::string>();
          if (!out.has_deepseek_identity && has_deepseek_special_token(c)) out.has_deepseek_identity = true;
          if (has_non_ds41_special_token(c)) out.has_conflict = true;
        }
      }
    }
    if (out.max_id < 0 || (out.max_id + 1) > Config::kVocabSize) {
      out.vocab_too_large = true;
      out.has_conflict = true;
      out.reason = "tokenizer vocab size (" + std::to_string(out.max_id + 1) +
                   ") exceeds DS41 kVocabSize (" + std::to_string(Config::kVocabSize) + ")";
    } else if (out.has_conflict) {
      out.reason = "conflicting non-DS41 special tokens detected in tokenizer.json";
    } else if (!out.has_deepseek_identity) {
      out.reason = "cannot verify tokenizer.json belongs to DeepSeek-V4.1 (missing DeepSeek special tokens)";
    }
  } catch (const std::exception&) {
    out.parsed = false;
    out.reason = "invalid JSON in tokenizer.json";
  }
  return out;
}

// R8 P1-1, R11 P1-3 & R12 P1-2..P1-4: Unified auto-bind resolver used across ALL DS41 checkpoint formats
// (Case 0 explicit safetensors, Case 1 single `.vxds`, Case 2 VTQ GGUF, Case 3 raw safetensors dir, Case 4 `.vxds` dir)!
std::filesystem::path resolve_ds41_tokenizer_dir(const std::filesystem::path& dir,
                                                 const std::filesystem::path& fallback = {}) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(dir / "tokenizer.json", ec)) {
    const TokenizerJsonVerdict tv = inspect_ds41_tokenizer_json(dir);
    // R13 P1-2 & R15 P1-2/P1-3: Any unparseable, unrecognized-schema, conflicting, or incomplete exported
    // `tokenizer.json` (including `"pre": null` or truncated `merges.txt`) MUST NOT auto-bind `dir`!
    if (!tv.parsed || !tv.recognized_schema || tv.has_conflict) {
      return fallback;
    }
    if (tv.is_exported && !tv.exported_ok) {
      return fallback;
    }
  }
  const Ds41ConfigInspection cfg = inspect_ds41_config_json(dir / "config.json");
  const bool mixed_non_ds41 = cfg.file_exists && (!cfg.json_valid || !cfg.identifies_ds41);
  if (!mixed_non_ds41) {
    return dir;
  }
  if (is_ds41_compatible_tokenizer_dir(dir)) {
    return dir;
  }
  return fallback;
}

}  // namespace

Ds41ConfigInspection inspect_ds41_config_json(const std::filesystem::path& config_path) {
  Ds41ConfigInspection out;
  std::error_code ec;
  if (!std::filesystem::is_regular_file(config_path, ec)) return out;
  out.file_exists = true;
  try {
    const std::string raw = read_small_file_text(config_path, 4ULL << 20);
    const std::string_view sv = strip_utf8_bom_sv(raw);
    if (sv.empty()) return out;
    const auto j = nlohmann::ordered_json::parse(sv.begin(), sv.end());
    if (!j.is_object()) return out;
    out.json_valid = true;
    if (nlohmann_obj_identifies_ds41(j)) {
      out.identifies_ds41 = true;
      return out;
    }
    if (j.contains("text_config") && j["text_config"].is_object() &&
        nlohmann_obj_identifies_ds41(j["text_config"])) {
      out.identifies_ds41 = true;
      return out;
    }
  } catch (const std::exception&) {
    out.json_valid = false;
    out.identifies_ds41 = false;
  }
  return out;
}

bool is_deepseek_v3_pre_name(std::string_view pre) {
  return pre == "deepseek-v3" || pre == "deepseek3";
}

bool is_ds41_vocab_tokenizer_json(const std::filesystem::path& dir, std::string* reason_out) {
  const TokenizerJsonVerdict tv = inspect_ds41_tokenizer_json(dir);
  const bool ok = tv.parsed && (tv.is_exported ? tv.exported_ok : (tv.has_deepseek_identity && !tv.has_conflict && !tv.vocab_too_large));
  if (!ok && reason_out) *reason_out = tv.reason;
  return ok;
}

bool is_ds41_compatible_tokenizer_dir(const std::filesystem::path& dir, std::string* reason_out) {
  std::error_code ec;
  const auto tok_path = dir / "tokenizer.json";
  if (!std::filesystem::is_regular_file(tok_path, ec)) {
    if (reason_out) *reason_out = "tokenizer.json not found";
    return false;
  }

  // R10 P1-2 & R11 P1-4: Inspect ONLY structured token/class fields in `tokenizer_config.json`
  // (`tokenizer_class`, `bos_token`, `eos_token`, `pad_token`, `unk_token`, `additional_special_tokens`,
  // `added_tokens_decoder`), EXPLICITLY EXCLUDING `chat_template` string bodies so a stale Qwen
  // `chat_template` never rejects a genuine DS41 HF tokenizer!
  const auto tcfg_path = dir / "tokenizer_config.json";
  if (std::filesystem::is_regular_file(tcfg_path, ec)) {
    try {
      const std::string raw_tc = read_small_file_text(tcfg_path, 4ULL << 20);
      const std::string_view sv_tc = strip_utf8_bom_sv(raw_tc);
      if (sv_tc.empty()) {
        if (reason_out) *reason_out = "empty tokenizer_config.json";
        return false;
      }
      const auto tcj = nlohmann::json::parse(sv_tc.begin(), sv_tc.end());
      if (!tcj.is_object()) {
        if (reason_out) *reason_out = "tokenizer_config.json is not a JSON object";
        return false;
      }
      if (tcj.contains("tokenizer_class") && tcj["tokenizer_class"].is_string()) {
        const std::string cls = tcj["tokenizer_class"].get<std::string>();
        if (!contains_ci_sv(cls, "deepseek") &&
            (contains_ci_sv(cls, "qwen") || contains_ci_sv(cls, "tekken") ||
             contains_ci_sv(cls, "mistral") || contains_ci_sv(cls, "llama") ||
             contains_ci_sv(cls, "gemma"))) {
          if (reason_out) *reason_out = "non-DS41 tokenizer_class '" + cls + "'";
          return false;
        }
      }
      auto field_has_non_ds41 = [&](const nlohmann::json& v) -> bool {
        if (v.is_string()) return has_non_ds41_special_token(v.get<std::string>());
        if (v.is_object() && v.contains("content") && v["content"].is_string()) {
          return has_non_ds41_special_token(v["content"].get<std::string>());
        }
        return false;
      };
      for (const char* k : {"bos_token", "eos_token", "pad_token", "unk_token"}) {
        if (tcj.contains(k) && field_has_non_ds41(tcj[k])) {
          if (reason_out) *reason_out = std::string("non-DS41 special token in tokenizer_config.json field '") + k + "'";
          return false;
        }
      }
      if (tcj.contains("additional_special_tokens") && tcj["additional_special_tokens"].is_array()) {
        for (const auto& item : tcj["additional_special_tokens"]) {
          if (field_has_non_ds41(item)) {
            if (reason_out) *reason_out = "non-DS41 token in tokenizer_config.json additional_special_tokens";
            return false;
          }
        }
      }
      if (tcj.contains("added_tokens_decoder") && tcj["added_tokens_decoder"].is_object()) {
        for (auto it = tcj["added_tokens_decoder"].begin(); it != tcj["added_tokens_decoder"].end(); ++it) {
          if (field_has_non_ds41(it.value())) {
            if (reason_out) *reason_out = "non-DS41 token in tokenizer_config.json added_tokens_decoder";
            return false;
          }
        }
      }
    } catch (const std::exception&) {
      if (reason_out) *reason_out = "invalid JSON in tokenizer_config.json";
      return false;
    }
  }

  return is_ds41_vocab_tokenizer_json(dir, reason_out);
}

bool is_deepseek_v41_model_path(const std::filesystem::path& path) {
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) return false;

  if (std::filesystem::is_regular_file(path, ec)) {
    const std::string ext = to_lower_ascii(path_u8(path.extension()));
    if (ext == ".vxds" || ext == ".vxengram" || ext == ".vxvis") return true;
    if (ext == ".gguf") {
      const std::string arch = peek_gguf_architecture(path);
      return starts_with(arch, "deepseek_v41");
    }
    if (is_dir_metadata_json_filename(path) || is_safetensors_entrypoint_filename(path)) {
      return is_deepseek_v41_model_path(normalize_existing_dir(path));
    }
    return false;
  }

  if (std::filesystem::is_directory(path, ec)) {
    const std::filesystem::path norm_dir = normalize_existing_dir(path);
    const Ds41ConfigInspection cfg_info = inspect_ds41_config_json(norm_dir / "config.json");
    if (cfg_info.json_valid && cfg_info.identifies_ds41) return true;
    const auto man_txt = read_small_file_text(norm_dir / "manifest.json", 65536);
    if (!man_txt.empty() && man_txt.find("deepseek_v41") != std::string::npos) {
      return true;
    }
    for (const auto& ent : std::filesystem::directory_iterator(norm_dir, ec)) {
      if (!ent.is_regular_file(ec)) continue;
      const std::string fn = to_lower_ascii(path_u8(ent.path().filename()));
      if (ends_with(fn, ".vxds")) return true;
      if (ends_with(fn, ".gguf") && !is_sidecar_gguf_filename(fn)) {
        if (starts_with(peek_gguf_architecture(ent.path()), "deepseek_v41")) return true;
      }
    }
  }
  return false;
}

bool resolve_deepseek_v41_paths(const std::filesystem::path& input_path,
                                ResolvedDs41Paths* out,
                                std::string* err,
                                const ResolveDs41Options& opts) {
  if (!out) return false;
  *out = ResolvedDs41Paths{};
  std::error_code ec;
  if (!std::filesystem::exists(input_path, ec)) {
    if (err) *err = "DeepSeek-V4.1 model path does not exist: " + path_u8(input_path);
    return false;
  }

  const bool raw_is_dir = std::filesystem::is_directory(input_path, ec);
  const bool raw_is_file = !raw_is_dir && std::filesystem::is_regular_file(input_path, ec);
  const bool is_explicit_safetensors = raw_is_file && is_safetensors_entrypoint_filename(input_path);
  const bool is_json_dir_entry = raw_is_file && is_dir_metadata_json_filename(input_path);
  const bool is_dir = raw_is_dir || is_json_dir_entry;
  const std::filesystem::path dir = normalize_existing_dir(input_path);
  const std::filesystem::path norm_input = is_dir ? dir : (dir / input_path.filename());

  out->popularity_path = find_bundled_asset(dir, "VXDS_POPULARITY", "deepseek_v41_popularity_L0_39.bin");
  out->engram_meta_bin_path = find_bundled_asset(dir, "VXDS_ENGRAM_META", "deepseek_v41_engram_meta.bin");

  // Explicit VXDS_ENGRAM_PATH override takes highest priority (even over ambiguous directory sidecars).
  std::filesystem::path explicit_engram_override;
  if (const auto ep = env_path("VXDS_ENGRAM_PATH"); ep.has_value()) {
    if (std::filesystem::exists(*ep, ec)) explicit_engram_override = *ep;
  }
  auto apply_engram_override = [&]() {
    if (!explicit_engram_override.empty()) out->engram_path = explicit_engram_override;
  };

  // Case 0: explicit `model.safetensors.index.json` / `model.safetensors` locks RawSafetensors format
  // (never hijacked by co-located `.gguf` files in the same directory!).
  if (is_explicit_safetensors) {
    out->format = SourceFormat::RawSafetensors;
    out->core_paths.push_back(norm_input);
    if (opts.discover_dspark) out->dspark_path = norm_input;
    if (opts.discover_engram) out->engram_path = norm_input;
    if (opts.discover_vision) out->vision_path = norm_input;
    out->tokenizer_path = resolve_ds41_tokenizer_dir(dir);
    apply_engram_override();
    return true;
  }

  const std::string input_ext = is_dir ? std::string{} : to_lower_ascii(path_u8(norm_input.extension()));

  // Case 1: single `.vxds` file
  if (!is_dir && raw_is_file && input_ext == ".vxds") {
    out->format = SourceFormat::Vxds;
    out->core_paths.push_back(norm_input);
    out->tokenizer_path = resolve_ds41_tokenizer_dir(dir);
    const std::vector<std::string> own_cores = {core_stem_lower_from_path(norm_input)};
    const std::vector<std::string> other_cores = collect_other_core_stems_lower(dir, out->core_paths, SourceFormat::Vxds);
    std::vector<std::filesystem::path> engram_hits, vision_hits, dspark_hits;
    for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
      if (!ent.is_regular_file(ec)) continue;
      const auto p = ent.path();
      const std::string fn = to_lower_ascii(path_u8(p.filename()));
      if (ends_with(fn, ".vxengram")) engram_hits.push_back(p);
      else if (ends_with(fn, ".vxvis")) vision_hits.push_back(p);
      else if (ends_with(fn, ".vxds") && fn.find("dspark") != std::string::npos && p != norm_input) dspark_hits.push_back(p);
    }
    if (opts.discover_engram) {
      if (explicit_engram_override.empty()) {
        if (!pick_unambiguous_sidecar(engram_hits, own_cores, other_cores, "Engram", dir, &out->engram_path, err)) return false;
      } else {
        out->engram_path = explicit_engram_override;
      }
    }
    if (opts.discover_vision) {
      if (!pick_unambiguous_sidecar(vision_hits, own_cores, other_cores, "Vision", dir, &out->vision_path, err)) return false;
    }
    if (opts.discover_dspark) {
      if (!pick_unambiguous_sidecar(dspark_hits, own_cores, other_cores, "DSpark", dir, &out->dspark_path, err)) return false;
    }
    return true;
  }

  // Case 2: `.gguf` file or directory (including `config.json`/`manifest.json`) containing VTQ `.gguf` shards
  if (is_dir || input_ext == ".gguf") {
    std::vector<std::filesystem::path> gguf_shards;
    if (!resolve_core_gguf_shards(norm_input, dir, is_dir, &gguf_shards, err)) {
      return false;
    }
    if (!gguf_shards.empty()) {
      out->format = SourceFormat::VtqGguf;
      out->core_paths = std::move(gguf_shards);
      const std::vector<std::string> own_cores = {core_stem_lower_from_path(out->core_paths.front())};
      const std::vector<std::string> other_cores = collect_other_core_stems_lower(dir, out->core_paths, SourceFormat::VtqGguf);
      if (opts.discover_dspark) {
        if (!find_sidecar_gguf(dir, {"dspark"}, out->core_paths, own_cores, other_cores, "DSpark", &out->dspark_path, err)) return false;
      }
      if (opts.discover_engram) {
        if (explicit_engram_override.empty()) {
          if (!find_sidecar_gguf(dir, {"engram"}, out->core_paths, own_cores, other_cores, "Engram", &out->engram_path, err)) return false;
        } else {
          out->engram_path = explicit_engram_override;
        }
      }
      if (opts.discover_vision) {
        if (!find_sidecar_gguf(dir, {"vision", "mmproj"}, out->core_paths, own_cores, other_cores, "Vision", &out->vision_path, err)) return false;
      }
      if (std::filesystem::is_regular_file(dir / "tokenizer.json", ec)) {
        out->tokenizer_path = resolve_ds41_tokenizer_dir(dir, out->core_paths.front());
      } else {
        out->tokenizer_path = out->core_paths.front();
      }
      return true;
    }
  }

  // Case 3: 0-Conversion Raw HuggingFace Safetensors directory
  // R7 P1-2: Only select RawSafetensors for directory resolution when `config.json` structurally belongs to DS41
  // (never hijacking a co-located Qwen / DeepSeek-V3 `model.safetensors` over a valid DS41 `core.vxds`!).
  if ((std::filesystem::is_regular_file(dir / "model.safetensors.index.json", ec) ||
       std::filesystem::is_regular_file(dir / "model.safetensors", ec)) &&
      config_json_allows_ds41_raw_safetensors(dir)) {
    const std::filesystem::path st_entry =
        std::filesystem::is_regular_file(dir / "model.safetensors.index.json", ec)
            ? (dir / "model.safetensors.index.json")
            : (dir / "model.safetensors");
    out->format = SourceFormat::RawSafetensors;
    out->core_paths.push_back(st_entry);
    if (opts.discover_dspark) out->dspark_path = st_entry;
    if (opts.discover_engram) out->engram_path = st_entry;
    if (opts.discover_vision) out->vision_path = st_entry;
    out->tokenizer_path = resolve_ds41_tokenizer_dir(dir);
    apply_engram_override();
    return true;
  }

  // Case 4: directory with `.vxds` shards (all core shards merge into one checkpoint -> all their stems are owned)
  if (std::filesystem::is_directory(dir, ec)) {
    std::vector<std::filesystem::path> vxds_cores, engram_hits, vision_hits, dspark_hits;
    for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
      if (!ent.is_regular_file(ec)) continue;
      const auto p = ent.path();
      const std::string fn = to_lower_ascii(path_u8(p.filename()));
      if (ends_with(fn, ".vxengram")) engram_hits.push_back(p);
      else if (ends_with(fn, ".vxvis")) vision_hits.push_back(p);
      else if (ends_with(fn, ".vxds")) {
        if (fn.find("dspark") != std::string::npos) dspark_hits.push_back(p);
        else vxds_cores.push_back(p);
      }
    }
    if (!vxds_cores.empty()) {
      std::sort(vxds_cores.begin(), vxds_cores.end());
      std::vector<std::string> own_cores;
      own_cores.reserve(vxds_cores.size());
      for (const auto& vc : vxds_cores) {
        const std::string st = core_stem_lower_from_path(vc);
        if (!st.empty()) own_cores.push_back(st);
      }
      std::sort(own_cores.begin(), own_cores.end());
      own_cores.erase(std::unique(own_cores.begin(), own_cores.end()), own_cores.end());
      out->format = SourceFormat::Vxds;
      out->core_paths = std::move(vxds_cores);
      const std::vector<std::string> other_cores = collect_other_core_stems_lower(dir, out->core_paths, SourceFormat::Vxds);
      out->tokenizer_path = resolve_ds41_tokenizer_dir(dir);
      if (opts.discover_engram) {
        if (explicit_engram_override.empty()) {
          if (!pick_unambiguous_sidecar(engram_hits, own_cores, other_cores, "Engram", dir, &out->engram_path, err)) return false;
        } else {
          out->engram_path = explicit_engram_override;
        }
      }
      if (opts.discover_vision) {
        if (!pick_unambiguous_sidecar(vision_hits, own_cores, other_cores, "Vision", dir, &out->vision_path, err)) return false;
      }
      if (opts.discover_dspark) {
        if (!pick_unambiguous_sidecar(dspark_hits, own_cores, other_cores, "DSpark", dir, &out->dspark_path, err)) return false;
      }
      return true;
    }
  }

  if (err) *err = "Could not detect DeepSeek-V4.1 checkpoint format in: " + path_u8(input_path);
  return false;
}

VxdsShard::~VxdsShard() { close(); }

VxdsShard::VxdsShard(VxdsShard&& o) noexcept
    : path_(std::move(o.path_)),
      format_(o.format_),
      kind_(o.kind_),
      meta_json_(std::move(o.meta_json_)),
      tensors_(std::move(o.tensors_)),
      index_(std::move(o.index_)),
      base_(o.base_),
      size_(o.size_),
      fd_(o.fd_),
      win_file_(o.win_file_),
      win_map_(o.win_map_),
      extras_(std::move(o.extras_)),
      meta_blob_(std::move(o.meta_blob_)),
      expected_split_count_(o.expected_split_count_),
      seen_split_nos_(std::move(o.seen_split_nos_)) {
  o.base_ = nullptr;
  o.size_ = 0;
  o.fd_ = -1;
  o.win_file_ = nullptr;
  o.win_map_ = nullptr;
  o.extras_.clear();
  o.expected_split_count_ = 0;
  o.seen_split_nos_.clear();
}

VxdsShard& VxdsShard::operator=(VxdsShard&& o) noexcept {
  if (this != &o) {
    close();
    path_ = std::move(o.path_);
    format_ = o.format_;
    kind_ = o.kind_;
    meta_json_ = std::move(o.meta_json_);
    tensors_ = std::move(o.tensors_);
    index_ = std::move(o.index_);
    base_ = o.base_;
    size_ = o.size_;
    fd_ = o.fd_;
    win_file_ = o.win_file_;
    win_map_ = o.win_map_;
    extras_ = std::move(o.extras_);
    meta_blob_ = std::move(o.meta_blob_);
    expected_split_count_ = o.expected_split_count_;
    seen_split_nos_ = std::move(o.seen_split_nos_);
    o.base_ = nullptr;
    o.size_ = 0;
    o.fd_ = -1;
    o.win_file_ = nullptr;
    o.win_map_ = nullptr;
    o.extras_.clear();
    o.expected_split_count_ = 0;
    o.seen_split_nos_.clear();
  }
  return *this;
}

void VxdsShard::unmap_one(ExtraMapping* em) {
  if (!em) return;
#if defined(__linux__)
  if (em->base != nullptr) ::munmap(em->base, static_cast<size_t>(em->size));
  if (em->fd >= 0) ::close(em->fd);
#elif defined(_WIN32)
  if (em->base != nullptr) ::UnmapViewOfFile(em->base);
  if (em->win_map != nullptr) ::CloseHandle(static_cast<HANDLE>(em->win_map));
  if (em->win_file != nullptr && em->win_file != INVALID_HANDLE_VALUE) {
    ::CloseHandle(static_cast<HANDLE>(em->win_file));
  }
#else
  delete[] em->base;
#endif
  em->base = nullptr;
  em->size = 0;
  em->fd = -1;
  em->win_file = nullptr;
  em->win_map = nullptr;
}

void VxdsShard::close() {
  for (auto& em : extras_) unmap_one(&em);
  extras_.clear();
  ExtraMapping prim{base_, size_, fd_, win_file_, win_map_};
  unmap_one(&prim);
  base_ = nullptr;
  size_ = 0;
  fd_ = -1;
  win_file_ = nullptr;
  win_map_ = nullptr;
  tensors_.clear();
  index_.clear();
  meta_json_.clear();
  meta_blob_.clear();
  expected_split_count_ = 0;
  seen_split_nos_.clear();
  kind_ = ShardKind::Unknown;
  format_ = SourceFormat::Unknown;
}

bool VxdsShard::map_file_ro(const std::filesystem::path& p, ExtraMapping* out, std::string* err) {
  *out = ExtraMapping{};
#if defined(__linux__)
  const int fd = ::open(p.c_str(), O_RDONLY);
  if (fd < 0) {
    if (err) *err = "open() failed for " + path_u8(p);
    return false;
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size < 24) {
    if (err) *err = "fstat() failed or file too small: " + path_u8(p);
    ::close(fd);
    return false;
  }
  const uint64_t sz = static_cast<uint64_t>(st.st_size);
  void* ptr = ::mmap(nullptr, static_cast<size_t>(sz), PROT_READ, MAP_PRIVATE, fd, 0);
  if (ptr == MAP_FAILED) {
    if (err) *err = "mmap() failed for " + path_u8(p);
    ::close(fd);
    return false;
  }
  out->base = static_cast<uint8_t*>(ptr);
  out->size = sz;
  out->fd = fd;
  return true;
#elif defined(_WIN32)
  const HANDLE hfile = ::CreateFileW(
      p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
      nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (hfile == INVALID_HANDLE_VALUE) {
    if (err) *err = "CreateFileW() failed for " + path_u8(p);
    return false;
  }
  LARGE_INTEGER fsz{};
  if (!::GetFileSizeEx(hfile, &fsz) || fsz.QuadPart < 24) {
    if (err) *err = "GetFileSizeEx() failed or file too small: " + path_u8(p);
    ::CloseHandle(hfile);
    return false;
  }
  const HANDLE hmap = ::CreateFileMappingW(hfile, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (hmap == nullptr) {
    if (err) *err = "CreateFileMappingW() failed for " + path_u8(p);
    ::CloseHandle(hfile);
    return false;
  }
  void* ptr = ::MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0);
  if (ptr == nullptr) {
    if (err) *err = "MapViewOfFile() failed for " + path_u8(p);
    ::CloseHandle(hmap);
    ::CloseHandle(hfile);
    return false;
  }
  out->base = static_cast<uint8_t*>(ptr);
  out->size = static_cast<uint64_t>(fsz.QuadPart);
  out->fd = -1;
  out->win_file = static_cast<void*>(hfile);
  out->win_map = static_cast<void*>(hmap);
  return true;
#else
  std::ifstream ifs(p, std::ios::binary | std::ios::ate);
  if (!ifs) {
    if (err) *err = "ifstream open failed: " + path_u8(p);
    return false;
  }
  const auto sz = ifs.tellg();
  if (sz < 24) {
    if (err) *err = "file too small: " + path_u8(p);
    return false;
  }
  out->size = static_cast<uint64_t>(sz);
  out->base = new uint8_t[out->size];
  out->fd = -1;
  ifs.seekg(0);
  if (!ifs.read(reinterpret_cast<char*>(out->base), static_cast<std::streamsize>(out->size))) {
    if (err) *err = "read failed: " + path_u8(p);
    delete[] out->base;
    out->base = nullptr;
    out->size = 0;
    return false;
  }
  return true;
#endif
}

void VxdsShard::add_tensor_if_absent(TensorView&& tv) {
  if (index_.find(tv.name) != index_.end()) return;
  const size_t idx = tensors_.size();
  tensors_.push_back(std::move(tv));
  index_[tensors_[idx].name] = idx;
}

bool VxdsShard::add_tensor_unique(TensorView&& tv, const std::filesystem::path& src_path, std::string* err) {
  if (index_.find(tv.name) != index_.end()) {
    if (err) {
      *err = "duplicate tensor '" + tv.name + "' in shard '" + path_u8(src_path) + "'";
    }
    return false;
  }
  const size_t idx = tensors_.size();
  tensors_.push_back(std::move(tv));
  index_[tensors_[idx].name] = idx;
  return true;
}

void VxdsShard::add_tensor_override(TensorView&& tv, std::vector<std::pair<size_t, TensorView>>* saved_overrides) {
  auto it = index_.find(tv.name);
  if (it != index_.end()) {
    const size_t idx = it->second;
    if (saved_overrides) {
      saved_overrides->emplace_back(idx, tensors_[idx]);
    }
    tensors_[idx] = std::move(tv);
    return;
  }
  const size_t idx = tensors_.size();
  tensors_.push_back(std::move(tv));
  index_[tensors_[idx].name] = idx;
}

bool VxdsShard::parse_vxds_mapping(const ExtraMapping& em, const std::filesystem::path& p, bool is_primary, std::string* err,
                                   bool allow_override) {
  if (em.size < sizeof(FileHeader)) {
    if (err) *err = "VXDS file too small: " + path_u8(p);
    return false;
  }
  FileHeader hdr{};
  std::memcpy(&hdr, em.base, sizeof(FileHeader));
  if (std::memcmp(hdr.magic, kVxdsMagic, 8) != 0 || hdr.version != kVxdsVersion) {
    if (err) *err = "invalid VXDS header magic/version in " + path_u8(p);
    return false;
  }
  if (hdr.total_file_bytes > em.size ||
      sizeof(FileHeader) + hdr.json_len > em.size ||
      hdr.toc_offset + hdr.n_tensors * sizeof(TensorDesc) > em.size) {
    if (err) *err = "corrupt VXDS offsets in " + path_u8(p);
    return false;
  }
  const size_t prev_count = tensors_.size();
  std::vector<std::pair<size_t, TensorView>> saved_overrides;
  auto rollback = [&]() {
    for (size_t i = prev_count; i < tensors_.size(); ++i) {
      index_.erase(tensors_[i].name);
    }
    tensors_.resize(prev_count);
    for (auto it = saved_overrides.rbegin(); it != saved_overrides.rend(); ++it) {
      tensors_[it->first] = std::move(it->second);
    }
  };
  tensors_.reserve(tensors_.size() + static_cast<size_t>(hdr.n_tensors));
  index_.reserve(index_.size() + static_cast<size_t>(hdr.n_tensors) * 2);
  const auto* descs = reinterpret_cast<const TensorDesc*>(em.base + hdr.toc_offset);
  for (uint64_t i = 0; i < hdr.n_tensors; ++i) {
    const TensorDesc& d = descs[i];
    if (d.data_offset + d.nbytes > em.size) {
      rollback();
      if (err) *err = "tensor out of bounds: " + std::string(d.name);
      return false;
    }
    TensorView v{};
    v.name = std::string(d.name, strnlen(d.name, sizeof(d.name)));
    v.dtype = static_cast<DType>(d.dtype);
    v.ndim = d.ndim;
    for (int j = 0; j < 4; ++j) v.shape[j] = d.shape[j];
    v.file_offset = d.data_offset;
    v.nbytes = d.nbytes;
    v.ptr = em.base + d.data_offset;
    v.fd = em.fd;
    if (allow_override) {
      add_tensor_override(std::move(v), &saved_overrides);
    } else if (!add_tensor_unique(std::move(v), p, err)) {
      rollback();
      return false;
    }
  }
  if (is_primary) {
    format_ = SourceFormat::Vxds;
    kind_ = static_cast<ShardKind>(hdr.shard_kind);
    meta_json_.assign(reinterpret_cast<const char*>(em.base + sizeof(FileHeader)), static_cast<size_t>(hdr.json_len));
  }
  return true;
}

bool VxdsShard::parse_gguf_mapping(const ExtraMapping& em, const std::filesystem::path& p, bool is_primary, std::string* err,
                                   bool allow_override) {
  if (em.size < 24 || std::memcmp(em.base, "GGUF", 4) != 0) {
    if (err) *err = "invalid GGUF magic in " + path_u8(p);
    return false;
  }
  uint32_t ver = 0;
  uint64_t n_tensors = 0, n_kv = 0;
  std::memcpy(&ver, em.base + 4, 4);
  std::memcpy(&n_tensors, em.base + 8, 8);
  std::memcpy(&n_kv, em.base + 16, 8);
  if ((ver != 2 && ver != 3) || n_tensors > (1ULL << 22) || n_kv > (1ULL << 20)) {
    if (err) *err = "unsupported GGUF version/counts in " + path_u8(p);
    return false;
  }

  uint64_t cur = 24;
  auto need = [&](uint64_t b) -> bool { return cur + b <= em.size; };
  auto r_u8 = [&](uint8_t* out) -> bool {
    if (!need(1)) return false;
    *out = em.base[cur++];
    return true;
  };
  auto r_i8 = [&](int8_t* out) -> bool {
    if (!need(1)) return false;
    *out = static_cast<int8_t>(em.base[cur++]);
    return true;
  };
  auto r_u16 = [&](uint16_t* out) -> bool {
    if (!need(2)) return false;
    std::memcpy(out, em.base + cur, 2);
    cur += 2;
    return true;
  };
  auto r_i16 = [&](int16_t* out) -> bool {
    if (!need(2)) return false;
    std::memcpy(out, em.base + cur, 2);
    cur += 2;
    return true;
  };
  auto r_u32 = [&](uint32_t* out) -> bool {
    if (!need(4)) return false;
    std::memcpy(out, em.base + cur, 4);
    cur += 4;
    return true;
  };
  auto r_i32 = [&](int32_t* out) -> bool {
    if (!need(4)) return false;
    std::memcpy(out, em.base + cur, 4);
    cur += 4;
    return true;
  };
  auto r_u64 = [&](uint64_t* out) -> bool {
    if (!need(8)) return false;
    std::memcpy(out, em.base + cur, 8);
    cur += 8;
    return true;
  };
  auto r_i64 = [&](int64_t* out) -> bool {
    if (!need(8)) return false;
    std::memcpy(out, em.base + cur, 8);
    cur += 8;
    return true;
  };
  auto r_u32_kv = [&](uint32_t vt, uint32_t* out) -> bool {
    switch (vt) {
      case 0: { uint8_t v = 0; if (!r_u8(&v)) return false; *out = v; return true; }
      case 1: { int8_t v = 0; if (!r_i8(&v) || v < 0) return false; *out = static_cast<uint32_t>(v); return true; }
      case 2: { uint16_t v = 0; if (!r_u16(&v)) return false; *out = v; return true; }
      case 3: { int16_t v = 0; if (!r_i16(&v) || v < 0) return false; *out = static_cast<uint32_t>(v); return true; }
      case 4: return r_u32(out);
      case 5: { int32_t v = 0; if (!r_i32(&v) || v < 0) return false; *out = static_cast<uint32_t>(v); return true; }
      case 10: { uint64_t v = 0; if (!r_u64(&v) || v > 0xFFFFFFFFULL) return false; *out = static_cast<uint32_t>(v); return true; }
      case 11: { int64_t v = 0; if (!r_i64(&v) || v < 0 || v > 0xFFFFFFFFLL) return false; *out = static_cast<uint32_t>(v); return true; }
      default: return false;
    }
  };
  auto r_str = [&](std::string* out) -> bool {
    uint64_t len = 0;
    if (!r_u64(&len) || !need(len)) return false;
    out->assign(reinterpret_cast<const char*>(em.base + cur), static_cast<size_t>(len));
    cur += len;
    return true;
  };
  auto skip_val = [&](auto& self, uint32_t vt) -> bool {
    switch (vt) {
      case 0: case 1: case 7: if (!need(1)) return false; cur += 1; return true;
      case 2: case 3: if (!need(2)) return false; cur += 2; return true;
      case 4: case 5: case 6: if (!need(4)) return false; cur += 4; return true;
      case 10: case 11: case 12: if (!need(8)) return false; cur += 8; return true;
      case 8: {
        uint64_t len = 0;
        if (!r_u64(&len) || !need(len)) return false;
        cur += len;
        return true;
      }
      case 9: {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!r_u32(&et) || !r_u64(&cnt)) return false;
        if (et == 0 || et == 1 || et == 7) { if (!need(cnt)) return false; cur += cnt; return true; }
        if (et == 2 || et == 3) { if (!need(cnt * 2)) return false; cur += cnt * 2; return true; }
        if (et == 4 || et == 5 || et == 6) { if (!need(cnt * 4)) return false; cur += cnt * 4; return true; }
        if (et >= 10 && et <= 12) { if (!need(cnt * 8)) return false; cur += cnt * 8; return true; }
        for (uint64_t i = 0; i < cnt; ++i) {
          if (!self(self, et)) return false;
        }
        return true;
      }
      default: return false;
    }
  };

  uint64_t alignment = 32;
  std::string arch;
  bool has_split_no = false;
  uint32_t split_no = 0;
  bool has_split_count = false;
  uint32_t split_count = 0;
  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string k;
    uint32_t vt = 0;
    if (!r_str(&k) || !r_u32(&vt)) {
      if (err) *err = "corrupt GGUF KV header in " + path_u8(p);
      return false;
    }
    if (k == "general.alignment" && vt == 4) {
      uint32_t al = 32;
      if (!r_u32(&al)) return false;
      if (al > 0 && (al & (al - 1)) == 0) alignment = al;
      continue;
    }
    if (k == "general.architecture" && vt == 8) {
      if (!r_str(&arch)) return false;
      continue;
    }
    if (k == "split.no") {
      if (!r_u32_kv(vt, &split_no)) {
        if (err) *err = "invalid GGUF split.no KV in " + path_u8(p);
        return false;
      }
      has_split_no = true;
      continue;
    }
    if (k == "split.count") {
      if (!r_u32_kv(vt, &split_count)) {
        if (err) *err = "invalid GGUF split.count KV in " + path_u8(p);
        return false;
      }
      has_split_count = true;
      continue;
    }
    if (!skip_val(skip_val, vt)) {
      if (err) *err = "unsupported GGUF KV value in " + path_u8(p);
      return false;
    }
  }

  // Validate DeepSeek-V4.1 architecture and split shard metadata consistency
  if (!arch.empty() && !starts_with(arch, "deepseek_v41")) {
    if (err) {
      *err = "incompatible GGUF general.architecture '" + arch + "' in " + path_u8(p) +
             " (expected deepseek_v41*)";
    }
    return false;
  }
  if (has_split_count && split_count == 0u) {
    if (err) *err = "invalid GGUF split.count=0 in " + path_u8(p);
    return false;
  }
  if (has_split_no && has_split_count && split_no >= split_count) {
    if (err) {
      *err = "invalid GGUF split.no=" + std::to_string(split_no) +
             " >= split.count=" + std::to_string(split_count) + " in " + path_u8(p);
    }
    return false;
  }
  GgufSplitName fn_sp{};
  const bool fn_is_split = parse_gguf_split_filename(path_u8(p.filename()), &fn_sp);
  if (fn_is_split) {
    if (has_split_count && split_count != fn_sp.shard_cnt) {
      if (err) {
        *err = "GGUF split.count mismatch in " + path_u8(p) + ": header has " +
               std::to_string(split_count) + ", filename expects " + std::to_string(fn_sp.shard_cnt);
      }
      return false;
    }
    if (has_split_no && (split_no + 1u) != fn_sp.shard_no_1) {
      if (err) {
        *err = "GGUF split.no mismatch in " + path_u8(p) + ": header has " +
               std::to_string(split_no) + ", filename expects " + std::to_string(fn_sp.shard_no_1 - 1u);
      }
      return false;
    }
  }

  const uint32_t eff_split_count = has_split_count ? split_count : (fn_is_split ? fn_sp.shard_cnt : 0u);
  const bool eff_has_split_no = has_split_no || fn_is_split;
  const uint32_t eff_split_no = has_split_no ? split_no : (fn_is_split ? (fn_sp.shard_no_1 - 1u) : 0u);
  if (!is_primary && !allow_override) {
    if (expected_split_count_ > 0u && eff_split_count > 0u && eff_split_count != expected_split_count_) {
      if (err) {
        *err = "GGUF split.count mismatch across shards in " + path_u8(p) + ": got " +
               std::to_string(eff_split_count) + ", expected " + std::to_string(expected_split_count_);
      }
      return false;
    }
    if (expected_split_count_ > 0u && eff_has_split_no) {
      if (eff_split_no >= expected_split_count_) {
        if (err) {
          *err = "GGUF split.no " + std::to_string(eff_split_no) + " out of range for split.count=" +
                 std::to_string(expected_split_count_) + " in " + path_u8(p);
        }
        return false;
      }
      if (seen_split_nos_.size() == expected_split_count_ && seen_split_nos_[eff_split_no] != 0u) {
        if (err) {
          *err = "duplicate GGUF split.no " + std::to_string(eff_split_no) + " in " + path_u8(p);
        }
        return false;
      }
    }
  }

  struct RawGgufTensor {
    std::string name;
    uint32_t nd = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    uint32_t gtype = 0;
    uint64_t rel_off = 0;
  };
  std::vector<RawGgufTensor> raw(static_cast<size_t>(n_tensors));
  for (uint64_t i = 0; i < n_tensors; ++i) {
    auto& rt = raw[static_cast<size_t>(i)];
    if (!r_str(&rt.name) || !r_u32(&rt.nd) || rt.nd == 0 || rt.nd > 4) {
      if (err) *err = "corrupt GGUF tensor TOC in " + path_u8(p);
      return false;
    }
    for (uint32_t d = 0; d < rt.nd; ++d) {
      if (!r_u64(&rt.ne[d])) return false;
    }
    if (!r_u32(&rt.gtype) || !r_u64(&rt.rel_off)) return false;
  }

  const uint64_t data_base = (cur + alignment - 1) & ~(alignment - 1);
  if (data_base > em.size) {
    if (err) *err = "GGUF data_base exceeds file size in " + path_u8(p);
    return false;
  }

  const size_t prev_count = tensors_.size();
  std::vector<std::pair<size_t, TensorView>> saved_overrides;
  auto rollback = [&]() {
    for (size_t i = prev_count; i < tensors_.size(); ++i) {
      index_.erase(tensors_[i].name);
    }
    tensors_.resize(prev_count);
    for (auto it = saved_overrides.rbegin(); it != saved_overrides.rend(); ++it) {
      tensors_[it->first] = std::move(it->second);
    }
  };

  for (const auto& rt : raw) {
    DType dt = DType::F32;
    uint64_t blk = 1, bbytes = 4;
    if (!gguf_type_layout(rt.gtype, rt.name, &dt, &blk, &bbytes)) {
      rollback();
      if (err) *err = "unsupported GGUF tensor type " + std::to_string(rt.gtype) + " on " + rt.name;
      return false;
    }
    if (rt.ne[0] % blk != 0) {
      rollback();
      if (err) *err = "GGUF ne[0] not divisible by block size on " + rt.name;
      return false;
    }
    const uint64_t row_bytes = (rt.ne[0] / blk) * bbytes;
    const uint64_t total_bytes = row_bytes * rt.ne[1] * rt.ne[2] * rt.ne[3];
    const uint64_t abs_off = data_base + rt.rel_off;
    if (abs_off + total_bytes > em.size) {
      rollback();
      if (err) *err = "GGUF tensor payload out of bounds on " + rt.name;
      return false;
    }

    std::string exp_prefix, exp_wtag;
    std::string cname = canonicalize_gguf_name(rt.name, &exp_prefix, &exp_wtag);
    if (!exp_wtag.empty()) {
      // 3D stacked routed expert tensor: ne = [K, N, E] -> slice zero-copy into E [N, K] 2D TensorViews!
      if (rt.nd != 3 || rt.ne[2] == 0) {
        rollback();
        if (err) *err = "expected 3D GGUF expert tensor on " + rt.name;
        return false;
      }
      const uint64_t n_exp = rt.ne[2];
      const uint64_t per_exp_bytes = row_bytes * rt.ne[1];
      tensors_.reserve(tensors_.size() + static_cast<size_t>(n_exp));
      for (uint64_t e = 0; e < n_exp; ++e) {
        TensorView v{};
        v.name = exp_prefix + std::to_string(e) + "." + exp_wtag + ".weight";
        v.dtype = dt;
        v.ndim = 2;
        v.shape[0] = static_cast<int64_t>(rt.ne[1]);  // N (rows)
        v.shape[1] = static_cast<int64_t>(rt.ne[0]);  // K (cols)
        v.shape[2] = 1;
        v.shape[3] = 1;
        v.file_offset = abs_off + e * per_exp_bytes;
        v.nbytes = per_exp_bytes;
        v.ptr = em.base + v.file_offset;
        v.fd = em.fd;
        if (allow_override) {
          add_tensor_override(std::move(v), &saved_overrides);
        } else if (!add_tensor_unique(std::move(v), p, err)) {
          rollback();
          return false;
        }
      }
      continue;
    }

    TensorView v{};
    v.name = std::move(cname);
    v.dtype = dt;
    v.ndim = rt.nd;
    // Reverse GGUF ne[0..nd-1] -> logical PyTorch/Safetensors row-major shape[0..nd-1]
    for (uint32_t d = 0; d < rt.nd; ++d) {
      v.shape[d] = static_cast<int64_t>(rt.ne[rt.nd - 1 - d]);
    }
    v.file_offset = abs_off;
    v.nbytes = total_bytes;
    v.ptr = em.base + abs_off;
    v.fd = em.fd;
    if (allow_override) {
      add_tensor_override(std::move(v), &saved_overrides);
    } else if (!add_tensor_unique(std::move(v), p, err)) {
      rollback();
      return false;
    }
  }

  if (is_primary) {
    format_ = SourceFormat::VtqGguf;
    if (arch == "deepseek_v41_engram") kind_ = ShardKind::EngramTables;
    else if (arch == "deepseek_v41_dspark") kind_ = ShardKind::DsparkDraft;
    else if (arch == "deepseek_v41_vision") kind_ = ShardKind::VisionTower;
    else kind_ = ShardKind::FullSingleNode;
    expected_split_count_ = eff_split_count;
    seen_split_nos_.clear();
    if (eff_split_count > 0u && eff_has_split_no && eff_split_no < eff_split_count) {
      seen_split_nos_.assign(eff_split_count, 0u);
      seen_split_nos_[eff_split_no] = 1u;
    }
  } else if (!allow_override) {
    if (expected_split_count_ == 0u && eff_split_count > 0u) {
      expected_split_count_ = eff_split_count;
      seen_split_nos_.assign(eff_split_count, 0u);
    }
    if (expected_split_count_ > 0u && eff_has_split_no && eff_split_no < seen_split_nos_.size()) {
      seen_split_nos_[eff_split_no] = 1u;
    }
  }
  return true;
}

bool VxdsShard::attach_engram_meta_bin(const std::filesystem::path& meta_bin_path, std::string* err) {
  constexpr size_t kMapBytes = static_cast<size_t>(Config::kVocabSize) * sizeof(int32_t);  // 517,120
  constexpr size_t kPrimesBytes = 2 * 3 * 8 * sizeof(int64_t);                              // 384
  constexpr size_t kOffsetsBytes = 2 * 24 * sizeof(int64_t);                                // 384
  constexpr size_t kMultsBytes = 2 * 4 * sizeof(int64_t);                                   // 64
  constexpr size_t kTotalMetaBytes = kMapBytes + kPrimesBytes + kOffsetsBytes + kMultsBytes; // 517,952

  std::ifstream ifs(meta_bin_path, std::ios::binary);
  if (!ifs) {
    if (err) *err = "failed to open bundled engram metadata: " + path_u8(meta_bin_path);
    return false;
  }
  meta_blob_.resize(kTotalMetaBytes);
  if (!ifs.read(reinterpret_cast<char*>(meta_blob_.data()), static_cast<std::streamsize>(kTotalMetaBytes))) {
    if (err) *err = "corrupt/truncated engram metadata bin: " + path_u8(meta_bin_path);
    meta_blob_.clear();
    return false;
  }

  auto reg = [&](const char* name, DType dt, uint32_t nd, int64_t s0, int64_t s1, int64_t s2, size_t off, size_t nb) {
    TensorView v{};
    v.name = name;
    v.dtype = dt;
    v.ndim = nd;
    v.shape[0] = s0;
    v.shape[1] = s1;
    v.shape[2] = s2;
    v.shape[3] = 1;
    v.file_offset = 0;
    v.nbytes = nb;
    v.ptr = meta_blob_.data() + off;
    v.fd = -1;
    add_tensor_if_absent(std::move(v));
  };
  reg("engram.meta.token_map", DType::I32, 1, Config::kVocabSize, 1, 1, 0, kMapBytes);
  reg("engram.meta.primes", DType::I64, 3, 2, 3, 8, kMapBytes, kPrimesBytes);
  reg("engram.meta.offsets", DType::I64, 2, 2, 24, 1, kMapBytes + kPrimesBytes, kOffsetsBytes);
  reg("engram.meta.multipliers", DType::I64, 2, 2, 4, 1, kMapBytes + kPrimesBytes + kOffsetsBytes, kMultsBytes);
  return true;
}

bool VxdsShard::open_gguf(const std::filesystem::path& path, std::string* err) {
  close();
  path_ = path;
  ExtraMapping em{};
  if (!map_file_ro(path, &em, err)) return false;
  base_ = em.base;
  size_ = em.size;
  fd_ = em.fd;
  win_file_ = em.win_file;
  win_map_ = em.win_map;
  if (!parse_gguf_mapping(em, path, true, err)) {
    close();
    return false;
  }
  return true;
}

bool VxdsShard::open_extra_gguf(const std::filesystem::path& path, std::string* err, bool allow_override) {
  ExtraMapping em{};
  if (!map_file_ro(path, &em, err)) return false;
  if (!parse_gguf_mapping(em, path, false, err, allow_override)) {
    unmap_one(&em);
    return false;
  }
  extras_.push_back(em);
  return true;
}

bool VxdsShard::open_safetensors_dir(const std::filesystem::path& dir_or_entry_path,
                                     const std::filesystem::path& engram_meta_bin_opt,
                                     std::string* err) {
  close();
  path_ = dir_or_entry_path;
  format_ = SourceFormat::RawSafetensors;
  kind_ = ShardKind::FullSingleNode;

  std::error_code ec;
  std::vector<std::filesystem::path> st_files;
  std::filesystem::path base_dir;
  std::filesystem::path idx_to_parse;

  if (std::filesystem::is_regular_file(dir_or_entry_path, ec)) {
    base_dir = normalize_existing_dir(dir_or_entry_path);
    const std::string fn = to_lower_ascii(path_u8(dir_or_entry_path.filename()));
    if (fn == "model.safetensors.index.json" || ends_with(fn, ".safetensors.index.json")) {
      idx_to_parse = dir_or_entry_path;
    } else if (ends_with(fn, ".safetensors")) {
      st_files.push_back(dir_or_entry_path);
    } else {
      if (err) *err = "unsupported safetensors entrypoint file: " + path_u8(dir_or_entry_path);
      return false;
    }
  } else if (std::filesystem::is_directory(dir_or_entry_path, ec)) {
    base_dir = normalize_existing_dir(dir_or_entry_path);
    const auto auto_idx = base_dir / "model.safetensors.index.json";
    const auto auto_single = base_dir / "model.safetensors";
    if (std::filesystem::is_regular_file(auto_idx, ec)) {
      idx_to_parse = auto_idx;
    } else if (std::filesystem::is_regular_file(auto_single, ec)) {
      st_files.push_back(auto_single);
    } else {
      if (err) *err = "no model.safetensors.index.json or model.safetensors found in " + path_u8(dir_or_entry_path);
      return false;
    }
  } else {
    if (err) *err = "safetensors path does not exist: " + path_u8(dir_or_entry_path);
    return false;
  }

  if (!idx_to_parse.empty()) {
    const std::string txt = read_small_file_text(idx_to_parse, 32ULL << 20);
    if (txt.empty()) {
      if (err) *err = "failed to read " + path_u8(idx_to_parse);
      return false;
    }
    JsonCur cur{txt.data(), txt.data() + txt.size()};
    cur.skip_bom();
    if (!cur.consume('{')) {
      if (err) *err = "invalid JSON in " + path_u8(idx_to_parse);
      return false;
    }
    bool found_weight_map = false;
    std::set<std::string> unique_files;
    while (!cur.consume('}')) {
      std::string top_k;
      if (!cur.parse_string(&top_k) || !cur.consume(':')) {
        if (err) *err = "JSON parse error in " + path_u8(idx_to_parse);
        return false;
      }
      if (top_k == "weight_map") {
        found_weight_map = true;
        if (!cur.consume('{')) {
          if (err) *err = "weight_map is not a JSON object in " + path_u8(idx_to_parse);
          return false;
        }
        while (!cur.consume('}')) {
          std::string tk, fn;
          if (!cur.parse_string(&tk) || !cur.consume(':') || !cur.parse_string(&fn)) {
            if (err) *err = "weight_map parse error in " + path_u8(idx_to_parse);
            return false;
          }
          unique_files.insert(fn);
          cur.consume(',');
        }
      } else {
        if (!cur.skip_value()) {
          if (err) *err = "JSON value skip error in " + path_u8(idx_to_parse);
          return false;
        }
      }
      cur.consume(',');
    }
    if (!found_weight_map || unique_files.empty()) {
      if (err) *err = "missing or empty weight_map in " + path_u8(idx_to_parse);
      return false;
    }
    for (const auto& fn : unique_files) st_files.push_back(base_dir / utf8_p(fn));
  }

  tensors_.reserve(98000);
  index_.reserve(131072);

  for (size_t fi = 0; fi < st_files.size(); ++fi) {
    ExtraMapping em{};
    if (!map_file_ro(st_files[fi], &em, err)) {
      close();
      return false;
    }
    if (fi == 0) {
      base_ = em.base;
      size_ = em.size;
      fd_ = em.fd;
      win_file_ = em.win_file;
      win_map_ = em.win_map;
    } else {
      extras_.push_back(em);
    }

    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, em.base, 8);
    if (8 + hdr_len > em.size || hdr_len > (128ULL << 20)) {
      if (err) *err = "corrupt safetensors header length in " + path_u8(st_files[fi]);
      close();
      return false;
    }
    const uint64_t data_base = 8 + hdr_len;
    JsonCur cur{reinterpret_cast<const char*>(em.base + 8),
                reinterpret_cast<const char*>(em.base + 8 + hdr_len)};
    if (!cur.consume('{')) {
      if (err) *err = "corrupt safetensors JSON object in " + path_u8(st_files[fi]);
      close();
      return false;
    }
    while (!cur.consume('}')) {
      std::string tname;
      if (!cur.parse_string(&tname) || !cur.consume(':')) {
        if (err) *err = "corrupt safetensors tensor entry in " + path_u8(st_files[fi]);
        close();
        return false;
      }
      if (tname == "__metadata__") {
        if (!cur.skip_value()) { close(); return false; }
        cur.consume(',');
        continue;
      }
      if (!cur.consume('{')) { close(); return false; }
      std::string dt_str;
      int64_t shape[4] = {1, 1, 1, 1};
      uint32_t ndim = 0;
      uint64_t off_beg = 0, off_end = 0;
      while (!cur.consume('}')) {
        std::string fk;
        if (!cur.parse_string(&fk) || !cur.consume(':')) { close(); return false; }
        if (fk == "dtype") {
          if (!cur.parse_string(&dt_str)) { close(); return false; }
        } else if (fk == "shape") {
          if (!cur.consume('[')) { close(); return false; }
          ndim = 0;
          if (!cur.consume(']')) {
            while (true) {
              uint64_t dim_v = 0;
              if (!cur.parse_u64(&dim_v)) { close(); return false; }
              if (ndim < 4) shape[ndim] = static_cast<int64_t>(dim_v);
              ++ndim;
              if (cur.consume(']')) break;
              if (!cur.consume(',')) { close(); return false; }
            }
          }
        } else if (fk == "data_offsets") {
          if (!cur.consume('[') || !cur.parse_u64(&off_beg) || !cur.consume(',') ||
              !cur.parse_u64(&off_end) || !cur.consume(']')) {
            close();
            return false;
          }
        } else {
          if (!cur.skip_value()) { close(); return false; }
        }
        cur.consume(',');
      }
      cur.consume(',');

      DType dt = DType::F32;
      if (!map_safetensors_dtype(dt_str, tname, &dt)) {
        if (err) *err = "unsupported safetensors dtype '" + dt_str + "' on " + tname;
        close();
        return false;
      }
      if (off_end < off_beg || data_base + off_end > em.size) {
        if (err) *err = "safetensors data_offsets out of bounds on " + tname;
        close();
        return false;
      }
      // Collapse 4D ViT conv2d patch_embed [1024, 3, 14, 14] -> 2D [1024, 588] (contiguous in C order)
      if (ndim == 4 && tname == "vision.patch_embed.proj.weight") {
        shape[1] = shape[1] * shape[2] * shape[3];
        shape[2] = 1;
        shape[3] = 1;
        ndim = 2;
      }
      TensorView v{};
      v.name = std::move(tname);
      v.dtype = dt;
      v.ndim = (ndim == 0) ? 1 : std::min<uint32_t>(ndim, 4);
      for (int j = 0; j < 4; ++j) v.shape[j] = shape[j];
      v.file_offset = data_base + off_beg;
      v.nbytes = off_end - off_beg;
      v.ptr = em.base + v.file_offset;
      v.fd = em.fd;
      if (!add_tensor_unique(std::move(v), st_files[fi], err)) {
        close();
        return false;
      }
    }
  }

  std::filesystem::path meta_bin = engram_meta_bin_opt;
  if (meta_bin.empty()) {
    meta_bin = find_bundled_asset(base_dir, "VXDS_ENGRAM_META", "deepseek_v41_engram_meta.bin");
  }
  if (!meta_bin.empty()) {
    std::string meta_err;
    if (!attach_engram_meta_bin(meta_bin, &meta_err)) {
      if (err) *err = meta_err;
      close();
      return false;
    }
  }
  return true;
}

bool VxdsShard::open_any(const std::filesystem::path& path,
                         std::string* err,
                         const std::filesystem::path& engram_meta_bin_opt) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(path, ec)) {
    const std::string fn = to_lower_ascii(path_u8(path.filename()));
    if (is_safetensors_entrypoint_filename(path) ||
        ends_with(fn, ".safetensors") ||
        ends_with(fn, ".safetensors.index.json")) {
      const std::filesystem::path dir = normalize_existing_dir(path);
      const std::filesystem::path meta_p =
          engram_meta_bin_opt.empty() ? find_bundled_asset(dir, "VXDS_ENGRAM_META", "deepseek_v41_engram_meta.bin")
                                      : engram_meta_bin_opt;
      return open_safetensors_dir(path, meta_p, err);
    }
  }
  if (std::filesystem::is_directory(path, ec)) {
    ResolvedDs41Paths rp{};
    const ResolveDs41Options core_only{false, false, false};
    if (!resolve_deepseek_v41_paths(path, &rp, err, core_only)) return false;
    if (rp.format == SourceFormat::RawSafetensors) {
      const std::filesystem::path st_target = rp.core_paths.empty() ? path : rp.core_paths.front();
      return open_safetensors_dir(
          st_target, engram_meta_bin_opt.empty() ? rp.engram_meta_bin_path : engram_meta_bin_opt, err);
    }
    if (rp.core_paths.empty()) {
      if (err) *err = "no core shards found in " + path_u8(path);
      return false;
    }
    if (!open_any(rp.core_paths.front(), err, engram_meta_bin_opt)) return false;
    for (size_t i = 1; i < rp.core_paths.size(); ++i) {
      if (!open_extra_any(rp.core_paths[i], err)) {
        close();
        return false;
      }
    }
    return true;
  }

  const std::string ext = to_lower_ascii(path_u8(path.extension()));
  if (ext == ".gguf") return open_gguf(path, err);

  close();
  path_ = path;
  ExtraMapping em{};
  if (!map_file_ro(path, &em, err)) return false;
  base_ = em.base;
  size_ = em.size;
  fd_ = em.fd;
  win_file_ = em.win_file;
  win_map_ = em.win_map;
  if (em.size >= 4 && std::memcmp(em.base, "GGUF", 4) == 0) {
    if (!parse_gguf_mapping(em, path, true, err)) { close(); return false; }
    return true;
  }
  if (!parse_vxds_mapping(em, path, true, err)) {
    close();
    return false;
  }
  return true;
}

bool VxdsShard::open_extra_any(const std::filesystem::path& path, std::string* err, bool allow_override) {
  std::error_code ec;
  if (std::filesystem::is_directory(path, ec)) return true;  // already unified when RawSafetensors dir
  const std::string ext = to_lower_ascii(path_u8(path.extension()));
  if (ext == ".gguf") return open_extra_gguf(path, err, allow_override);

  ExtraMapping em{};
  if (!map_file_ro(path, &em, err)) return false;
  bool ok = false;
  if (em.size >= 4 && std::memcmp(em.base, "GGUF", 4) == 0) {
    ok = parse_gguf_mapping(em, path, false, err, allow_override);
  } else {
    ok = parse_vxds_mapping(em, path, false, err, allow_override);
  }
  if (!ok) {
    unmap_one(&em);
    return false;
  }
  extras_.push_back(em);
  return true;
}

bool VxdsShard::open(const std::filesystem::path& path, std::string* err) {
  return open_any(path, err);
}

bool VxdsShard::open_extra(const std::filesystem::path& path, std::string* err, bool allow_override) {
  return open_extra_any(path, err, allow_override);
}

void VxdsShard::evict_expert_mmap_pages() const {
#if defined(__linux__)
  bool drop_os_page_cache = true;
  if (const char* ev = std::getenv("VXDS_EVICT_PAGE_CACHE"); ev && *ev) {
    drop_os_page_cache = (std::atoi(ev) != 0);
  } else {
    // Preserve OS page cache on high-RAM hosts (>= 256 GiB MemAvailable) so subsequent loads run at DDR speed.
    std::ifstream memf("/proc/meminfo");
    std::string line;
    while (std::getline(memf, line)) {
      if (line.rfind("MemAvailable:", 0) == 0) {
        unsigned long long kb = 0;
        if (std::sscanf(line.c_str() + 13, "%llu", &kb) == 1 && kb >= (256ULL << 20)) {
          drop_os_page_cache = false;
        }
        break;
      }
    }
  }
  const long page_sz = ::sysconf(_SC_PAGESIZE);
  const uint64_t ps = (page_sz > 0) ? static_cast<uint64_t>(page_sz) : 4096ULL;
  struct EvictSpan {
    int fd = -1;
    uintptr_t a_beg = 0, a_end = 0;
    uint64_t f_beg = 0, f_end = 0;
  };
  std::vector<EvictSpan> spans;
  spans.reserve(tensors_.size());
  for (const auto& tv : tensors_) {
    if (tv.fd < 0 || tv.ptr == nullptr || tv.nbytes < ps) continue;
    if (tv.name.find(".experts.") == std::string::npos) continue;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(tv.ptr);
    const uintptr_t al_beg = (addr + ps - 1) & ~(ps - 1);
    const uintptr_t al_end = (addr + tv.nbytes) & ~(ps - 1);
    if (al_end <= al_beg) continue;
    const uint64_t f_beg = (tv.file_offset + ps - 1) & ~(ps - 1);
    const uint64_t f_end = (tv.file_offset + tv.nbytes) & ~(ps - 1);
    spans.push_back(EvictSpan{tv.fd, al_beg, al_end, f_beg, f_end});
  }
  std::sort(spans.begin(), spans.end(), [](const EvictSpan& x, const EvictSpan& y) {
    return (x.fd != y.fd) ? (x.fd < y.fd) : (x.a_beg < y.a_beg);
  });
  for (size_t i = 0; i < spans.size();) {
    EvictSpan cur = spans[i++];
    while (i < spans.size() && spans[i].fd == cur.fd && spans[i].a_beg <= cur.a_end + ps) {
      cur.a_end = std::max(cur.a_end, spans[i].a_end);
      cur.f_end = std::max(cur.f_end, spans[i].f_end);
      ++i;
    }
    ::madvise(reinterpret_cast<void*>(cur.a_beg), static_cast<size_t>(cur.a_end - cur.a_beg), MADV_DONTNEED);
    if (drop_os_page_cache && cur.f_end > cur.f_beg) {
      (void)::posix_fadvise(cur.fd, static_cast<off_t>(cur.f_beg), static_cast<off_t>(cur.f_end - cur.f_beg),
                            POSIX_FADV_DONTNEED);
    }
  }
#endif
}

const TensorView* VxdsShard::find(const std::string& name) const {
  auto it = index_.find(name);
  if (it == index_.end()) return nullptr;
  return &tensors_[it->second];
}

const TensorView& VxdsShard::require(const std::string& name) const {
  const TensorView* tv = find(name);
  if (!tv) throw std::runtime_error("VXDS missing required tensor '" + name + "' in " + path_u8(path_));
  return *tv;
}

const char* VxdsShard::dtype_name(DType dt) {
  switch (dt) {
    case DType::F32: return "F32";
    case DType::F16: return "F16";
    case DType::BF16: return "BF16";
    case DType::FP8_E4M3: return "FP8_E4M3";
    case DType::UE8M0: return "UE8M0";
    case DType::FP4_E2M1_X2: return "FP4_E2M1_X2";
    case DType::MXFP4_BLK32: return "MXFP4_BLK32";
    case DType::NVFP3_BLK32: return "NVFP3_BLK32";
    case DType::NVFP4_BLK32: return "NVFP4_BLK32";
    case DType::I32: return "I32";
    case DType::I64: return "I64";
    case DType::GGUF_Q8_0: return "GGUF_Q8_0";
    case DType::Q8P_BLK32: return "Q8P_BLK32";
    case DType::VTQ_T2: return "VTQ_T2";
    case DType::VTQ_T25: return "VTQ_T25";
    case DType::VTQ_T3: return "VTQ_T3";
    case DType::VTQ_T35: return "VTQ_T35";
    case DType::VTQ_T4: return "VTQ_T4";
    case DType::VTQ_T5: return "VTQ_T5";
    default: return "UNKNOWN";
  }
}

const char* VxdsShard::shard_kind_name(ShardKind k) {
  switch (k) {
    case ShardKind::Node0Encoder: return "Node0Encoder";
    case ShardKind::Node1Decoder: return "Node1Decoder";
    case ShardKind::EngramTables: return "EngramTables";
    case ShardKind::DsparkDraft: return "DsparkDraft";
    case ShardKind::VisionTower: return "VisionTower";
    case ShardKind::FullSingleNode: return "FullSingleNode";
    default: return "Unknown";
  }
}

const char* VxdsShard::source_format_name(SourceFormat f) {
  switch (f) {
    case SourceFormat::Vxds: return "VXDS";
    case SourceFormat::VtqGguf: return "VTQ_GGUF";
    case SourceFormat::RawSafetensors: return "RAW_SAFETENSORS";
    default: return "UNKNOWN";
  }
}

std::filesystem::path find_bundled_asset(const std::filesystem::path& model_dir,
                                         const char* env_name,
                                         const char* filename) {
  return find_bundled_asset_impl(model_dir, env_name, filename);
}

}  // namespace vx::ds41
