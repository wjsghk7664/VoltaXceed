#include "gguf/gguf_writer.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <regex>

#include "core/error.h"
#include "platform/platform.h"

namespace fs = std::filesystem;

namespace vx::gguf {

namespace {

uint64_t align_up_u64(uint64_t v, uint64_t a) {
  return (a <= 1) ? v : ((v + a - 1) / a * a);
}

void write_u32(std::ostream& out, uint32_t v) {
  out.write(reinterpret_cast<const char*>(&v), 4);
}

void write_u64(std::ostream& out, uint64_t v) {
  out.write(reinterpret_cast<const char*>(&v), 8);
}

void write_str(std::ostream& out, std::string_view s) {
  write_u64(out, s.size());
  if (!s.empty()) out.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void write_scalar_elem(std::ostream& out, ValueType t, const Value& ev) {
  switch (t) {
    case ValueType::U8:  { uint8_t x = static_cast<uint8_t>(ev.i); out.write(reinterpret_cast<const char*>(&x), 1); break; }
    case ValueType::I8:  { int8_t x = static_cast<int8_t>(ev.i); out.write(reinterpret_cast<const char*>(&x), 1); break; }
    case ValueType::U16: { uint16_t x = static_cast<uint16_t>(ev.i); out.write(reinterpret_cast<const char*>(&x), 2); break; }
    case ValueType::I16: { int16_t x = static_cast<int16_t>(ev.i); out.write(reinterpret_cast<const char*>(&x), 2); break; }
    case ValueType::U32: { uint32_t x = static_cast<uint32_t>(ev.i); out.write(reinterpret_cast<const char*>(&x), 4); break; }
    case ValueType::I32: { int32_t x = static_cast<int32_t>(ev.i); out.write(reinterpret_cast<const char*>(&x), 4); break; }
    case ValueType::U64: { uint64_t x = static_cast<uint64_t>(ev.i); out.write(reinterpret_cast<const char*>(&x), 8); break; }
    case ValueType::I64: { int64_t x = ev.i; out.write(reinterpret_cast<const char*>(&x), 8); break; }
    case ValueType::BOOL:{ uint8_t x = ev.i ? 1u : 0u; out.write(reinterpret_cast<const char*>(&x), 1); break; }
    case ValueType::F32: { float x = static_cast<float>(ev.f); out.write(reinterpret_cast<const char*>(&x), 4); break; }
    case ValueType::F64: { double x = ev.f; out.write(reinterpret_cast<const char*>(&x), 8); break; }
    case ValueType::STRING: write_str(out, ev.s); break;
    default: fail("gguf_writer: unsupported nested array element type {}", static_cast<uint32_t>(t));
  }
}

void write_gguf_val(std::ostream& out, const Value& v) {
  write_u32(out, static_cast<uint32_t>(v.type));
  if (v.type == ValueType::ARRAY) {
    write_u32(out, static_cast<uint32_t>(v.elem));
    write_u64(out, v.count);
    for (uint64_t idx = 0; idx < v.count; ++idx) {
      Value ev;
      ev.type = v.elem;
      if (v.elem == ValueType::STRING) {
        if (idx >= v.strings.size()) fail("gguf_writer: string array count mismatch");
        ev.s = v.strings[static_cast<size_t>(idx)];
      } else if (v.elem == ValueType::F32 || v.elem == ValueType::F64) {
        if (idx >= v.floats.size()) fail("gguf_writer: float array count mismatch");
        ev.f = v.floats[static_cast<size_t>(idx)];
      } else {
        if (idx >= v.ints.size()) fail("gguf_writer: int array count mismatch");
        ev.i = v.ints[static_cast<size_t>(idx)];
      }
      write_scalar_elem(out, v.elem, ev);
    }
  } else {
    write_scalar_elem(out, v.type, v);
  }
}

Value make_u16_val(uint16_t x) {
  Value v;
  v.type = ValueType::U16;
  v.i = static_cast<int64_t>(x);
  return v;
}

Value make_i32_val(int32_t x) {
  Value v;
  v.type = ValueType::I32;
  v.i = static_cast<int64_t>(x);
  return v;
}

}  // namespace

uint64_t parse_split_size_bytes(std::string_view spec) {
  while (!spec.empty() && std::isspace(static_cast<unsigned char>(spec.front()))) spec.remove_prefix(1);
  while (!spec.empty() && std::isspace(static_cast<unsigned char>(spec.back()))) spec.remove_suffix(1);
  if (spec.empty() || spec == "0" || spec == "none" || spec == "off") return 0;

  size_t num_end = 0;
  while (num_end < spec.size() &&
         (std::isdigit(static_cast<unsigned char>(spec[num_end])) || spec[num_end] == '.')) {
    ++num_end;
  }
  if (num_end == 0) fail("parse_split_size_bytes: invalid size '{}'", spec);

  const double val = std::stod(std::string(spec.substr(0, num_end)));
  if (!(val >= 0.0) || !std::isfinite(val)) fail("parse_split_size_bytes: invalid numeric value '{}'", spec);
  if (val == 0.0) return 0;

  std::string unit;
  for (char ch : spec.substr(num_end)) {
    if (!std::isspace(static_cast<unsigned char>(ch))) {
      unit.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
    }
  }
  double mult = 1.0;
  if (unit.empty() || unit == "B") mult = 1.0;
  else if (unit == "K" || unit == "KB" || unit == "KIB") mult = 1024.0;
  else if (unit == "M" || unit == "MB" || unit == "MIB") mult = 1024.0 * 1024.0;
  else if (unit == "G" || unit == "GB" || unit == "GIB") mult = 1024.0 * 1024.0 * 1024.0;
  else if (unit == "T" || unit == "TB" || unit == "TIB") mult = 1024.0 * 1024.0 * 1024.0 * 1024.0;
  else fail("parse_split_size_bytes: unknown size suffix '{}' in '{}'", unit, spec);

  const double bytes_d = val * mult;
  if (bytes_d < 4096.0 || bytes_d > static_cast<double>(1ull << 50)) {
    fail("parse_split_size_bytes: split size '{}' out of valid range (>= 4 KiB)", spec);
  }
  return static_cast<uint64_t>(std::llround(bytes_d));
}

fs::path format_split_shard_path(const fs::path& base_out_path, int shard_idx_1based, int shard_count) {
  if (shard_count <= 1) return base_out_path;
  const std::string fname = platform::path_to_utf8(base_out_path.filename());
  static const std::regex split_re(R"((.*)-(\d{5})-of-(\d{5})\.gguf$)", std::regex::icase);
  std::smatch m;
  std::string stem;
  if (std::regex_match(fname, m, split_re)) {
    stem = m[1].str();
  } else if (fname.size() > 5 &&
             (fname.ends_with(".gguf") || fname.ends_with(".GGUF"))) {
    stem = fname.substr(0, fname.size() - 5);
  } else {
    stem = fname;
  }
  char tail[32];
  std::snprintf(tail, sizeof(tail), "-%05d-of-%05d.gguf", shard_idx_1based, shard_count);
  const fs::path shard_name = platform::utf8_path(stem + tail);
  return base_out_path.has_parent_path() ? (base_out_path.parent_path() / shard_name) : shard_name;
}

std::vector<fs::path> write_gguf_file_or_shards(
    const fs::path& out_path,
    const std::vector<std::pair<std::string, Value>>& base_kvs,
    const std::vector<OutTensorSlice>& tensors,
    uint64_t split_max_bytes,
    uint64_t alignment) {
  if (alignment == 0 || (alignment & (alignment - 1)) != 0 || alignment > 65536) {
    fail("write_gguf_file_or_shards: alignment {} must be a power of two in 1..65536", alignment);
  }

  // Strip any pre-existing `split.*` metadata from base_kvs so shard counts are always accurate.
  std::vector<std::pair<std::string, Value>> clean_kvs;
  clean_kvs.reserve(base_kvs.size() + 4);
  for (const auto& [k, v] : base_kvs) {
    if (k.starts_with("split.")) continue;
    clean_kvs.emplace_back(k, v);
  }

  // Group companion NVFP4 scalar tensors (`.scale2`, `.input_scale`) with their immediately preceding parent
  // weight tensor so a weight and its companion scalar never needlessly force an awkward tiny shard boundary.
  struct TensorGroup {
    size_t begin = 0;
    size_t end = 0;
    uint64_t total_aligned_bytes = 0;
  };
  std::vector<TensorGroup> groups;
  for (size_t i = 0; i < tensors.size();) {
    size_t j = i + 1;
    const std::string& p_name = tensors[i].name;
    while (j < tensors.size() &&
           (tensors[j].name == p_name + ".scale2" || tensors[j].name == p_name + ".input_scale")) {
      ++j;
    }
    uint64_t gb = 0;
    for (size_t k = i; k < j; ++k) {
      gb = align_up_u64(gb, alignment) + tensors[k].nbytes;
    }
    groups.push_back(TensorGroup{i, j, gb});
    i = j;
  }

  // Partition groups into shards when `split_max_bytes > 0`.
  std::vector<std::pair<size_t, size_t>> shard_ranges;
  if (split_max_bytes == 0 || groups.size() <= 1) {
    shard_ranges.emplace_back(0, tensors.size());
  } else {
    // Estimate shard 0 metadata overhead so shard 0 also stays near `split_max_bytes`.
    uint64_t est_meta_bytes = 4096;
    for (const auto& [k, v] : clean_kvs) {
      est_meta_bytes += 16 + k.size();
      if (v.type == ValueType::STRING) est_meta_bytes += 8 + v.s.size();
      else if (v.type == ValueType::ARRAY) est_meta_bytes += 16 + v.count * 12;
      else est_meta_bytes += 8;
    }
    size_t cur_t0 = 0;
    uint64_t cur_bytes = est_meta_bytes;
    for (const auto& g : groups) {
      const uint64_t entry_overhead = (g.end - g.begin) * 96;
      const uint64_t need = align_up_u64(cur_bytes, alignment) + g.total_aligned_bytes + entry_overhead;
      if (g.begin > cur_t0 && need > split_max_bytes) {
        shard_ranges.emplace_back(cur_t0, g.begin);
        cur_t0 = g.begin;
        cur_bytes = 4096;
      }
      cur_bytes = align_up_u64(cur_bytes, alignment) + g.total_aligned_bytes + entry_overhead;
    }
    shard_ranges.emplace_back(cur_t0, tensors.size());
  }

  const int n_shards = static_cast<int>(shard_ranges.size());
  if (n_shards > 65535) fail("write_gguf_file_or_shards: shard count {} exceeds GGUF uint16 limit", n_shards);

  static std::atomic<uint64_t> g_tmp_run_seq{0};
  const uint64_t run_seq = g_tmp_run_seq.fetch_add(1, std::memory_order_relaxed) + 1;
  const std::string run_stamp = std::to_string(platform::now_ns()) + "_" + std::to_string(run_seq);

  std::vector<fs::path> final_paths;
  std::vector<fs::path> tmp_paths;
  std::vector<fs::path> created_tmp_paths;
  final_paths.reserve(static_cast<size_t>(n_shards));
  tmp_paths.reserve(static_cast<size_t>(n_shards));
  created_tmp_paths.reserve(static_cast<size_t>(n_shards));
  for (int s = 0; s < n_shards; ++s) {
    const fs::path dst_p = (n_shards == 1) ? out_path : format_split_shard_path(out_path, s + 1, n_shards);
    const fs::path tmp_p = platform::utf8_path(
        platform::path_to_utf8(dst_p) + ".bxd_tmp_" + run_stamp + "_" + std::to_string(s));
    final_paths.push_back(dst_p);
    tmp_paths.push_back(tmp_p);
  }

  auto validate_final_output_paths = [&]() {
    for (const auto& fp : final_paths) {
      std::error_code ec;
      const auto st = fs::symlink_status(fp, ec);
      if (ec && ec != std::errc::no_such_file_or_directory) {
        fail("write_gguf_file_or_shards: cannot inspect output path '{}': {}",
             platform::path_to_utf8(fp), ec.message());
      }
      if (fs::exists(st)) {
        if (fs::is_directory(st)) {
          fail("write_gguf_file_or_shards: output path '{}' is an existing directory",
               platform::path_to_utf8(fp));
        }
        if (!fs::is_regular_file(st)) {
          fail("write_gguf_file_or_shards: output path '{}' is not a regular file",
               platform::path_to_utf8(fp));
        }
      }
    }
  };
  validate_final_output_paths();

  if (out_path.has_parent_path()) {
    std::error_code ec;
    fs::create_directories(out_path.parent_path(), ec);
  }

  try {
    for (int s = 0; s < n_shards; ++s) {
      const fs::path& tmp_p = tmp_paths[static_cast<size_t>(s)];

      const auto [t_begin, t_end] = shard_ranges[static_cast<size_t>(s)];
      const size_t shard_n_tensors = t_end - t_begin;

      std::vector<std::pair<std::string, Value>> shard_kvs;
      if (n_shards > 1) {
        shard_kvs.emplace_back("split.no", make_u16_val(static_cast<uint16_t>(s)));
        shard_kvs.emplace_back("split.count", make_u16_val(static_cast<uint16_t>(n_shards)));
        shard_kvs.emplace_back("split.tensors.count", make_i32_val(static_cast<int32_t>(tensors.size())));
      }
      if (s == 0) {
        shard_kvs.insert(shard_kvs.end(), clean_kvs.begin(), clean_kvs.end());
      } else {
        // Carry `general.alignment` (if non-default 32) onto secondary shards so `read_shard()` observes identical alignment.
        for (const auto& [k, v] : clean_kvs) {
          if (k == "general.alignment" || k == "general.architecture") {
            shard_kvs.emplace_back(k, v);
          }
        }
      }

      std::vector<uint64_t> rel_offsets(shard_n_tensors, 0);
      uint64_t cur_off = 0;
      for (size_t idx = 0; idx < shard_n_tensors; ++idx) {
        cur_off = align_up_u64(cur_off, alignment);
        rel_offsets[idx] = cur_off;
        cur_off += tensors[t_begin + idx].nbytes;
      }

      {
        std::error_code ec;
        const auto tst = fs::symlink_status(tmp_p, ec);
        if (ec && ec != std::errc::no_such_file_or_directory) {
          fail("write_gguf_file_or_shards: cannot inspect temp path '{}': {}",
               platform::path_to_utf8(tmp_p), ec.message());
        }
        if (fs::exists(tst)) {
          fail("write_gguf_file_or_shards: temp path '{}' already exists", platform::path_to_utf8(tmp_p));
        }
      }
      std::ofstream out(tmp_p, std::ios::binary | std::ios::trunc);
      if (!out) fail("write_gguf_file_or_shards: cannot open '{}' for writing", platform::path_to_utf8(tmp_p));
      created_tmp_paths.push_back(tmp_p);

      out.write("GGUF", 4);
      write_u32(out, 3);
      write_u64(out, static_cast<uint64_t>(shard_n_tensors));
      write_u64(out, static_cast<uint64_t>(shard_kvs.size()));
      for (const auto& [k, v] : shard_kvs) {
        write_str(out, k);
        write_gguf_val(out, v);
      }
      for (size_t idx = 0; idx < shard_n_tensors; ++idx) {
        const auto& t = tensors[t_begin + idx];
        if (t.shape.empty() || t.shape.size() > 8) {
          fail("write_gguf_file_or_shards: tensor '{}' has invalid rank {}", t.name, t.shape.size());
        }
        write_str(out, t.name);
        write_u32(out, static_cast<uint32_t>(t.shape.size()));
        for (uint64_t d : t.shape) write_u64(out, d);
        write_u32(out, t.type);
        write_u64(out, rel_offsets[idx]);
      }

      const auto pos_hdr = out.tellp();
      if (pos_hdr < 0) fail("write_gguf_file_or_shards: stream error after header");
      const uint64_t hdr_end = static_cast<uint64_t>(pos_hdr);
      const uint64_t data_start = shard_n_tensors > 0 ? align_up_u64(hdr_end, alignment) : hdr_end;
      if (data_start > hdr_end) {
        const std::vector<char> pad(static_cast<size_t>(data_start - hdr_end), 0);
        out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
      }

      uint64_t written_off = 0;
      for (size_t idx = 0; idx < shard_n_tensors; ++idx) {
        const auto& t = tensors[t_begin + idx];
        if (rel_offsets[idx] > written_off) {
          const std::vector<char> pad(static_cast<size_t>(rel_offsets[idx] - written_off), 0);
          out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
          written_off = rel_offsets[idx];
        }
        const auto before = out.tellp();
        if (t.raw_data) {
          if (t.nbytes > 0) {
            out.write(reinterpret_cast<const char*>(t.raw_data), static_cast<std::streamsize>(t.nbytes));
          }
        } else if (t.stream_writer) {
          t.stream_writer(out);
        } else if (t.nbytes > 0) {
          fail("write_gguf_file_or_shards: tensor '{}' has neither raw_data nor stream_writer", t.name);
        }
        const auto after = out.tellp();
        if (!out || before < 0 || after < before ||
            static_cast<uint64_t>(after - before) != t.nbytes) {
          fail("write_gguf_file_or_shards: byte count mismatch writing tensor '{}' (expected {} bytes)",
               t.name, t.nbytes);
        }
        written_off += t.nbytes;
      }
      out.flush();
      if (!out) fail("write_gguf_file_or_shards: flush failed on '{}'", platform::path_to_utf8(tmp_p));
      out.close();
    }

    // Atomic backup-and-swap across all shards: never destroy an existing shard set if a later shard fails to swap!
    std::vector<fs::path> backup_paths(final_paths.size());
    std::vector<bool> has_backup(final_paths.size(), false);
    std::vector<bool> placed_new(final_paths.size(), false);
    const std::string bak_tag = ".bxd_bak_" + run_stamp;

    auto rollback_swaps = [&]() {
      std::error_code rec;
      for (size_t k = 0; k < final_paths.size(); ++k) {
        if (placed_new[k]) {
          fs::remove(final_paths[k], rec);
          placed_new[k] = false;
        }
        if (has_backup[k] && fs::exists(backup_paths[k], rec)) {
          fs::rename(backup_paths[k], final_paths[k], rec);
          has_backup[k] = false;
        }
      }
    };

    // Re-validate every final path right before touching existing targets so a directory or non-regular file
    // is never renamed into a `.bxd_bak_*` backup path.
    validate_final_output_paths();

    try {
      for (size_t s = 0; s < final_paths.size(); ++s) {
        std::error_code ec;
        const auto st = fs::symlink_status(final_paths[s], ec);
        if (ec && ec != std::errc::no_such_file_or_directory) {
          fail("write_gguf_file_or_shards: cannot inspect '{}' before backup: {}",
               platform::path_to_utf8(final_paths[s]), ec.message());
        }
        if (fs::exists(st)) {
          if (!fs::is_regular_file(st)) {
            fail("write_gguf_file_or_shards: output path '{}' is not a regular file",
                 platform::path_to_utf8(final_paths[s]));
          }
          fs::path bp = final_paths[s];
          bp += platform::utf8_path(bak_tag + "_" + std::to_string(s));
          fs::rename(final_paths[s], bp, ec);
          if (ec) {
            fail("write_gguf_file_or_shards: failed backing up existing '{}' -> '{}': {}",
                 platform::path_to_utf8(final_paths[s]), platform::path_to_utf8(bp), ec.message());
          }
          backup_paths[s] = std::move(bp);
          has_backup[s] = true;
        }
      }
      for (size_t s = 0; s < final_paths.size(); ++s) {
        std::error_code ec;
        fs::rename(tmp_paths[s], final_paths[s], ec);
        if (ec) {
          fail("write_gguf_file_or_shards: failed renaming '{}' -> '{}': {}",
               platform::path_to_utf8(tmp_paths[s]), platform::path_to_utf8(final_paths[s]), ec.message());
        }
        placed_new[s] = true;
      }
    } catch (...) {
      rollback_swaps();
      throw;
    }

    // All shards swapped cleanly: remove backups last.
    for (size_t s = 0; s < backup_paths.size(); ++s) {
      if (has_backup[s]) {
        std::error_code ec;
        fs::remove(backup_paths[s], ec);
      }
    }
  } catch (...) {
    std::error_code ec;
    for (const auto& tp : created_tmp_paths) fs::remove(tp, ec);
    throw;
  }

  return final_paths;
}

}  // namespace vx::gguf
