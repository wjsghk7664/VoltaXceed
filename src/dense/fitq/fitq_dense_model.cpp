#include "fitq/fitq_dense_model.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <map>
#include <numeric>
#include <set>

#include <nlohmann/json.hpp>

#include "core/error.h"
#include "core/ggml_types.h"
#include "platform/platform.h"

namespace axd::fitq {

namespace {

int lcm_int(int a, int b) {
  a = std::max(1, a);
  b = std::max(1, b);
  return std::lcm(a, b);
}

template <typename T>
T json_num_or(const nlohmann::json& j, const char* key, T def) {
  if (!j.is_object()) return def;
  auto it = j.find(key);
  if (it == j.end() || it->is_null() || !it->is_number()) return def;
  return it->get<T>();
}

std::string json_str_or(const nlohmann::json& j, const char* key, std::string_view def) {
  if (!j.is_object()) return std::string(def);
  auto it = j.find(key);
  if (it == j.end() || it->is_null() || !it->is_string()) return std::string(def);
  return it->get<std::string>();
}

bool json_bool_or(const nlohmann::json& j, const char* key, bool def) {
  if (!j.is_object()) return def;
  auto it = j.find(key);
  if (it == j.end() || it->is_null() || !it->is_boolean()) return def;
  return it->get<bool>();
}

bool json_obj_is_moe(const nlohmann::json& j) {
  if (!j.is_object()) return false;
  for (const char* bk : {"moe", "enable_moe_block"}) {
    auto it = j.find(bk);
    if (it != j.end() && !it->is_null()) {
      if (it->is_boolean() && it->get<bool>()) return true;
      if (it->is_number_integer() && it->get<int64_t>() != 0) return true;
    }
  }
  for (const char* ek : {"num_local_experts", "num_experts", "n_routed_experts"}) {
    auto it = j.find(ek);
    if (it != j.end() && !it->is_null() && it->is_number_integer() && it->get<int64_t>() > 1) {
      return true;
    }
  }
  return false;
}

axd::model::Family detect_family_str(std::string_view s) {
  if (s.find("muse_glimmer") != std::string_view::npos || s.find("MuseGlimmer") != std::string_view::npos ||
      s.find("muse-glimmer") != std::string_view::npos) {
    return axd::model::Family::MuseGlimmer;
  }
  if (s.find("gemma4") != std::string_view::npos || s.find("Gemma4") != std::string_view::npos) {
    return axd::model::Family::Gemma4;
  }
  if (s.find("gemma3") != std::string_view::npos || s.find("Gemma3") != std::string_view::npos) {
    return axd::model::Family::Gemma3;
  }
  if (s.find("gemma2") != std::string_view::npos || s.find("Gemma2") != std::string_view::npos) {
    return axd::model::Family::Gemma2;
  }
  if (s.find("qwen") != std::string_view::npos || s.find("Qwen") != std::string_view::npos) {
    return axd::model::Family::Qwen;
  }
  if (s.find("mistral") != std::string_view::npos || s.find("Mistral") != std::string_view::npos ||
      s.find("ministral") != std::string_view::npos) {
    return axd::model::Family::Mistral;
  }
  if (s.find("phi") != std::string_view::npos || s.find("Phi") != std::string_view::npos) {
    return axd::model::Family::Phi;
  }
  if (s.find("deepseek") != std::string_view::npos || s.find("DeepSeek") != std::string_view::npos ||
      s.find("Deepseek") != std::string_view::npos) {
    return axd::model::Family::DeepSeek;
  }
  if (s.find("llama") != std::string_view::npos || s.find("Llama") != std::string_view::npos) {
    return axd::model::Family::Llama;
  }
  return axd::model::Family::GenericDense;
}

uint32_t exact_dtype_to_ggml(vx::fitq::ExactDtype dt) {
  switch (dt) {
    case vx::fitq::ExactDtype::F16:  return static_cast<uint32_t>(vx::GgmlType::F16);
    case vx::fitq::ExactDtype::BF16: return static_cast<uint32_t>(vx::GgmlType::BF16);
    case vx::fitq::ExactDtype::F32:  return static_cast<uint32_t>(vx::GgmlType::F32);
    default:                         return static_cast<uint32_t>(vx::GgmlType::F16);
  }
}

uint32_t code_to_approx_ggml(vx::fitq::CodeType ct) {
  switch (ct) {
    case vx::fitq::CodeType::T2:   return static_cast<uint32_t>(vx::GgmlType::FITQ_T2);
    case vx::fitq::CodeType::T2P5: return static_cast<uint32_t>(vx::GgmlType::FITQ_T2P5);
    case vx::fitq::CodeType::T3:   return static_cast<uint32_t>(vx::GgmlType::FITQ_T3);
    case vx::fitq::CodeType::T3P5: return static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
    case vx::fitq::CodeType::T4:   return static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
    case vx::fitq::CodeType::T5:   return static_cast<uint32_t>(vx::GgmlType::FITQ_T5);
    case vx::fitq::CodeType::T6:   return static_cast<uint32_t>(vx::GgmlType::FITQ_T5);
    default:                       return static_cast<uint32_t>(vx::GgmlType::Q8_0);
  }
}

uint32_t code_v2_to_approx_ggml(vx::fitq2::Fitq2Code c) {
  switch (c) {
    case vx::fitq2::Fitq2Code::FQ0P5:
    case vx::fitq2::Fitq2Code::FQ0P75:
    case vx::fitq2::Fitq2Code::FQ1:
    case vx::fitq2::Fitq2Code::FQ1P25:
    case vx::fitq2::Fitq2Code::FQ1P5:
    case vx::fitq2::Fitq2Code::FQ1P75:
    case vx::fitq2::Fitq2Code::FQ2:    return static_cast<uint32_t>(vx::GgmlType::FITQ_T2);
    case vx::fitq2::Fitq2Code::FQ2P5:  return static_cast<uint32_t>(vx::GgmlType::FITQ_T2P5);
    case vx::fitq2::Fitq2Code::FQ3:    return static_cast<uint32_t>(vx::GgmlType::FITQ_T3);
    case vx::fitq2::Fitq2Code::FQ3P5:  return static_cast<uint32_t>(vx::GgmlType::FITQ_T3P5);
    case vx::fitq2::Fitq2Code::FQ4:
    case vx::fitq2::Fitq2Code::FQ4P5:  return static_cast<uint32_t>(vx::GgmlType::FITQ_T4);
    case vx::fitq2::Fitq2Code::FQ5:
    case vx::fitq2::Fitq2Code::FQ5P5:
    case vx::fitq2::Fitq2Code::FQ6:    return static_cast<uint32_t>(vx::GgmlType::FITQ_T5);
    default:                           return static_cast<uint32_t>(vx::GgmlType::Q8_0);
  }
}

vx::fitq::StorageKind v2_kind_to_v1(vx::fitq2::StorageKind k) {
  switch (k) {
    case vx::fitq2::StorageKind::Packed:    return vx::fitq::StorageKind::Packed;
    case vx::fitq2::StorageKind::Plain8:    return vx::fitq::StorageKind::Plain8;
    case vx::fitq2::StorageKind::Int8Row:   return vx::fitq::StorageKind::Int8Row;
    case vx::fitq2::StorageKind::PackedRow: return vx::fitq::StorageKind::PackedRow;
    case vx::fitq2::StorageKind::Exact:     return vx::fitq::StorageKind::Exact;
    case vx::fitq2::StorageKind::Signs:     return vx::fitq::StorageKind::Signs;
    default:                                return vx::fitq::StorageKind::Unknown;
  }
}

vx::fitq::ExactDtype v2_dtype_to_v1(vx::fitq2::ExactDtype d) {
  switch (d) {
    case vx::fitq2::ExactDtype::F16:  return vx::fitq::ExactDtype::F16;
    case vx::fitq2::ExactDtype::BF16: return vx::fitq::ExactDtype::BF16;
    case vx::fitq2::ExactDtype::F32:  return vx::fitq::ExactDtype::F32;
    case vx::fitq2::ExactDtype::F64:  return vx::fitq::ExactDtype::F64;
    case vx::fitq2::ExactDtype::U8:   return vx::fitq::ExactDtype::U8;
    case vx::fitq2::ExactDtype::I8:   return vx::fitq::ExactDtype::I8;
    case vx::fitq2::ExactDtype::U16:  return vx::fitq::ExactDtype::U16;
    case vx::fitq2::ExactDtype::I16:  return vx::fitq::ExactDtype::I16;
    case vx::fitq2::ExactDtype::U32:  return vx::fitq::ExactDtype::U32;
    case vx::fitq2::ExactDtype::I32:  return vx::fitq::ExactDtype::I32;
    case vx::fitq2::ExactDtype::U64:  return vx::fitq::ExactDtype::U64;
    case vx::fitq2::ExactDtype::I64:  return vx::fitq::ExactDtype::I64;
    case vx::fitq2::ExactDtype::BOOL: return vx::fitq::ExactDtype::BOOL;
    default:                          return vx::fitq::ExactDtype::Unknown;
  }
}

Fitq1MatrixView bind_matrix_v2(const vx::fitq2::Fitq2Model& fm, const vx::fitq2::TensorRecord& rec, int a8_blk) {
  if (rec.shape.size() != 2) {
    vx::fail("bind_dense_fitq2: matrix '{}' must be 2D, got {}D", rec.name, rec.shape.size());
  }
  Fitq1MatrixView v;
  v.is_fitq2 = true;
  v.input_major = (rec.kind == vx::fitq2::StorageKind::Packed);
  v.kind = v2_kind_to_v1(rec.kind);
  v.nrows = static_cast<int>(rec.shape[0]);
  v.ncols = static_cast<int>(rec.shape[1]);
  v.rot_in = std::max(1, rec.rot_in);
  v.rot_out = std::max(1, rec.rot_out);
  v.a8_block_size = a8_blk;
  v.sign_in_name = rec.sign_in;

  if (rec.kind == vx::fitq2::StorageKind::Packed) {
    const auto* cs = vx::fitq2::fitq2_code_spec(rec.code);
    if (!cs) vx::fail("bind_dense_fitq2: unsupported code on packed matrix '{}'", rec.name);
    if (!rec.has_streams || !rec.has_s_row) {
      vx::fail("bind_dense_fitq2: packed matrix '{}' missing streams or s_row", rec.name);
    }
    v.code = static_cast<uint8_t>(rec.code);
    v.unit = rec.unit;
    v.centre = cs->centre;
    v.c256 = cs->c256;
    v.tile_words = cs->W;
    v.streams = fm.streams_ptr(rec);
    v.s_row_f32 = fm.s_row_ptr(rec);
    v.streams_bytes = rec.streams.nbytes;
    v.s_row_bytes = rec.s_row.nbytes;
    if (rec.has_out_signs && v.rot_out > 1) {
      v.out_signs = fm.out_signs_ptr(rec);
      v.out_signs_bytes = rec.out_signs.nbytes;
    }
  } else if (rec.kind == vx::fitq2::StorageKind::Plain8) {
    if (!rec.has_u8 || !rec.has_s_row) {
      vx::fail("bind_dense_fitq2: plain8 matrix '{}' missing u8 or s_row", rec.name);
    }
    v.u8 = fm.u8_ptr(rec);
    v.s_row_f32 = fm.s_row_ptr(rec);
    v.centre = 128.0f;
    v.streams_bytes = rec.u8.nbytes;
    v.s_row_bytes = rec.s_row.nbytes;
    if (rec.has_out_signs && v.rot_out > 1) {
      v.out_signs = fm.out_signs_ptr(rec);
      v.out_signs_bytes = rec.out_signs.nbytes;
    }
  } else if (rec.kind == vx::fitq2::StorageKind::Int8Row) {
    if (!rec.has_u8 || !rec.has_scale) {
      vx::fail("bind_dense_fitq2: int8row matrix '{}' missing u8 or scale", rec.name);
    }
    v.rot_in = 1;
    v.rot_out = 1;
    v.u8 = fm.u8_ptr(rec);
    v.s_row = fm.scales_ptr(rec);
    v.centre = 128.0f;
    v.owned_s_row_f32.resize(static_cast<size_t>(v.nrows));
    for (int i = 0; i < v.nrows; ++i) {
      v.owned_s_row_f32[static_cast<size_t>(i)] = vx::fitq2::f16_bits_to_f32(v.s_row[i]);
    }
    v.s_row_f32 = v.owned_s_row_f32.data();
    v.streams_bytes = rec.u8.nbytes;
    v.s_row_bytes = static_cast<uint64_t>(v.nrows) * sizeof(float);
  } else if (rec.kind == vx::fitq2::StorageKind::Exact) {
    if (!rec.has_data ||
        (rec.dtype != vx::fitq2::ExactDtype::F16 &&
         rec.dtype != vx::fitq2::ExactDtype::BF16 &&
         rec.dtype != vx::fitq2::ExactDtype::F32)) {
      vx::fail("bind_dense_fitq2: exact matrix '{}' requires F16/BF16/F32 data (got {})",
               rec.name, vx::fitq2::exact_dtype_name(rec.dtype));
    }
    v.rot_in = 1;
    v.rot_out = 1;
    v.exact_dtype = v2_dtype_to_v1(rec.dtype);
    v.exact_data = fm.data_ptr(rec);
    v.streams_bytes = rec.data.nbytes;
  } else {
    vx::fail("bind_dense_fitq2: unsupported matrix storage kind '{}' on '{}'",
             vx::fitq2::storage_kind_name(rec.kind), rec.name);
  }

  if (!rec.sign_in.empty() && v.rot_in > 1) {
    const auto& srec = fm.require(rec.sign_in);
    if (srec.kind != vx::fitq2::StorageKind::Signs || !srec.has_bits) {
      vx::fail("bind_dense_fitq2: sign_in '{}' for '{}' is not a valid signs tensor", rec.sign_in, rec.name);
    }
    v.sign_in = fm.signs_bits_ptr(srec);
    v.sign_in_bytes = srec.bits.nbytes;
  }

  v.total_bytes = v.streams_bytes + v.s_row_bytes + v.out_signs_bytes;
  return v;
}

const vx::fitq2::TensorRecord* find_first_v2(const vx::fitq2::Fitq2Model& fm,
                                             const std::string& prefix,
                                             std::initializer_list<std::string_view> names) {
  for (std::string_view n : names) {
    const std::string full = prefix + std::string(n);
    if (const auto* r = fm.find(full)) return r;
  }
  return nullptr;
}

std::vector<float> decode_norm_vec_v2(const vx::fitq2::Fitq2Model& fm,
                                      const vx::fitq2::TensorRecord* rec,
                                      bool add_one) {
  if (!rec) return {};
  std::vector<float> v;
  fm.decode_tensor_to_fp32(*rec, v, /*unrotate=*/false);
  if (add_one) {
    for (float& x : v) x += 1.0f;
  }
  return v;
}

std::filesystem::path resolve_fitq2_folder(const std::filesystem::path& path) {
  std::error_code ec;
  if (vx::fitq2::is_fitq2_dir(path)) return path;
  if (std::filesystem::is_regular_file(path, ec) && !ec) {
    const std::string fn = vx::platform::path_to_utf8(path.filename());
    const std::filesystem::path parent = path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
    if ((fn == vx::fitq2::kFitq2ManifestName || path.extension() == ".safetensors") &&
        vx::fitq2::is_fitq2_dir(parent)) {
      return parent;
    }
  }
  return {};
}

Fitq1MatrixView bind_matrix(const vx::fitq::FitqFile& ff, const vx::fitq::TensorRecord& rec) {
  if (rec.shape.size() != 2) {
    vx::fail("bind_dense_fitq: matrix '{}' must be 2D, got {}D", rec.name, rec.shape.size());
  }
  Fitq1MatrixView v;
  v.kind = rec.kind;
  v.nrows = static_cast<int>(rec.shape[0]);
  v.ncols = static_cast<int>(rec.shape[1]);
  v.rot_in = std::max(1, rec.rot_in);
  v.rot_out = std::max(1, rec.rot_out);
  v.sign_in_name = rec.sign_in;

  if (rec.kind == vx::fitq::StorageKind::Packed) {
    const auto* cs = vx::fitq::code_spec(rec.code);
    if (!cs) vx::fail("bind_dense_fitq: unsupported code on packed matrix '{}'", rec.name);
    if (!rec.has_streams || !rec.has_s_row) {
      vx::fail("bind_dense_fitq: packed matrix '{}' missing streams or s_row", rec.name);
    }
    v.code = static_cast<uint8_t>(rec.code);
    v.unit = rec.unit;
    v.c256 = cs->c256;
    v.tile_words = cs->W;
    v.streams = reinterpret_cast<const uint32_t*>(ff.part_data(rec.streams));
    v.s_row = reinterpret_cast<const uint16_t*>(ff.part_data(rec.s_row));
    v.streams_bytes = rec.streams.nbytes;
    v.s_row_bytes = rec.s_row.nbytes;
    if (rec.has_out_signs && v.rot_out > 1) {
      v.out_signs = reinterpret_cast<const uint32_t*>(ff.part_data(rec.out_signs));
      v.out_signs_bytes = rec.out_signs.nbytes;
    }
  } else if (rec.kind == vx::fitq::StorageKind::Plain8) {
    if (!rec.has_u8 || !rec.has_s_row) {
      vx::fail("bind_dense_fitq: plain8 matrix '{}' missing u8 or s_row", rec.name);
    }
    v.u8 = ff.part_data(rec.u8);
    v.s_row = reinterpret_cast<const uint16_t*>(ff.part_data(rec.s_row));
    v.streams_bytes = rec.u8.nbytes;
    v.s_row_bytes = rec.s_row.nbytes;
    if (rec.has_out_signs && v.rot_out > 1) {
      v.out_signs = reinterpret_cast<const uint32_t*>(ff.part_data(rec.out_signs));
      v.out_signs_bytes = rec.out_signs.nbytes;
    }
  } else if (rec.kind == vx::fitq::StorageKind::Int8Row) {
    if (!rec.has_u8 || !rec.has_scale) {
      vx::fail("bind_dense_fitq: int8row matrix '{}' missing u8 or scale", rec.name);
    }
    v.rot_in = 1;
    v.rot_out = 1;
    v.u8 = ff.part_data(rec.u8);
    v.s_row = reinterpret_cast<const uint16_t*>(ff.part_data(rec.scale));
    v.streams_bytes = rec.u8.nbytes;
    v.s_row_bytes = rec.scale.nbytes;
  } else if (rec.kind == vx::fitq::StorageKind::Exact) {
    if (!rec.has_data ||
        (rec.dtype != vx::fitq::ExactDtype::F16 &&
         rec.dtype != vx::fitq::ExactDtype::BF16 &&
         rec.dtype != vx::fitq::ExactDtype::F32)) {
      vx::fail("bind_dense_fitq: exact matrix '{}' requires F16/BF16/F32 data (got {})",
               rec.name, vx::fitq::exact_dtype_name(rec.dtype));
    }
    v.rot_in = 1;
    v.rot_out = 1;
    v.exact_dtype = rec.dtype;
    v.exact_data = ff.part_data(rec.data);
    v.streams_bytes = rec.data.nbytes;
  } else {
    vx::fail("bind_dense_fitq: unsupported matrix storage kind '{}' on '{}'",
             vx::fitq::storage_kind_name(rec.kind), rec.name);
  }

  if (!rec.sign_in.empty() && v.rot_in > 1) {
    const auto& srec = ff.require(rec.sign_in);
    if (srec.kind != vx::fitq::StorageKind::Signs || !srec.has_bits) {
      vx::fail("bind_dense_fitq: sign_in '{}' for '{}' is not a valid signs tensor", rec.sign_in, rec.name);
    }
    v.sign_in = reinterpret_cast<const uint32_t*>(ff.part_data(srec.bits));
    v.sign_in_bytes = srec.bits.nbytes;
  }

  v.total_bytes = v.streams_bytes + v.s_row_bytes + v.out_signs_bytes;
  return v;
}

Fitq1MatrixView slice_matrix_rows_view(const Fitq1MatrixView& m, int r0, int nrows_slice, const char* ctx) {
  if (r0 < 0 || nrows_slice <= 0 || r0 + nrows_slice > m.nrows) {
    vx::fail("bind_dense_fitq: {}: row slice [{}, {}) out of bounds for nrows={}", ctx, r0, r0 + nrows_slice, m.nrows);
  }
  Fitq1MatrixView s = m;
  s.nrows = nrows_slice;
  s.owned_streams.clear();
  s.owned_s_row_f32.clear();
  s.owned_out_signs.clear();
  if (m.is_packed()) {
    if ((r0 % 16) != 0 || (nrows_slice % 16) != 0) {
      vx::fail("bind_dense_fitq: {}: packed row slice [{}, {}) not multiple of 16", ctx, r0, r0 + nrows_slice);
    }
    if (m.rot_out > 1 && ((r0 % m.rot_out) != 0 || (nrows_slice % m.rot_out) != 0)) {
      vx::fail("bind_dense_fitq: {}: packed row slice [{}, {}) misaligned with rot_out={}",
               ctx, r0, r0 + nrows_slice, m.rot_out);
    }
    if (m.input_major) {
      const size_t full_nt = static_cast<size_t>(m.nrows / 16);
      const size_t slice_nt = static_cast<size_t>(nrows_slice / 16);
      const size_t kt_n = static_cast<size_t>(m.ncols / 16);
      const size_t W = static_cast<size_t>(m.tile_words);
      const size_t nt0 = static_cast<size_t>(r0 / 16);
      s.owned_streams.resize(kt_n * slice_nt * W);
      const uint32_t* src_st = m.eff_streams();
      for (size_t kt = 0; kt < kt_n; ++kt) {
        std::memcpy(s.owned_streams.data() + kt * slice_nt * W,
                    src_st + (kt * full_nt + nt0) * W,
                    slice_nt * W * sizeof(uint32_t));
      }
      s.streams = s.owned_streams.data();
      s.streams_bytes = s.owned_streams.size() * sizeof(uint32_t);
      s.s_row_f32 = m.eff_s_row_f32() + r0;
      s.s_row_bytes = static_cast<size_t>(nrows_slice) * sizeof(float);
    } else {
      const size_t row_tile_words = static_cast<size_t>(m.ncols / 16) * static_cast<size_t>(m.tile_words);
      s.streams = m.eff_streams() + static_cast<size_t>(r0 / 16) * row_tile_words;
      s.streams_bytes = static_cast<size_t>(nrows_slice / 16) * row_tile_words * sizeof(uint32_t);
      s.s_row = m.s_row + r0;
      s.s_row_bytes = static_cast<size_t>(nrows_slice) * sizeof(uint16_t);
    }
  } else if (m.is_plain8()) {
    if (m.rot_out > 1 && ((r0 % m.rot_out) != 0 || (nrows_slice % m.rot_out) != 0)) {
      vx::fail("bind_dense_fitq: {}: plain8 row slice [{}, {}) misaligned with rot_out={}",
               ctx, r0, r0 + nrows_slice, m.rot_out);
    }
    s.u8 = m.u8 + static_cast<size_t>(r0) * static_cast<size_t>(m.ncols);
    s.streams_bytes = static_cast<size_t>(nrows_slice) * static_cast<size_t>(m.ncols);
    if (m.is_fitq2) {
      s.s_row_f32 = m.eff_s_row_f32() + r0;
      s.s_row_bytes = static_cast<size_t>(nrows_slice) * sizeof(float);
    } else {
      s.s_row = m.s_row + r0;
      s.s_row_bytes = static_cast<size_t>(nrows_slice) * sizeof(uint16_t);
    }
  } else if (m.is_exact()) {
    const size_t eb = vx::fitq::exact_dtype_bytes(m.exact_dtype);
    s.exact_data = m.exact_data + static_cast<size_t>(r0) * static_cast<size_t>(m.ncols) * eb;
    s.streams_bytes = static_cast<size_t>(nrows_slice) * static_cast<size_t>(m.ncols) * eb;
    s.s_row = nullptr;
    s.s_row_f32 = nullptr;
    s.s_row_bytes = 0;
  }
  const uint32_t* src_signs = m.eff_out_signs();
  if (src_signs && m.rot_out > 1) {
    const size_t n_words = static_cast<size_t>((nrows_slice + 31) / 32);
    s.out_signs_bytes = n_words * sizeof(uint32_t);
    if ((r0 & 31) == 0) {
      s.out_signs = src_signs + (r0 >> 5);
    } else {
      s.owned_out_signs.assign(n_words, 0u);
      for (int i = 0; i < nrows_slice; ++i) {
        const int src_bit = r0 + i;
        if ((src_signs[src_bit >> 5] >> (src_bit & 31)) & 1u) {
          s.owned_out_signs[static_cast<size_t>(i >> 5)] |= (1u << (i & 31));
        }
      }
      s.out_signs = s.owned_out_signs.data();
    }
  } else {
    s.out_signs = nullptr;
    s.out_signs_bytes = 0;
  }
  s.total_bytes = s.streams_bytes + s.s_row_bytes + s.out_signs_bytes;
  return s;
}

uint32_t matrix_view_to_ggml(const Fitq1MatrixView& mv) {
  if (mv.is_packed()) {
    return mv.is_fitq2 ? code_v2_to_approx_ggml(static_cast<vx::fitq2::Fitq2Code>(mv.code))
                       : code_to_approx_ggml(static_cast<vx::fitq::CodeType>(mv.code));
  }
  if (mv.is_exact()) return exact_dtype_to_ggml(mv.exact_dtype);
  return static_cast<uint32_t>(vx::GgmlType::Q8_0);
}

const vx::fitq::TensorRecord* find_first(const vx::fitq::FitqFile& ff,
                                         const std::string& prefix,
                                         std::initializer_list<std::string_view> names) {
  for (std::string_view n : names) {
    const std::string full = prefix + std::string(n);
    if (const auto* r = ff.find(full)) return r;
  }
  return nullptr;
}

std::vector<float> decode_norm_vec(const vx::fitq::FitqFile& ff, const vx::fitq::TensorRecord* rec, bool add_one) {
  if (!rec) return {};
  std::vector<float> v;
  vx::fitq::decode_exact_f32(ff, *rec, v);
  if (add_one) {
    for (float& x : v) x += 1.0f;
  }
  return v;
}

std::string format_code_hist(const std::map<std::string, int>& hist) {
  std::string s;
  for (const auto& [k, cnt] : hist) {
    if (!s.empty()) s += "/";
    s += k;
  }
  return s.empty() ? "none" : s;
}

}  // namespace

bool is_fitq2_path(const std::filesystem::path& path) {
  return !resolve_fitq2_folder(path).empty();
}

bool is_fitq2_drafter_path(const std::filesystem::path& path) {
  const auto folder = resolve_fitq2_folder(path);
  if (folder.empty()) return false;
  try {
    const std::filesystem::path man = folder / vx::fitq2::kFitq2ManifestName;
    std::ifstream in(man, std::ios::binary);
    if (!in) return false;
    nlohmann::json j = nlohmann::json::parse(in);
    if (!j.is_object() || !j.contains("meta") || !j["meta"].is_object()) return false;
    const auto& meta = j["meta"];
    if (meta.contains("drafter") && meta["drafter"].is_object() && !meta["drafter"].empty()) {
      return true;
    }
    const std::filesystem::path cfg_p = folder / "config.json";
    std::error_code ec;
    if (std::filesystem::is_regular_file(cfg_p, ec) && !ec) {
      std::ifstream cf(cfg_p, std::ios::binary);
      nlohmann::json cj;
      if (cf && (cf >> cj) && cj.is_object()) {
        if (cj.contains("dflash_config") && cj["dflash_config"].is_object() &&
            (cj["dflash_config"].contains("target_layer_ids") || cj["dflash_config"].contains("target_layers"))) {
          return true;
        }
        if (cj.contains("architectures") && cj["architectures"].is_array()) {
          for (const auto& a : cj["architectures"]) {
            if (a.is_string() && a.get<std::string>().find("DFlash") != std::string::npos) return true;
          }
        }
      }
    }
  } catch (...) {
  }
  return false;
}

bool is_fitq2_vision_path(const std::filesystem::path& path) {
  const auto folder = resolve_fitq2_folder(path);
  if (folder.empty()) return false;
  try {
    const std::filesystem::path man = folder / vx::fitq2::kFitq2ManifestName;
    std::ifstream in(man, std::ios::binary);
    if (!in) return false;
    nlohmann::json j = nlohmann::json::parse(in);
    if (!j.is_object() || !j.contains("tensors") || !j["tensors"].is_object()) return false;
    for (auto it = j["tensors"].begin(); it != j["tensors"].end(); ++it) {
      const std::string& k = it.key();
      if (k.rfind("model.vision_tower.", 0) == 0 || k.rfind("vision_tower.", 0) == 0 ||
          k.rfind("model.visual.", 0) == 0 || k.rfind("v.blk.", 0) == 0) {
        return true;
      }
    }
  } catch (...) {
  }
  return false;
}

bool is_any_fitq_path(const std::filesystem::path& path) {
  return vx::fitq::FitqFile::is_fitq_path(path) || is_fitq2_path(path);
}

void Fitq1DenseWeights::decode_embedding_row(int32_t token_id, float* out_f32, float scale) const {
  if (is_fitq2) {
    if (!file_v2 || !embed_rec_v2) {
      vx::fail("Fitq1DenseWeights::decode_embedding_row: FITQ 2.0 embedding record not bound");
    }
    if (token_id < 0 || token_id >= spec.n_vocab) {
      vx::fail("Fitq1DenseWeights::decode_embedding_row: token_id {} out of [0, {})", token_id, spec.n_vocab);
    }
    if (embed_rec_v2->kind == vx::fitq2::StorageKind::Int8Row) {
      file_v2->decode_int8row_row_f32(*embed_rec_v2, token_id, out_f32);
    } else if (embed_rec_v2->kind == vx::fitq2::StorageKind::PackedRow) {
      file_v2->decode_packedrow_row_f32(*embed_rec_v2, token_id, out_f32);
    } else if (embed_rec_v2->kind == vx::fitq2::StorageKind::Exact) {
      const int d = spec.n_embd;
      const size_t elem_b = vx::fitq2::exact_dtype_bytes(embed_rec_v2->dtype);
      const uint8_t* row = file_v2->data_ptr(*embed_rec_v2) +
                           static_cast<size_t>(token_id) * static_cast<size_t>(d) * elem_b;
      if (embed_rec_v2->dtype == vx::fitq2::ExactDtype::BF16) {
        const auto* p = reinterpret_cast<const uint16_t*>(row);
        for (int i = 0; i < d; ++i) out_f32[i] = vx::fitq2::bf16_bits_to_f32(p[i]);
      } else if (embed_rec_v2->dtype == vx::fitq2::ExactDtype::F16) {
        const auto* p = reinterpret_cast<const uint16_t*>(row);
        for (int i = 0; i < d; ++i) out_f32[i] = vx::fitq2::f16_bits_to_f32(p[i]);
      } else if (embed_rec_v2->dtype == vx::fitq2::ExactDtype::F32) {
        std::memcpy(out_f32, row, static_cast<size_t>(d) * sizeof(float));
      } else {
        vx::fail("Fitq1DenseWeights::decode_embedding_row: unsupported FITQ 2.0 exact embedding dtype");
      }
    } else {
      vx::fail("Fitq1DenseWeights::decode_embedding_row: unsupported FITQ 2.0 embedding kind '{}'",
               vx::fitq2::storage_kind_name(embed_rec_v2->kind));
    }
    if (scale != 1.0f) {
      for (int i = 0; i < spec.n_embd; ++i) out_f32[i] *= scale;
    }
    return;
  }
  if (!file || !embed_rec) {
    vx::fail("Fitq1DenseWeights::decode_embedding_row: embedding record not bound");
  }
  if (token_id < 0 || token_id >= spec.n_vocab) {
    vx::fail("Fitq1DenseWeights::decode_embedding_row: token_id {} out of [0, {})", token_id, spec.n_vocab);
  }
  if (embed_rec->kind == vx::fitq::StorageKind::Int8Row) {
    vx::fitq::decode_int8row_row_f32(*file, *embed_rec, token_id, out_f32);
  } else if (embed_rec->kind == vx::fitq::StorageKind::PackedRow) {
    vx::fitq::decode_packedrow_row_f32(*file, *embed_rec, token_id, out_f32);
  } else if (embed_rec->kind == vx::fitq::StorageKind::Exact) {
    const int d = spec.n_embd;
    const size_t elem_b = vx::fitq::exact_dtype_bytes(embed_rec->dtype);
    const uint8_t* row = file->part_data(embed_rec->data) + static_cast<size_t>(token_id) * static_cast<size_t>(d) * elem_b;
    if (embed_rec->dtype == vx::fitq::ExactDtype::BF16) {
      const auto* p = reinterpret_cast<const uint16_t*>(row);
      for (int i = 0; i < d; ++i) out_f32[i] = vx::fitq::bf16_bits_to_f32(p[i]);
    } else if (embed_rec->dtype == vx::fitq::ExactDtype::F16) {
      const auto* p = reinterpret_cast<const uint16_t*>(row);
      for (int i = 0; i < d; ++i) out_f32[i] = vx::fitq::f16_bits_to_f32(p[i]);
    } else if (embed_rec->dtype == vx::fitq::ExactDtype::F32) {
      std::memcpy(out_f32, row, static_cast<size_t>(d) * sizeof(float));
    } else {
      vx::fail("Fitq1DenseWeights::decode_embedding_row: unsupported exact embedding dtype");
    }
  } else {
    vx::fail("Fitq1DenseWeights::decode_embedding_row: unsupported embedding storage kind '{}'",
             vx::fitq::storage_kind_name(embed_rec->kind));
  }
  if (scale != 1.0f) {
    for (int i = 0; i < spec.n_embd; ++i) out_f32[i] *= scale;
  }
}

Fitq1DenseWeights bind_dense_fitq2(const std::filesystem::path& path,
                                   const vx::fitq2::OpenOptions& open_opts) {
  Fitq1DenseWeights out;
  out.is_fitq2 = true;
  out.file_v2 = std::make_shared<vx::fitq2::Fitq2Model>(vx::fitq2::Fitq2Model::open(path, open_opts));
  const auto& fm = *out.file_v2;
  out.a8_block_size = fm.a8_block_size().value_or(0);

  if (!fm.meta_drafter_json().empty()) {
    vx::fail("bind_dense_fitq2: '{}' is a standalone DFlash drafter checkpoint, not a Dense LM",
             vx::platform::path_to_utf8(path));
  }

  nlohmann::json root_cfg;
  const std::filesystem::path cfg_path = fm.folder() / "config.json";
  if (std::filesystem::exists(cfg_path)) {
    std::ifstream in(cfg_path, std::ios::binary);
    if (!in) vx::fail("bind_dense_fitq2: failed to open '{}'", vx::platform::path_to_utf8(cfg_path));
    in >> root_cfg;
  } else if (!fm.meta_model_json().empty()) {
    root_cfg = nlohmann::json::parse(fm.meta_model_json());
    if (root_cfg.contains("config") && root_cfg["config"].is_object()) {
      root_cfg = root_cfg["config"];
    }
  } else {
    vx::fail("bind_dense_fitq2: missing companion config.json and meta.model config for '{}'",
             vx::platform::path_to_utf8(path));
  }

  const nlohmann::json& tc = (root_cfg.contains("text_config") && root_cfg["text_config"].is_object())
                                 ? root_cfg["text_config"]
                                 : root_cfg;

  // Reject MoE models cleanly so CUDAXceed routes them to the MoE engine.
  if (json_obj_is_moe(tc) || json_obj_is_moe(root_cfg)) {
    vx::fail("bind_dense_fitq2: '{}' has multiple routed experts (MoE model)", vx::platform::path_to_utf8(path));
  }
  {
    std::string mt = json_str_or(tc, "model_type", json_str_or(root_cfg, "model_type", fm.model_type()));
    for (char& ch : mt) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (mt.find("moe") != std::string::npos || mt.find("qwen4") != std::string::npos ||
        mt.find("deepseek_v4") != std::string::npos || mt.find("nemochonk") != std::string::npos ||
        mt.find("mistral5") != std::string::npos || mt.find("hy_v4") != std::string::npos ||
        mt.find("hy4") != std::string::npos) {
      vx::fail("bind_dense_fitq2: '{}' has MoE model_type '{}'", vx::platform::path_to_utf8(path), mt);
    }
  }
  const std::string exp_key = fm.names().experts;
  for (const auto& rec : fm.records()) {
    const bool matches_named_experts =
        !exp_key.empty() &&
        (rec.name.find("." + exp_key + ".") != std::string::npos ||
         rec.name.find("." + exp_key + "_") != std::string::npos ||
         rec.name.rfind(exp_key + ".", 0) == 0);
    if (matches_named_experts ||
        rec.name.find(".experts.") != std::string::npos ||
        rec.name.find("ffn_gate_exps") != std::string::npos ||
        rec.name.find(".moe.") != std::string::npos) {
      vx::fail("bind_dense_fitq2: '{}' contains MoE tensor '{}'", vx::platform::path_to_utf8(path), rec.name);
    }
    if (rec.name.rfind("model.vision_tower.", 0) == 0 || rec.name.rfind("vision_tower.", 0) == 0 ||
        rec.name.rfind("model.visual.", 0) == 0) {
      out.has_vision_weights = true;
      out.vision_fitq2_path = fm.folder();
    }
  }

  const std::filesystem::path tok_path = fm.folder() / "tokenizer.json";
  if (std::filesystem::exists(tok_path)) {
    out.tokenizer_json_path = tok_path;
  }

  auto& s = out.spec;
  s.is_fitq1_container = false;
  s.is_fitq2_container = true;
  s.fitq2_a8_block_size = out.a8_block_size;
  s.fitq1_force_a16 = false;
  s.name = vx::platform::path_to_utf8(fm.folder().filename());
  if (s.name.empty()) s.name = "fitq2-model";
  s.arch_str = json_str_or(tc, "model_type", json_str_or(root_cfg, "model_type", fm.model_type()));
  s.family = detect_family_str(s.arch_str);
  if (s.family == axd::model::Family::GenericDense && root_cfg.contains("architectures") &&
      root_cfg["architectures"].is_array() && !root_cfg["architectures"].empty() &&
      root_cfg["architectures"][0].is_string()) {
    s.family = detect_family_str(root_cfg["architectures"][0].get<std::string>());
  }

  const std::filesystem::path tok_cfg_path = fm.folder() / "tokenizer_config.json";
  if (std::filesystem::exists(tok_cfg_path)) {
    try {
      std::ifstream in(tok_cfg_path, std::ios::binary);
      nlohmann::json j;
      if (in && (in >> j)) {
        if (j.contains("chat_template") && j["chat_template"].is_string()) {
          s.chat_template_hint = axd::model::detect_chat_template_from_jinja(j["chat_template"].get<std::string>());
        }
        if (j.contains("eos_token")) {
          if (j["eos_token"].is_string()) {
            s.extra_eos_token_str = j["eos_token"].get<std::string>();
          } else if (j["eos_token"].is_object() && j["eos_token"].contains("content") &&
                     j["eos_token"]["content"].is_string()) {
            s.extra_eos_token_str = j["eos_token"]["content"].get<std::string>();
          }
        }
      }
    } catch (...) {
    }
  }
  if (s.chat_template_hint == axd::model::ChatTemplateKind::Auto) {
    const std::filesystem::path jinja_path = fm.folder() / "chat_template.jinja";
    if (std::filesystem::exists(jinja_path)) {
      try {
        std::ifstream in(jinja_path, std::ios::binary);
        if (in) {
          std::string tmpl((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
          if (!tmpl.empty()) {
            s.chat_template_hint = axd::model::detect_chat_template_from_jinja(tmpl);
          }
        }
      } catch (...) {
      }
    }
  }
  auto append_eos_ids = [&](const nlohmann::json& j) {
    if (!j.contains("eos_token_id")) return;
    const auto& eid = j["eos_token_id"];
    auto push_unique = [&](int32_t id) {
      if (id < 0) return;
      if (std::find(s.extra_eos_token_ids.begin(), s.extra_eos_token_ids.end(), id) == s.extra_eos_token_ids.end()) {
        s.extra_eos_token_ids.push_back(id);
      }
    };
    if (eid.is_number_integer()) push_unique(eid.get<int32_t>());
    else if (eid.is_array()) {
      for (const auto& el : eid) {
        if (el.is_number_integer()) push_unique(el.get<int32_t>());
      }
    }
  };
  append_eos_ids(tc);
  append_eos_ids(root_cfg);
  const std::filesystem::path gen_cfg_path = fm.folder() / "generation_config.json";
  if (std::filesystem::exists(gen_cfg_path)) {
    try {
      std::ifstream in(gen_cfg_path, std::ios::binary);
      nlohmann::json j;
      if (in && (in >> j)) append_eos_ids(j);
    } catch (...) {
    }
  }

  const bool is_muse = (s.family == axd::model::Family::MuseGlimmer);
  const bool is_gemma = (s.family == axd::model::Family::Gemma4 || s.family == axd::model::Family::Gemma3 ||
                         s.family == axd::model::Family::Gemma2);
  const bool is_gemma_centered = (s.family == axd::model::Family::Gemma3 || s.family == axd::model::Family::Gemma2);

  const std::string act_str =
      json_str_or(tc, "hidden_activation", json_str_or(tc, "hidden_act", is_gemma ? "gelu_pytorch_tanh" : "silu"));
  if (act_str.find("gelu") != std::string::npos) s.act = axd::model::ActKind::GeGLU;
  else if (act_str.find("relu") != std::string::npos) s.act = axd::model::ActKind::ReLU;
  else s.act = axd::model::ActKind::SwiGLU;

  s.n_layer = json_num_or<int>(tc, "num_hidden_layers", json_num_or<int>(tc, "n_layer", 0));
  s.n_embd = json_num_or<int>(tc, "hidden_size", json_num_or<int>(tc, "n_embd", 0));
  s.n_vocab = json_num_or<int>(tc, "vocab_size", 0);
  s.ctx_train = json_num_or<int>(tc, "max_position_embeddings", json_num_or<int>(tc, "n_positions", 32768));
  const bool has_ln_eps_key =
      ((tc.contains("layer_norm_eps") && tc["layer_norm_eps"].is_number()) ||
       (tc.contains("layer_norm_epsilon") && tc["layer_norm_epsilon"].is_number())) &&
      !(tc.contains("rms_norm_eps") && tc["rms_norm_eps"].is_number());
  s.norm_kind = has_ln_eps_key ? axd::model::NormKind::LayerNorm : axd::model::NormKind::RMSNorm;
  s.rms_eps = has_ln_eps_key
                  ? json_num_or<float>(tc, "layer_norm_eps", json_num_or<float>(tc, "layer_norm_epsilon", 1e-5f))
                  : json_num_or<float>(tc, "rms_norm_eps", is_muse ? 1e-5f : 1e-6f);
  s.post_rms_eps = json_num_or<float>(tc, "post_norm_eps", is_muse ? 1e-8f : 0.0f);
  s.has_embed_norm = is_muse;
  s.norm_add_unit_offset = false;
  s.rope_neox = !json_bool_or(tc, "rope_interleaved", false);
  s.embd_scale = is_gemma ? std::sqrt(static_cast<float>(s.n_embd)) : 1.0f;
  s.output_multiplier = json_num_or<float>(tc, "output_multiplier", is_muse ? 0.19611613513818404f : 1.0f);
  s.final_logit_softcap = json_num_or<float>(tc, "final_logit_softcapping", 0.0f);
  s.tied_lm_head = json_bool_or(tc, "tie_word_embeddings", false);

  auto parse_tok_id = [&](const char* key) -> int32_t {
    if (tc.contains(key)) {
      if (tc[key].is_number_integer()) return tc[key].get<int32_t>();
      if (tc[key].is_array() && !tc[key].empty() && tc[key][0].is_number_integer()) return tc[key][0].get<int32_t>();
    }
    if (root_cfg.contains(key)) {
      if (root_cfg[key].is_number_integer()) return root_cfg[key].get<int32_t>();
      if (root_cfg[key].is_array() && !root_cfg[key].empty() && root_cfg[key][0].is_number_integer()) {
        return root_cfg[key][0].get<int32_t>();
      }
    }
    return -1;
  };
  out.bos_id = parse_tok_id("bos_token_id");
  out.eos_id = parse_tok_id("eos_token_id");
  if (out.eos_id < 0 && !s.extra_eos_token_ids.empty()) out.eos_id = s.extra_eos_token_ids[0];
  out.pad_id = parse_tok_id("pad_token_id");

  const std::string emb_name = !fm.names().embedding.empty() ? fm.names().embedding : "model.embed_tokens.weight";
  out.embed_rec_v2 = fm.find(emb_name);
  if (!out.embed_rec_v2) out.embed_rec_v2 = fm.find("model.language_model.embed_tokens.weight");
  if (!out.embed_rec_v2) out.embed_rec_v2 = fm.find("model.embed_tokens.weight");
  if (!out.embed_rec_v2) out.embed_rec_v2 = fm.find("transformer.wte.weight");
  if (!out.embed_rec_v2) vx::fail("bind_dense_fitq2: cannot locate embedding tensor '{}'", emb_name);

  const std::string head_name = !fm.names().head.empty() ? fm.names().head : "lm_head.weight";
  const auto* head_rec = fm.find(head_name);
  if (!head_rec) head_rec = fm.find("lm_head.weight");
  if (!head_rec) head_rec = out.embed_rec_v2;
  if (!head_rec) vx::fail("bind_dense_fitq2: cannot locate lm_head tensor '{}'", head_name);
  out.head = bind_matrix_v2(fm, *head_rec, out.a8_block_size);
  s.tied_lm_head = (head_rec == out.embed_rec_v2);

  if (s.n_vocab <= 0) s.n_vocab = out.head.nrows;
  if (s.n_embd <= 0) s.n_embd = out.head.ncols;

  std::string layer_prefix = fm.names().layers;
  if (layer_prefix.empty()) {
    if (fm.find("model.language_model.layers.0.input_layernorm.weight")) {
      layer_prefix = "model.language_model.layers.";
    } else if (fm.find("transformer.h.0.ln_1.weight")) {
      layer_prefix = "transformer.h.";
    } else {
      layer_prefix = "model.layers.";
    }
  }
  if (!layer_prefix.empty() && layer_prefix.back() != '.') layer_prefix.push_back('.');

  std::string norm_prefix = "model.";
  if (layer_prefix.find("language_model") != std::string::npos) {
    norm_prefix = "model.language_model.";
  } else if (layer_prefix.find("transformer.") != std::string::npos) {
    norm_prefix = "transformer.";
  }
  const auto* out_norm_rec = find_first_v2(fm, norm_prefix, {"norm.weight", "final_layernorm.weight", "ln_f.weight"});
  if (!out_norm_rec) out_norm_rec = fm.find("model.norm.weight");
  if (!out_norm_rec) vx::fail("bind_dense_fitq2: missing final norm tensor '{}norm.weight'", norm_prefix);
  out.output_norm = decode_norm_vec_v2(fm, out_norm_rec, /*add_one=*/is_gemma_centered);
  const auto* out_norm_bias_rec = find_first_v2(fm, norm_prefix, {"norm.bias", "final_layernorm.bias", "ln_f.bias"});
  if (out_norm_bias_rec) {
    out.output_norm_bias = decode_norm_vec_v2(fm, out_norm_bias_rec, false);
    s.norm_kind = axd::model::NormKind::LayerNorm;
  }

  if (s.n_layer <= 0) vx::fail("bind_dense_fitq2: invalid num_hidden_layers={}", s.n_layer);
  s.layers.resize(static_cast<size_t>(s.n_layer));
  out.layers.resize(static_cast<size_t>(s.n_layer));
  s.layer_attn_bytes.assign(static_cast<size_t>(s.n_layer), 0);
  s.layer_ffn_bytes.assign(static_cast<size_t>(s.n_layer), 0);

  uint64_t embd_bytes = 0;
  for (const auto& [pn, pl] : out.embed_rec_v2->parts) {
    (void)pn;
    embd_bytes += pl.nbytes;
  }
  s.bytes_embd = embd_bytes;
  s.bytes_head = out.head.total_bytes + out.head.sign_in_bytes;
  s.bytes_norms = static_cast<uint64_t>(out.output_norm.size() + out.output_norm_bias.size()) * sizeof(float);
  s.embd_type = static_cast<uint32_t>(vx::GgmlType::Q8_0);
  s.head_type = matrix_view_to_ggml(out.head);

  const int default_n_head = json_num_or<int>(tc, "num_attention_heads", json_num_or<int>(tc, "n_head", 32));
  const int default_n_kv = json_num_or<int>(tc, "num_key_value_heads", default_n_head);
  const int default_head_dim = json_num_or<int>(tc, "head_dim", s.n_embd / std::max(1, default_n_head));
  const int default_n_ff = json_num_or<int>(tc, "intermediate_size", json_num_or<int>(tc, "n_inner", 0));
  const int default_swa = (tc.contains("sliding_window") && tc["sliding_window"].is_number_integer())
                              ? tc["sliding_window"].get<int>()
                              : (is_muse ? 2048 : 0);
  const int gemma3_swa_pattern = json_num_or<int>(tc, "sliding_window_pattern", 6);
  const float query_pre_attn_scalar = json_num_or<float>(tc, "query_pre_attn_scalar", 0.0f);
  const float default_qk_scale = json_num_or<float>(tc, "qk_scale_factor", is_muse ? 3.87f : 1.0f);
  const float default_attn_softcap = json_num_or<float>(tc, "attn_logit_softcapping", 0.0f);
  double default_rope_theta = json_num_or<double>(tc, "rope_theta", is_muse ? 500000.0 : 10000.0);
  double local_rope_theta = json_num_or<double>(tc, "rope_local_base_freq", default_rope_theta);
  double top_partial_rotary = json_num_or<double>(tc, "partial_rotary_factor", 1.0);
  double global_rope_prop = 1.0;
  bool global_rope_is_prop = false;

  axd::model::RopeScalingKind global_rope_kind = axd::model::RopeScalingKind::None;
  float rope_factor = 1.0f, llama3_rope_low = 1.0f, llama3_rope_high = 4.0f;
  int rope_orig_ctx = json_num_or<int>(tc, "original_max_position_embeddings", 8192);
  float yarn_beta_fast = 32.0f, yarn_beta_slow = 1.0f, yarn_mscale = 1.0f, yarn_mscale_all_dim = 0.0f;
  float rope_attn_factor = 0.0f;
  std::vector<float> rope_short_factor, rope_long_factor;

  auto parse_rope_scaling_obj = [&](const nlohmann::json& rs) {
    const std::string rtype = json_str_or(rs, "rope_type", json_str_or(rs, "type", ""));
    if (rtype == "llama3") {
      global_rope_kind = axd::model::RopeScalingKind::Llama3;
      rope_factor = json_num_or<float>(rs, "factor", 8.0f);
      llama3_rope_low = json_num_or<float>(rs, "low_freq_factor", 1.0f);
      llama3_rope_high = json_num_or<float>(rs, "high_freq_factor", 4.0f);
      rope_orig_ctx = json_num_or<int>(rs, "original_max_position_embeddings", 8192);
    } else if (rtype == "linear") {
      global_rope_kind = axd::model::RopeScalingKind::Linear;
      rope_factor = json_num_or<float>(rs, "factor", 1.0f);
    } else if (rtype == "yarn") {
      global_rope_kind = axd::model::RopeScalingKind::YaRN;
      rope_factor = json_num_or<float>(rs, "factor", 1.0f);
      rope_orig_ctx = json_num_or<int>(rs, "original_max_position_embeddings", rope_orig_ctx);
      yarn_beta_fast = json_num_or<float>(rs, "beta_fast", 32.0f);
      yarn_beta_slow = json_num_or<float>(rs, "beta_slow", 1.0f);
      yarn_mscale = json_num_or<float>(rs, "mscale", 1.0f);
      yarn_mscale_all_dim = json_num_or<float>(rs, "mscale_all_dim", 0.0f);
      rope_attn_factor = json_num_or<float>(rs, "attention_factor", 0.0f);
    } else if (rtype == "longrope" || rtype == "su") {
      global_rope_kind = axd::model::RopeScalingKind::LongRoPE;
      rope_factor = json_num_or<float>(
          rs, "factor", static_cast<float>(s.ctx_train) / static_cast<float>(std::max(1, rope_orig_ctx)));
      rope_orig_ctx = json_num_or<int>(rs, "original_max_position_embeddings", rope_orig_ctx);
      rope_attn_factor = json_num_or<float>(rs, "attention_factor", 0.0f);
      if (rs.contains("short_factor") && rs["short_factor"].is_array()) {
        rope_short_factor.clear();
        for (const auto& v : rs["short_factor"]) {
          if (v.is_number()) rope_short_factor.push_back(v.get<float>());
        }
      }
      if (rs.contains("long_factor") && rs["long_factor"].is_array()) {
        rope_long_factor.clear();
        for (const auto& v : rs["long_factor"]) {
          if (v.is_number()) rope_long_factor.push_back(v.get<float>());
        }
      }
    }
  };
  if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
    const auto& rp = tc["rope_parameters"];
    if (rp.contains("full_attention") && rp["full_attention"].is_object()) {
      const auto& fa = rp["full_attention"];
      default_rope_theta = json_num_or<double>(fa, "rope_theta", 1000000.0);
      global_rope_prop = json_num_or<double>(fa, "partial_rotary_factor", 1.0);
      global_rope_is_prop = (json_str_or(fa, "rope_type", "") == "proportional") || (global_rope_prop < 1.0);
      if (rp.contains("sliding_attention") && rp["sliding_attention"].is_object()) {
        local_rope_theta = json_num_or<double>(rp["sliding_attention"], "rope_theta", 10000.0);
      }
      parse_rope_scaling_obj(fa);
    } else {
      default_rope_theta = json_num_or<double>(rp, "rope_theta", default_rope_theta);
      parse_rope_scaling_obj(rp);
    }
  }
  if (tc.contains("rope_scaling") && tc["rope_scaling"].is_object()) {
    parse_rope_scaling_obj(tc["rope_scaling"]);
  }

  const bool centered_layer_norms = is_muse || is_gemma_centered;
  std::map<std::string, int> attn_code_hist;
  std::map<std::string, int> ffn_code_hist;

  for (int l = 0; l < s.n_layer; ++l) {
    const std::string lpfx = layer_prefix + std::to_string(l) + ".";
    auto& ls = s.layers[static_cast<size_t>(l)];
    auto& lw = out.layers[static_cast<size_t>(l)];
    ls.layer_idx = l;

    const auto* r_in_norm = find_first_v2(fm, lpfx, {"input_layernorm.weight", "ln_1.weight"});
    const auto* r_in_norm_b = find_first_v2(fm, lpfx, {"input_layernorm.bias", "ln_1.bias"});
    const auto* r_pa_norm = find_first_v2(fm, lpfx, {"post_attention_layernorm.weight"});
    const auto* r_ff_norm = find_first_v2(fm, lpfx, {"pre_feedforward_layernorm.weight", "post_attention_layernorm.weight", "ln_2.weight"});
    const auto* r_ff_norm_b = find_first_v2(fm, lpfx, {"pre_feedforward_layernorm.bias", "post_attention_layernorm.bias", "ln_2.bias"});
    const auto* r_pf_norm = find_first_v2(fm, lpfx, {"post_feedforward_layernorm.weight"});
    const bool has_explicit_pre_ff = (find_first_v2(fm, lpfx, {"pre_feedforward_layernorm.weight"}) != nullptr);

    if (!r_in_norm || !r_ff_norm) {
      vx::fail("bind_dense_fitq2: layer {} missing input_layernorm or ffn norm (prefix='{}')", l, lpfx);
    }
    lw.attn_norm = decode_norm_vec_v2(fm, r_in_norm, centered_layer_norms);
    lw.ffn_norm = decode_norm_vec_v2(fm, r_ff_norm, centered_layer_norms);
    if (r_in_norm_b) {
      lw.attn_norm_bias = decode_norm_vec_v2(fm, r_in_norm_b, false);
      s.norm_kind = axd::model::NormKind::LayerNorm;
      ls.has_norm_bias = true;
    }
    if (r_ff_norm_b) {
      lw.ffn_norm_bias = decode_norm_vec_v2(fm, r_ff_norm_b, false);
      s.norm_kind = axd::model::NormKind::LayerNorm;
      ls.has_norm_bias = true;
    }
    if (has_explicit_pre_ff && r_pa_norm) {
      lw.post_attn_norm = decode_norm_vec_v2(fm, r_pa_norm, centered_layer_norms);
      ls.has_post_attn_norm = true;
    }
    if (r_pf_norm) {
      lw.post_ffn_norm = decode_norm_vec_v2(fm, r_pf_norm, centered_layer_norms);
      ls.has_post_ffn_norm = true;
    }

    const auto* r_wq = find_first_v2(fm, lpfx, {"self_attn.q_proj.weight"});
    const auto* r_wk = find_first_v2(fm, lpfx, {"self_attn.k_proj.weight"});
    const auto* r_wv = find_first_v2(fm, lpfx, {"self_attn.v_proj.weight"});
    const auto* r_wqkv = find_first_v2(fm, lpfx, {"self_attn.qkv_proj.weight", "self_attn.Wqkv.weight"});
    const auto* r_wg = find_first_v2(fm, lpfx, {"self_attn.gate_proj.weight"});
    const auto* r_wo = find_first_v2(fm, lpfx, {"self_attn.o_proj.weight", "self_attn.dense.weight", "attn.c_proj.weight"});
    const auto* r_fg = find_first_v2(fm, lpfx, {"mlp.gate_proj.weight"});
    const auto* r_fu = find_first_v2(fm, lpfx, {"mlp.up_proj.weight", "mlp.fc1.weight", "mlp.c_fc.weight"});
    const auto* r_fgu = find_first_v2(fm, lpfx, {"mlp.gate_up_proj.weight"});
    const auto* r_fd = find_first_v2(fm, lpfx, {"mlp.down_proj.weight", "mlp.fc2.weight", "mlp.c_proj.weight"});

    if (((!r_wq || !r_wk) && !r_wqkv) || !r_wo || (!r_fu && !r_fgu) || !r_fd) {
      vx::fail("bind_dense_fitq2: layer {} missing required attention or MLP matrices", l);
    }

    if (r_wq && r_wk) {
      lw.wq = bind_matrix_v2(fm, *r_wq, out.a8_block_size);
      lw.wk = bind_matrix_v2(fm, *r_wk, out.a8_block_size);
      if (r_wv) lw.wv = bind_matrix_v2(fm, *r_wv, out.a8_block_size);
    } else {
      lw.wqkv = bind_matrix_v2(fm, *r_wqkv, out.a8_block_size);
    }
    if (r_wg) lw.wgate = bind_matrix_v2(fm, *r_wg, out.a8_block_size);
    lw.wo = bind_matrix_v2(fm, *r_wo, out.a8_block_size);

    if (r_fgu && !r_fg && !r_fu) {
      const Fitq1MatrixView fgu = bind_matrix_v2(fm, *r_fgu, out.a8_block_size);
      if ((fgu.nrows & 1) != 0) {
        vx::fail("bind_dense_fitq2: layer {} fused gate_up_proj nrows={} must be even", l, fgu.nrows);
      }
      const int half_ff = fgu.nrows / 2;
      lw.ffn_gate = slice_matrix_rows_view(fgu, 0, half_ff, "mlp.gate_up_proj[gate]");
      lw.ffn_up = slice_matrix_rows_view(fgu, half_ff, half_ff, "mlp.gate_up_proj[up]");
      ls.has_ffn_gate = true;
    } else if (r_fg && r_fu) {
      lw.ffn_gate = bind_matrix_v2(fm, *r_fg, out.a8_block_size);
      lw.ffn_up = bind_matrix_v2(fm, *r_fu, out.a8_block_size);
      ls.has_ffn_gate = true;
    } else {
      lw.ffn_up = bind_matrix_v2(fm, *r_fu, out.a8_block_size);
      ls.has_ffn_gate = false;
      if (l == 0) {
        if (s.act == axd::model::ActKind::GeGLU) s.act = axd::model::ActKind::GELU;
        else if (s.act == axd::model::ActKind::SwiGLU) s.act = axd::model::ActKind::SiLU;
      }
    }
    lw.ffn_down = bind_matrix_v2(fm, *r_fd, out.a8_block_size);

    auto record_hist = [](std::map<std::string, int>& hist, const Fitq1MatrixView* mv) {
      if (!mv->valid()) return;
      if (mv->is_packed()) {
        if (const auto* cs = vx::fitq2::fitq2_code_spec(static_cast<vx::fitq2::Fitq2Code>(mv->code))) {
          hist[cs->name]++;
        }
      } else if (mv->is_plain8()) {
        hist["plain8"]++;
      } else if (mv->is_exact()) {
        hist[vx::fitq::exact_dtype_name(mv->exact_dtype)]++;
      }
    };
    for (const auto* mv : {&lw.wq, &lw.wk, &lw.wv, &lw.wqkv, &lw.wgate, &lw.wo}) record_hist(attn_code_hist, mv);
    for (const auto* mv : {&lw.ffn_gate, &lw.ffn_up, &lw.ffn_down}) record_hist(ffn_code_hist, mv);

    const auto* r_qn = find_first_v2(fm, lpfx, {"self_attn.q_norm.weight"});
    const auto* r_kn = find_first_v2(fm, lpfx, {"self_attn.k_norm.weight"});
    const auto* r_bq = find_first_v2(fm, lpfx, {"self_attn.q_proj.bias"});
    const auto* r_bk = find_first_v2(fm, lpfx, {"self_attn.k_proj.bias"});
    const auto* r_bv = find_first_v2(fm, lpfx, {"self_attn.v_proj.bias"});
    const auto* r_bqkv = find_first_v2(fm, lpfx, {"self_attn.qkv_proj.bias", "self_attn.Wqkv.bias"});
    const auto* r_bo = find_first_v2(fm, lpfx, {"self_attn.o_proj.bias", "self_attn.dense.bias", "attn.c_proj.bias"});
    const auto* r_bfg = find_first_v2(fm, lpfx, {"mlp.gate_proj.bias"});
    const auto* r_bfu = find_first_v2(fm, lpfx, {"mlp.up_proj.bias", "mlp.fc1.bias", "mlp.c_fc.bias"});
    const auto* r_bfgu = find_first_v2(fm, lpfx, {"mlp.gate_up_proj.bias"});
    const auto* r_bfd = find_first_v2(fm, lpfx, {"mlp.down_proj.bias", "mlp.fc2.bias", "mlp.c_proj.bias"});
    const auto* r_ls = find_first_v2(fm, lpfx, {"layer_scalar"});

    ls.k_eq_v = !lw.wqkv.valid() && !lw.wv.valid();
    ls.has_attn_gate = lw.wgate.valid();
    ls.has_v_norm = (s.family == axd::model::Family::Gemma4) || ls.k_eq_v;
    ls.qk_scale_factor = default_qk_scale;
    ls.n_ff = lw.ffn_up.nrows;
    if (ls.n_ff <= 0) ls.n_ff = default_n_ff;

    if (r_qn) {
      lw.q_norm = decode_norm_vec_v2(fm, r_qn, is_gemma_centered);
      ls.head_dim = static_cast<int>(lw.q_norm.size());
    } else {
      ls.head_dim = default_head_dim;
    }
    if (r_kn) lw.k_norm = decode_norm_vec_v2(fm, r_kn, is_gemma_centered);

    if (lw.wqkv.valid()) {
      ls.n_head = default_n_head;
      ls.n_head_kv = default_n_kv;
      const int expected = ls.q_dim() + 2 * ls.kv_dim();
      if (lw.wqkv.nrows != expected) {
        const int rem = lw.wqkv.nrows - ls.q_dim();
        if (rem > 0 && (rem % (2 * std::max(1, ls.head_dim))) == 0) {
          ls.n_head_kv = rem / (2 * ls.head_dim);
        } else {
          vx::fail("bind_dense_fitq2: layer {} fused qkv_proj nrows={} != q_dim+2*kv_dim={}", l, lw.wqkv.nrows, expected);
        }
      }
      if (r_bqkv) {
        auto bqkv = decode_norm_vec_v2(fm, r_bqkv, false);
        if (static_cast<int>(bqkv.size()) == ls.q_dim() + 2 * ls.kv_dim()) {
          lw.bq.assign(bqkv.begin(), bqkv.begin() + ls.q_dim());
          lw.bk.assign(bqkv.begin() + ls.q_dim(), bqkv.begin() + ls.q_dim() + ls.kv_dim());
          lw.bv.assign(bqkv.begin() + ls.q_dim() + ls.kv_dim(), bqkv.end());
        }
      }
    } else {
      ls.n_head = lw.wq.nrows / std::max(1, ls.head_dim);
      ls.n_head_kv = lw.wk.nrows / std::max(1, ls.head_dim);
      if (ls.n_head <= 0) ls.n_head = default_n_head;
      if (ls.n_head_kv <= 0) ls.n_head_kv = default_n_kv;
      if (r_bq) lw.bq = decode_norm_vec_v2(fm, r_bq, false);
      if (r_bk) lw.bk = decode_norm_vec_v2(fm, r_bk, false);
      if (r_bv) lw.bv = decode_norm_vec_v2(fm, r_bv, false);
    }
    ls.has_qkv_bias = !lw.bq.empty() || !lw.bk.empty() || !lw.bv.empty();

    if (r_bo) {
      lw.bo = decode_norm_vec_v2(fm, r_bo, false);
      ls.has_o_bias = !lw.bo.empty();
    }
    if (r_bfgu && !r_bfg && !r_bfu) {
      auto bfgu = decode_norm_vec_v2(fm, r_bfgu, false);
      if (static_cast<int>(bfgu.size()) == 2 * ls.n_ff) {
        lw.b_ffn_gate.assign(bfgu.begin(), bfgu.begin() + ls.n_ff);
        lw.b_ffn_up.assign(bfgu.begin() + ls.n_ff, bfgu.end());
      }
    } else {
      if (r_bfg) lw.b_ffn_gate = decode_norm_vec_v2(fm, r_bfg, false);
      if (r_bfu) lw.b_ffn_up = decode_norm_vec_v2(fm, r_bfu, false);
    }
    if (r_bfd) lw.b_ffn_down = decode_norm_vec_v2(fm, r_bfd, false);
    ls.has_ffn_bias = !lw.b_ffn_gate.empty() || !lw.b_ffn_up.empty() || !lw.b_ffn_down.empty();

    ls.has_qk_norm = (!lw.q_norm.empty() && !lw.k_norm.empty()) || is_muse;
    if (ls.has_qk_norm && lw.q_norm.empty()) {
      lw.q_norm.assign(static_cast<size_t>(ls.head_dim), ls.qk_scale_factor);
    }
    if (ls.has_qk_norm && lw.k_norm.empty()) {
      lw.k_norm.assign(static_cast<size_t>(ls.head_dim), 1.0f);
    }
    if (r_ls) {
      auto sv = decode_norm_vec_v2(fm, r_ls, false);
      if (!sv.empty()) {
        lw.layer_scalar = sv[0];
        lw.has_layer_scalar = true;
        ls.has_layer_scalar = true;
      }
    }

    bool is_sliding = false;
    if (tc.contains("layer_types") && tc["layer_types"].is_array() &&
        static_cast<size_t>(l) < tc["layer_types"].size() &&
        tc["layer_types"][static_cast<size_t>(l)].is_string()) {
      const std::string lt_str = tc["layer_types"][static_cast<size_t>(l)].get<std::string>();
      is_sliding = (lt_str.find("sliding") != std::string::npos);
    } else if (default_swa > 0) {
      if (is_muse) is_sliding = ((l % 4) != 3);
      else if (s.family == axd::model::Family::Gemma4) is_sliding = !ls.k_eq_v && (((l + 1) % 6) != 0);
      else if (s.family == axd::model::Family::Gemma3) is_sliding = (((l + 1) % std::max(1, gemma3_swa_pattern)) != 0);
      else if (s.family == axd::model::Family::Gemma2) is_sliding = ((l % 2) == 0);
      else is_sliding = true;
    }
    ls.is_sliding = is_sliding;
    ls.sliding_window = is_sliding ? default_swa : 0;

    double rope_theta_l = default_rope_theta;
    if (tc.contains("layer_rope_theta") && tc["layer_rope_theta"].is_array() &&
        static_cast<size_t>(l) < tc["layer_rope_theta"].size() &&
        tc["layer_rope_theta"][static_cast<size_t>(l)].is_number()) {
      rope_theta_l = tc["layer_rope_theta"][static_cast<size_t>(l)].get<double>();
    } else if (is_muse && !is_sliding) {
      rope_theta_l = 0.0;
    } else if (is_sliding && (s.family == axd::model::Family::Gemma4 || s.family == axd::model::Family::Gemma3)) {
      rope_theta_l = local_rope_theta;
    }
    ls.rope_base = static_cast<float>(rope_theta_l);
    if (ls.rope_base <= 0.0f) {
      ls.rope_dim = 0;
      ls.rope_proportional = false;
    } else if (!is_sliding && global_rope_is_prop && global_rope_prop < 1.0) {
      ls.rope_dim = static_cast<int>(std::nearbyint(ls.head_dim * global_rope_prop)) & ~1;
      ls.rope_proportional = (ls.rope_dim > 0 && ls.rope_dim < ls.head_dim);
    } else if (top_partial_rotary > 0.0 && top_partial_rotary < 1.0) {
      ls.rope_dim = static_cast<int>(std::floor(ls.head_dim * top_partial_rotary)) & ~1;
      ls.rope_proportional = false;
    } else {
      ls.rope_dim = ls.head_dim;
      ls.rope_proportional = false;
    }

    const bool skip_rope_scaling = is_sliding &&
                                   (s.family == axd::model::Family::Gemma3 || s.family == axd::model::Family::Gemma4);
    if (!skip_rope_scaling && global_rope_kind != axd::model::RopeScalingKind::None) {
      ls.rope_scaling_kind = global_rope_kind;
      ls.rope_llama3_factor = rope_factor;
      ls.rope_llama3_low_freq = llama3_rope_low;
      ls.rope_llama3_high_freq = llama3_rope_high;
      ls.rope_llama3_orig_ctx = rope_orig_ctx;
      ls.rope_yarn_beta_fast = yarn_beta_fast;
      ls.rope_yarn_beta_slow = yarn_beta_slow;
      ls.rope_yarn_mscale = yarn_mscale;
      ls.rope_yarn_mscale_all_dim = yarn_mscale_all_dim;
      ls.rope_attn_factor = rope_attn_factor;
      ls.rope_short_factor = rope_short_factor;
      ls.rope_long_factor = rope_long_factor;
    }

    if (s.family == axd::model::Family::Gemma4) ls.attn_scale = 1.0f;
    else if (query_pre_attn_scalar > 0.0f) ls.attn_scale = 1.0f / std::sqrt(query_pre_attn_scalar);
    else ls.attn_scale = 1.0f / std::sqrt(static_cast<float>(ls.head_dim));
    ls.attn_softcap = default_attn_softcap;

    const int rot_req = lcm_int(
        lcm_int(ls.has_ffn_gate ? lw.ffn_gate.rot_out : 1, lw.ffn_up.rot_out),
        lw.ffn_down.rot_in);
    if (lw.ffn_up.is_packed() && lw.ffn_down.is_packed() && (!ls.has_ffn_gate || lw.ffn_gate.is_packed())) {
      const int ideal_align = lcm_int(128, rot_req);
      if ((ls.n_ff % ideal_align) == 0) {
        lw.ffn_rot_align = ideal_align;
        ls.ffn_slice_align_blocks128 = std::max(1, ideal_align / 128);
      } else {
        const int min_align = lcm_int(16, rot_req);
        if ((ls.n_ff % min_align) != 0) {
          vx::fail("bind_dense_fitq2: layer {} n_ff={} is not divisible by min packed alignment {}", l, ls.n_ff, min_align);
        }
        lw.ffn_rot_align = min_align;
        ls.ffn_slice_align_blocks128 = 1;
      }
    } else {
      lw.ffn_rot_align = std::max(1, rot_req);
      ls.ffn_slice_align_blocks128 = 1;
    }

    const Fitq1MatrixView& attn_ref = lw.wqkv.valid() ? lw.wqkv : lw.wq;
    ls.layer_attn_type = matrix_view_to_ggml(attn_ref);
    ls.layer_ffn_type = matrix_view_to_ggml(lw.ffn_up);
    if (l == 0) {
      s.attn_type = ls.layer_attn_type;
      s.ffn_type = ls.layer_ffn_type;
      s.global_ffn_type = ls.layer_ffn_type;
    }
    if (!ls.is_sliding) s.global_ffn_type = ls.layer_ffn_type;

    const uint64_t ab = (lw.wqkv.valid() ? (lw.wqkv.total_bytes + lw.wqkv.sign_in_bytes)
                                         : (lw.wq.total_bytes + lw.wk.total_bytes +
                                            (lw.wv.valid() ? lw.wv.total_bytes : 0ull) + lw.wq.sign_in_bytes)) +
                        (lw.wgate.valid() ? lw.wgate.total_bytes : 0ull) +
                        lw.wo.total_bytes + lw.wo.sign_in_bytes +
                        static_cast<uint64_t>(lw.bq.size() + lw.bk.size() + lw.bv.size() + lw.bo.size()) * sizeof(float);
    const uint64_t fb = (lw.ffn_gate.valid() ? lw.ffn_gate.total_bytes : 0ull) +
                        lw.ffn_up.total_bytes + lw.ffn_down.total_bytes +
                        lw.ffn_up.sign_in_bytes + lw.ffn_down.sign_in_bytes +
                        static_cast<uint64_t>(lw.b_ffn_gate.size() + lw.b_ffn_up.size() + lw.b_ffn_down.size()) * sizeof(float);
    s.layer_attn_bytes[static_cast<size_t>(l)] = ab;
    s.layer_ffn_bytes[static_cast<size_t>(l)] = fb;
    s.bytes_attn_total += ab;
    s.bytes_ffn_total += fb;

    s.bytes_norms += static_cast<uint64_t>(lw.attn_norm.size() + lw.attn_norm_bias.size() +
                                           lw.post_attn_norm.size() +
                                           lw.ffn_norm.size() + lw.ffn_norm_bias.size() +
                                           lw.post_ffn_norm.size() +
                                           lw.q_norm.size() + lw.k_norm.size() +
                                           (lw.has_layer_scalar ? 1 : 0)) *
                     sizeof(float);
  }

  const std::string a8_tag = (out.a8_block_size > 0) ? std::format("A8-{}", out.a8_block_size) : std::string("A8-full");
  const char* head_lbl = out.head.is_exact()
                             ? vx::fitq::exact_dtype_name(out.head.exact_dtype)
                             : (out.head.is_plain8()
                                    ? "plain8"
                                    : (vx::fitq2::fitq2_code_spec(static_cast<vx::fitq2::Fitq2Code>(out.head.code))
                                           ? vx::fitq2::fitq2_code_spec(static_cast<vx::fitq2::Fitq2Code>(out.head.code))->name
                                           : "packed"));
  s.fitq1_recipe_summary = std::format("Attn={} | FFN={} | Head={} | {}",
                                       format_code_hist(attn_code_hist),
                                       format_code_hist(ffn_code_hist),
                                       head_lbl, a8_tag);
  return out;
}

Fitq1DenseWeights bind_dense_fitq(const std::filesystem::path& path,
                                  const vx::fitq::OpenOptions& open_opts) {
  if (is_fitq2_path(path)) {
    vx::fitq2::OpenOptions opt2;
    opt2.verify_source_files = open_opts.verify_source_file_hashes;
    return bind_dense_fitq2(path, opt2);
  }
  Fitq1DenseWeights out;
  out.file = std::make_shared<vx::fitq::FitqFile>(vx::fitq::FitqFile::open(path, open_opts));
  const auto& ff = *out.file;

  // FORMAT.md §4.2 / §11.1: readers MUST NOT refuse files because of unknown `meta` keys or values.
  // Honor explicit "a16" activation_route by forcing A16 (FP32) activations; default to A8 otherwise.
  const bool force_a16 = (ff.activation_route() == "a16");

  // Load companion config.json (preferred) or fall back to meta.model JSON inside container header.
  nlohmann::json root_cfg;
  nlohmann::json raw_mm;
  if (!ff.meta_model_json().empty()) {
    try {
      raw_mm = nlohmann::json::parse(ff.meta_model_json());
    } catch (...) {}
  }
  const std::filesystem::path cfg_path = ff.folder() / "config.json";
  std::set<std::string> verified_srcs;
  if (std::filesystem::exists(cfg_path)) {
    (void)ff.verify_used_source_path(cfg_path, &verified_srcs);
    std::ifstream in(cfg_path, std::ios::binary);
    if (!in) vx::fail("bind_dense_fitq: failed to open '{}'", vx::platform::path_to_utf8(cfg_path));
    in >> root_cfg;
  } else if (raw_mm.is_object() && !raw_mm.empty()) {
    root_cfg = (raw_mm.contains("config") && raw_mm["config"].is_object()) ? raw_mm["config"] : raw_mm;
  } else {
    vx::fail("bind_dense_fitq: missing companion config.json and meta.model config for '{}'",
             vx::platform::path_to_utf8(path));
  }

  const nlohmann::json& tc = (root_cfg.contains("text_config") && root_cfg["text_config"].is_object())
                                 ? root_cfg["text_config"]
                                 : root_cfg;

  // Reject MoE models cleanly so CUDAXceed routes them to the MoE engine (matching bind_dense_fitq2).
  const bool meta_is_moe =
      json_obj_is_moe(tc) || json_obj_is_moe(root_cfg) || json_obj_is_moe(raw_mm) ||
      (raw_mm.is_object() && raw_mm.contains("text_config") && json_obj_is_moe(raw_mm["text_config"])) ||
      (raw_mm.is_object() && raw_mm.contains("config") &&
       (json_obj_is_moe(raw_mm["config"]) ||
        (raw_mm["config"].is_object() && raw_mm["config"].contains("text_config") &&
         json_obj_is_moe(raw_mm["config"]["text_config"]))));
  if (meta_is_moe) {
    vx::fail("bind_dense_fitq: '{}' has multiple routed experts (MoE model)", vx::platform::path_to_utf8(path));
  }
  {
    std::string mt = json_str_or(tc, "model_type", json_str_or(root_cfg, "model_type", ff.model_type()));
    for (char& ch : mt) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (mt.find("moe") != std::string::npos || mt.find("qwen4") != std::string::npos ||
        mt.find("deepseek_v4") != std::string::npos || mt.find("nemochonk") != std::string::npos ||
        mt.find("mistral5") != std::string::npos || mt.find("hy_v4") != std::string::npos ||
        mt.find("hy4") != std::string::npos) {
      vx::fail("bind_dense_fitq: '{}' has MoE model_type '{}'", vx::platform::path_to_utf8(path), mt);
    }
  }
  const std::string& exp_key = ff.names().experts;
  for (const auto& rec : ff.records()) {
    if (rec.role == "experts") {
      vx::fail("bind_dense_fitq: '{}' contains MoE tensor '{}'", vx::platform::path_to_utf8(path), rec.name);
    }
    const bool matches_named_experts =
        !exp_key.empty() &&
        (rec.name.find("." + exp_key + ".") != std::string::npos ||
         rec.name.find("." + exp_key + "_") != std::string::npos ||
         rec.name.rfind(exp_key + ".", 0) == 0);
    if (matches_named_experts ||
        rec.name.find(".experts.") != std::string::npos ||
        rec.name.find("experts.") != std::string::npos ||
        rec.name.find(".router.") != std::string::npos ||
        rec.name.find("ffn_gate_exps") != std::string::npos ||
        rec.name.find("ffn_up_exps") != std::string::npos ||
        rec.name.find("ffn_down_exps") != std::string::npos ||
        rec.name.find("ffn_gate_up_exps") != std::string::npos ||
        rec.name.find(".moe.") != std::string::npos ||
        rec.name.find("block_sparse_moe") != std::string::npos) {
      vx::fail("bind_dense_fitq: '{}' contains MoE tensor '{}'", vx::platform::path_to_utf8(path), rec.name);
    }
  }

  const std::filesystem::path tok_path = ff.folder() / "tokenizer.json";
  if (std::filesystem::exists(tok_path)) {
    (void)ff.verify_used_source_path(tok_path, &verified_srcs);
    out.tokenizer_json_path = tok_path;
  }

  auto& s = out.spec;
  s.is_fitq1_container = true;
  s.fitq1_force_a16 = force_a16;
  s.name = vx::platform::path_to_utf8(ff.folder().filename());
  if (s.name.empty()) s.name = vx::platform::path_to_utf8(ff.path().stem());
  s.arch_str = json_str_or(tc, "model_type", json_str_or(root_cfg, "model_type", ff.model_type()));
  s.family = detect_family_str(s.arch_str);
  if (s.family == axd::model::Family::GenericDense && root_cfg.contains("architectures") &&
      root_cfg["architectures"].is_array() && !root_cfg["architectures"].empty() &&
      root_cfg["architectures"][0].is_string()) {
    s.family = detect_family_str(root_cfg["architectures"][0].get<std::string>());
  }

  // Optional companion tokenizer_config.json (chat_template + eos_token string) & generation_config.json (eos_token_id list).
  const std::filesystem::path tok_cfg_path = ff.folder() / "tokenizer_config.json";
  if (std::filesystem::exists(tok_cfg_path)) {
    try {
      std::ifstream in(tok_cfg_path, std::ios::binary);
      nlohmann::json j;
      if (in && (in >> j)) {
        if (j.contains("chat_template") && j["chat_template"].is_string()) {
          s.chat_template_hint = axd::model::detect_chat_template_from_jinja(j["chat_template"].get<std::string>());
        }
        if (j.contains("eos_token")) {
          if (j["eos_token"].is_string()) {
            s.extra_eos_token_str = j["eos_token"].get<std::string>();
          } else if (j["eos_token"].is_object() && j["eos_token"].contains("content") &&
                     j["eos_token"]["content"].is_string()) {
            s.extra_eos_token_str = j["eos_token"]["content"].get<std::string>();
          }
        }
      }
    } catch (...) {
      // Non-fatal companion metadata parse failure.
    }
  }
  auto append_eos_ids = [&](const nlohmann::json& j) {
    if (!j.contains("eos_token_id")) return;
    const auto& eid = j["eos_token_id"];
    auto push_unique = [&](int32_t id) {
      if (id < 0) return;
      if (std::find(s.extra_eos_token_ids.begin(), s.extra_eos_token_ids.end(), id) == s.extra_eos_token_ids.end()) {
        s.extra_eos_token_ids.push_back(id);
      }
    };
    if (eid.is_number_integer()) {
      push_unique(eid.get<int32_t>());
    } else if (eid.is_array()) {
      for (const auto& el : eid) {
        if (el.is_number_integer()) push_unique(el.get<int32_t>());
      }
    }
  };
  append_eos_ids(tc);
  append_eos_ids(root_cfg);
  const std::filesystem::path gen_cfg_path = ff.folder() / "generation_config.json";
  if (std::filesystem::exists(gen_cfg_path)) {
    try {
      std::ifstream in(gen_cfg_path, std::ios::binary);
      nlohmann::json j;
      if (in && (in >> j)) append_eos_ids(j);
    } catch (...) {
    }
  }

  const bool is_muse = (s.family == axd::model::Family::MuseGlimmer);
  const bool is_gemma = (s.family == axd::model::Family::Gemma4 || s.family == axd::model::Family::Gemma3 ||
                         s.family == axd::model::Family::Gemma2);
  // Gemma 2/3 & Muse-Glimmer store zero-centered (`1 + w`) RMSNorm weights in HF checkpoints;
  // Gemma 4 (`Gemma4RMSNorm`), Llama, Qwen, Mistral, Phi, DeepSeek store direct `w` weights (NO +1 offset!).
  const bool is_gemma_centered = (s.family == axd::model::Family::Gemma3 || s.family == axd::model::Family::Gemma2);

  const std::string act_str =
      json_str_or(tc, "hidden_activation", json_str_or(tc, "hidden_act", is_gemma ? "gelu_pytorch_tanh" : "silu"));
  if (act_str.find("gelu") != std::string::npos) {
    s.act = axd::model::ActKind::GeGLU;
  } else if (act_str.find("relu") != std::string::npos) {
    s.act = axd::model::ActKind::ReLU;
  } else {
    s.act = axd::model::ActKind::SwiGLU;
  }

  s.n_layer = json_num_or<int>(tc, "num_hidden_layers", json_num_or<int>(tc, "n_layer", 0));
  s.n_embd = json_num_or<int>(tc, "hidden_size", json_num_or<int>(tc, "n_embd", 0));
  s.n_vocab = static_cast<int>(ff.effective_vocab());
  if (s.n_vocab <= 0) s.n_vocab = json_num_or<int>(tc, "vocab_size", 0);
  s.ctx_train = json_num_or<int>(tc, "max_position_embeddings", json_num_or<int>(tc, "n_positions", 32768));
  const bool has_ln_eps_key =
      ((tc.contains("layer_norm_eps") && tc["layer_norm_eps"].is_number()) ||
       (tc.contains("layer_norm_epsilon") && tc["layer_norm_epsilon"].is_number())) &&
      !(tc.contains("rms_norm_eps") && tc["rms_norm_eps"].is_number());
  s.norm_kind = has_ln_eps_key ? axd::model::NormKind::LayerNorm : axd::model::NormKind::RMSNorm;
  s.rms_eps = has_ln_eps_key
                  ? json_num_or<float>(tc, "layer_norm_eps", json_num_or<float>(tc, "layer_norm_epsilon", 1e-5f))
                  : json_num_or<float>(tc, "rms_norm_eps", is_muse ? 1e-5f : 1e-6f);
  s.post_rms_eps = json_num_or<float>(tc, "post_norm_eps", is_muse ? 1e-8f : 0.0f);
  s.has_embed_norm = is_muse;
  s.norm_add_unit_offset = false;  // Zero-centered norms are pre-baked (+1.0f) directly on load!
  // Official `.fitq` converts HF safetensors directly (without Meta interleaved Q/K row permutation) -> NeoX half-split RoPE!
  s.rope_neox = !json_bool_or(tc, "rope_interleaved", false);
  s.embd_scale = is_gemma ? std::sqrt(static_cast<float>(s.n_embd)) : 1.0f;
  s.output_multiplier = json_num_or<float>(tc, "output_multiplier", is_muse ? 0.19611613513818404f : 1.0f);
  s.final_logit_softcap = json_num_or<float>(tc, "final_logit_softcapping", 0.0f);
  s.tied_lm_head = json_bool_or(tc, "tie_word_embeddings", false);

  auto parse_tok_id = [&](const char* key) -> int32_t {
    if (tc.contains(key)) {
      if (tc[key].is_number_integer()) return tc[key].get<int32_t>();
      if (tc[key].is_array() && !tc[key].empty() && tc[key][0].is_number_integer()) return tc[key][0].get<int32_t>();
    }
    if (root_cfg.contains(key)) {
      if (root_cfg[key].is_number_integer()) return root_cfg[key].get<int32_t>();
      if (root_cfg[key].is_array() && !root_cfg[key].empty() && root_cfg[key][0].is_number_integer()) {
        return root_cfg[key][0].get<int32_t>();
      }
    }
    return -1;
  };
  out.bos_id = parse_tok_id("bos_token_id");
  out.eos_id = parse_tok_id("eos_token_id");
  if (out.eos_id < 0 && !s.extra_eos_token_ids.empty()) out.eos_id = s.extra_eos_token_ids[0];
  out.pad_id = parse_tok_id("pad_token_id");

  // Bind embedding, lm_head, and final output_norm.
  const std::string emb_name = !ff.names().embedding.empty() ? ff.names().embedding : "model.embed_tokens.weight";
  out.embed_rec = ff.find(emb_name);
  if (!out.embed_rec) out.embed_rec = ff.find("model.language_model.embed_tokens.weight");
  if (!out.embed_rec) out.embed_rec = ff.find("model.embed_tokens.weight");
  if (!out.embed_rec) out.embed_rec = ff.find("transformer.wte.weight");
  if (!out.embed_rec) vx::fail("bind_dense_fitq: cannot locate embedding tensor '{}'", emb_name);

  const std::string head_name = !ff.names().head.empty() ? ff.names().head : "lm_head.weight";
  const auto* head_rec = ff.find(head_name);
  if (!head_rec) head_rec = ff.find("lm_head.weight");
  if (!head_rec) head_rec = out.embed_rec;  // Tied lm_head fallback (Int8Row / Exact)
  if (!head_rec) vx::fail("bind_dense_fitq: cannot locate lm_head tensor '{}'", head_name);
  out.head = bind_matrix(ff, *head_rec);
  s.tied_lm_head = (head_rec == out.embed_rec);

  if (s.n_vocab <= 0) s.n_vocab = out.head.nrows;
  if (s.n_embd <= 0) s.n_embd = out.head.ncols;

  std::string layer_prefix = ff.names().layers;
  if (layer_prefix.empty()) {
    if (ff.find("model.language_model.layers.0.input_layernorm.weight")) {
      layer_prefix = "model.language_model.layers.";
    } else if (ff.find("transformer.h.0.ln_1.weight")) {
      layer_prefix = "transformer.h.";
    } else {
      layer_prefix = "model.layers.";
    }
  }

  // Final output norm: uncentered on Muse-Glimmer / Gemma4 / Llama / Qwen / Mistral / Phi / DeepSeek; centered (+1) on Gemma2/3.
  const std::string norm_prefix = (layer_prefix.find("language_model") != std::string::npos)
                                      ? "model.language_model."
                                      : ((layer_prefix.find("transformer.") != std::string::npos) ? "transformer." : "model.");
  const auto* out_norm_rec = find_first(ff, norm_prefix, {"norm.weight", "final_layernorm.weight", "ln_f.weight"});
  if (!out_norm_rec) out_norm_rec = ff.find("model.norm.weight");
  if (!out_norm_rec) vx::fail("bind_dense_fitq: missing final norm tensor '{}norm.weight'", norm_prefix);
  out.output_norm = decode_norm_vec(ff, out_norm_rec, /*add_one=*/is_gemma_centered);
  const auto* out_norm_bias_rec = find_first(ff, norm_prefix, {"norm.bias", "final_layernorm.bias", "ln_f.bias"});
  if (out_norm_bias_rec) {
    out.output_norm_bias = decode_norm_vec(ff, out_norm_bias_rec, false);
    s.norm_kind = axd::model::NormKind::LayerNorm;
  }

  if (s.n_layer <= 0) vx::fail("bind_dense_fitq: invalid num_hidden_layers={}", s.n_layer);
  s.layers.resize(static_cast<size_t>(s.n_layer));
  out.layers.resize(static_cast<size_t>(s.n_layer));
  s.layer_attn_bytes.assign(static_cast<size_t>(s.n_layer), 0);
  s.layer_ffn_bytes.assign(static_cast<size_t>(s.n_layer), 0);

  s.bytes_embd = out.embed_rec->total_part_bytes;
  s.bytes_head = out.head.total_bytes + out.head.sign_in_bytes;
  s.bytes_norms = static_cast<uint64_t>(out.output_norm.size() + out.output_norm_bias.size()) * sizeof(float);
  s.embd_type = static_cast<uint32_t>(vx::GgmlType::Q8_0);
  s.head_type = matrix_view_to_ggml(out.head);

  const int default_n_head = json_num_or<int>(tc, "num_attention_heads", json_num_or<int>(tc, "n_head", 32));
  const int default_n_kv = json_num_or<int>(tc, "num_key_value_heads", default_n_head);
  const int default_head_dim = json_num_or<int>(tc, "head_dim", s.n_embd / std::max(1, default_n_head));
  const int default_n_ff = json_num_or<int>(tc, "intermediate_size", json_num_or<int>(tc, "n_inner", 0));
  const int default_swa = (tc.contains("sliding_window") && tc["sliding_window"].is_number_integer())
                              ? tc["sliding_window"].get<int>()
                              : (is_muse ? 2048 : 0);
  const int gemma3_swa_pattern = json_num_or<int>(tc, "sliding_window_pattern", 6);
  const float query_pre_attn_scalar = json_num_or<float>(tc, "query_pre_attn_scalar", 0.0f);
  const float default_qk_scale = json_num_or<float>(tc, "qk_scale_factor", is_muse ? 3.87f : 1.0f);
  const float default_attn_softcap = json_num_or<float>(tc, "attn_logit_softcapping", 0.0f);
  double default_rope_theta = json_num_or<double>(tc, "rope_theta", is_muse ? 500000.0 : 10000.0);
  double local_rope_theta = json_num_or<double>(tc, "rope_local_base_freq", default_rope_theta);
  double top_partial_rotary = json_num_or<double>(tc, "partial_rotary_factor", 1.0);
  double global_rope_prop = 1.0;
  bool global_rope_is_prop = false;

  axd::model::RopeScalingKind global_rope_kind = axd::model::RopeScalingKind::None;
  float rope_factor = 1.0f;
  float llama3_rope_low = 1.0f;
  float llama3_rope_high = 4.0f;
  int rope_orig_ctx = json_num_or<int>(tc, "original_max_position_embeddings", 8192);
  float yarn_beta_fast = 32.0f;
  float yarn_beta_slow = 1.0f;
  float yarn_mscale = 1.0f;
  float yarn_mscale_all_dim = 0.0f;
  float rope_attn_factor = 0.0f;
  std::vector<float> rope_short_factor;
  std::vector<float> rope_long_factor;

  auto parse_rope_scaling_obj = [&](const nlohmann::json& rs) {
    const std::string rtype = json_str_or(rs, "rope_type", json_str_or(rs, "type", ""));
    if (rtype == "llama3") {
      global_rope_kind = axd::model::RopeScalingKind::Llama3;
      rope_factor = json_num_or<float>(rs, "factor", 8.0f);
      llama3_rope_low = json_num_or<float>(rs, "low_freq_factor", 1.0f);
      llama3_rope_high = json_num_or<float>(rs, "high_freq_factor", 4.0f);
      rope_orig_ctx = json_num_or<int>(rs, "original_max_position_embeddings", 8192);
    } else if (rtype == "linear") {
      global_rope_kind = axd::model::RopeScalingKind::Linear;
      rope_factor = json_num_or<float>(rs, "factor", 1.0f);
    } else if (rtype == "yarn") {
      global_rope_kind = axd::model::RopeScalingKind::YaRN;
      rope_factor = json_num_or<float>(rs, "factor", 1.0f);
      rope_orig_ctx = json_num_or<int>(rs, "original_max_position_embeddings", rope_orig_ctx);
      yarn_beta_fast = json_num_or<float>(rs, "beta_fast", 32.0f);
      yarn_beta_slow = json_num_or<float>(rs, "beta_slow", 1.0f);
      yarn_mscale = json_num_or<float>(rs, "mscale", 1.0f);
      yarn_mscale_all_dim = json_num_or<float>(rs, "mscale_all_dim", 0.0f);
      rope_attn_factor = json_num_or<float>(rs, "attention_factor", 0.0f);
    } else if (rtype == "longrope" || rtype == "su") {
      global_rope_kind = axd::model::RopeScalingKind::LongRoPE;
      rope_factor = json_num_or<float>(
          rs, "factor", static_cast<float>(s.ctx_train) / static_cast<float>(std::max(1, rope_orig_ctx)));
      rope_orig_ctx = json_num_or<int>(rs, "original_max_position_embeddings", rope_orig_ctx);
      rope_attn_factor = json_num_or<float>(rs, "attention_factor", 0.0f);
      if (rs.contains("short_factor") && rs["short_factor"].is_array()) {
        rope_short_factor.clear();
        for (const auto& v : rs["short_factor"]) {
          if (v.is_number()) rope_short_factor.push_back(v.get<float>());
        }
      }
      if (rs.contains("long_factor") && rs["long_factor"].is_array()) {
        rope_long_factor.clear();
        for (const auto& v : rs["long_factor"]) {
          if (v.is_number()) rope_long_factor.push_back(v.get<float>());
        }
      }
    }
  };

  if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
    const auto& rp = tc["rope_parameters"];
    if (rp.contains("full_attention") && rp["full_attention"].is_object()) {
      const auto& fa = rp["full_attention"];
      default_rope_theta = json_num_or<double>(fa, "rope_theta", 1000000.0);
      global_rope_prop = json_num_or<double>(fa, "partial_rotary_factor", 1.0);
      global_rope_is_prop = (json_str_or(fa, "rope_type", "") == "proportional") || (global_rope_prop < 1.0);
      if (rp.contains("sliding_attention") && rp["sliding_attention"].is_object()) {
        local_rope_theta = json_num_or<double>(rp["sliding_attention"], "rope_theta", 10000.0);
      }
      parse_rope_scaling_obj(fa);
    } else {
      default_rope_theta = json_num_or<double>(rp, "rope_theta", default_rope_theta);
      parse_rope_scaling_obj(rp);
    }
  }
  if (tc.contains("rope_scaling") && tc["rope_scaling"].is_object()) {
    parse_rope_scaling_obj(tc["rope_scaling"]);
  }

  // Muse-Glimmer & Gemma 2/3 use zero-centered (`1 + w`) per-layer RMSNorms in HF checkpoints (Gemma 4 uses direct `w`!).
  const bool centered_layer_norms = is_muse || is_gemma_centered;

  std::map<std::string, int> attn_code_hist;
  std::map<std::string, int> ffn_code_hist;

  for (int l = 0; l < s.n_layer; ++l) {
    const std::string lpfx = layer_prefix + std::to_string(l) + ".";
    auto& ls = s.layers[static_cast<size_t>(l)];
    auto& lw = out.layers[static_cast<size_t>(l)];
    ls.layer_idx = l;

    const auto* r_in_norm = find_first(ff, lpfx, {"input_layernorm.weight", "ln_1.weight"});
    const auto* r_in_norm_b = find_first(ff, lpfx, {"input_layernorm.bias", "ln_1.bias"});
    const auto* r_pa_norm = find_first(ff, lpfx, {"post_attention_layernorm.weight"});
    const auto* r_ff_norm = find_first(ff, lpfx, {"pre_feedforward_layernorm.weight", "post_attention_layernorm.weight", "ln_2.weight"});
    const auto* r_ff_norm_b = find_first(ff, lpfx, {"pre_feedforward_layernorm.bias", "post_attention_layernorm.bias", "ln_2.bias"});
    const auto* r_pf_norm = find_first(ff, lpfx, {"post_feedforward_layernorm.weight"});
    const bool has_explicit_pre_ff = (find_first(ff, lpfx, {"pre_feedforward_layernorm.weight"}) != nullptr);

    if (!r_in_norm || !r_ff_norm) {
      vx::fail("bind_dense_fitq: layer {} missing input_layernorm or ffn norm", l);
    }
    lw.attn_norm = decode_norm_vec(ff, r_in_norm, centered_layer_norms);
    lw.ffn_norm = decode_norm_vec(ff, r_ff_norm, centered_layer_norms);
    if (r_in_norm_b) {
      lw.attn_norm_bias = decode_norm_vec(ff, r_in_norm_b, false);
      s.norm_kind = axd::model::NormKind::LayerNorm;
      ls.has_norm_bias = true;
    }
    if (r_ff_norm_b) {
      lw.ffn_norm_bias = decode_norm_vec(ff, r_ff_norm_b, false);
      s.norm_kind = axd::model::NormKind::LayerNorm;
      ls.has_norm_bias = true;
    }
    if (has_explicit_pre_ff && r_pa_norm) {
      lw.post_attn_norm = decode_norm_vec(ff, r_pa_norm, centered_layer_norms);
      ls.has_post_attn_norm = true;
    }
    if (r_pf_norm) {
      lw.post_ffn_norm = decode_norm_vec(ff, r_pf_norm, centered_layer_norms);
      ls.has_post_ffn_norm = true;
    }

    const auto* r_wq = find_first(ff, lpfx, {"self_attn.q_proj.weight"});
    const auto* r_wk = find_first(ff, lpfx, {"self_attn.k_proj.weight"});
    const auto* r_wv = find_first(ff, lpfx, {"self_attn.v_proj.weight"});
    const auto* r_wqkv = find_first(ff, lpfx, {"self_attn.qkv_proj.weight", "self_attn.Wqkv.weight"});
    const auto* r_wg = find_first(ff, lpfx, {"self_attn.gate_proj.weight"});
    const auto* r_wo = find_first(ff, lpfx, {"self_attn.o_proj.weight", "self_attn.dense.weight", "attn.c_proj.weight"});
    const auto* r_fg = find_first(ff, lpfx, {"mlp.gate_proj.weight"});
    const auto* r_fu = find_first(ff, lpfx, {"mlp.up_proj.weight", "mlp.fc1.weight", "mlp.c_fc.weight"});
    const auto* r_fgu = find_first(ff, lpfx, {"mlp.gate_up_proj.weight"});
    const auto* r_fd = find_first(ff, lpfx, {"mlp.down_proj.weight", "mlp.fc2.weight", "mlp.c_proj.weight"});

    if (((!r_wq || !r_wk) && !r_wqkv) || !r_wo || (!r_fu && !r_fgu) || !r_fd) {
      vx::fail("bind_dense_fitq: layer {} missing required attention or MLP matrices", l);
    }

    if (r_wq && r_wk) {
      lw.wq = bind_matrix(ff, *r_wq);
      lw.wk = bind_matrix(ff, *r_wk);
      if (r_wv) lw.wv = bind_matrix(ff, *r_wv);
    } else {
      lw.wqkv = bind_matrix(ff, *r_wqkv);
    }
    if (r_wg) lw.wgate = bind_matrix(ff, *r_wg);
    lw.wo = bind_matrix(ff, *r_wo);

    if (r_fgu && !r_fg && !r_fu) {
      const Fitq1MatrixView fgu = bind_matrix(ff, *r_fgu);
      if ((fgu.nrows & 1) != 0) {
        vx::fail("bind_dense_fitq: layer {} fused gate_up_proj nrows={} must be even", l, fgu.nrows);
      }
      const int half_ff = fgu.nrows / 2;
      lw.ffn_gate = slice_matrix_rows_view(fgu, 0, half_ff, "mlp.gate_up_proj[gate]");
      lw.ffn_up = slice_matrix_rows_view(fgu, half_ff, half_ff, "mlp.gate_up_proj[up]");
      ls.has_ffn_gate = true;
    } else if (r_fg && r_fu) {
      lw.ffn_gate = bind_matrix(ff, *r_fg);
      lw.ffn_up = bind_matrix(ff, *r_fu);
      ls.has_ffn_gate = true;
    } else {
      // Non-gated 2-layer MLP (`up` / `fc1` -> act -> `down` / `fc2`).
      lw.ffn_up = bind_matrix(ff, *r_fu);
      ls.has_ffn_gate = false;
      if (l == 0) {
        if (s.act == axd::model::ActKind::GeGLU) s.act = axd::model::ActKind::GELU;
        else if (s.act == axd::model::ActKind::SwiGLU) s.act = axd::model::ActKind::SiLU;
      }
    }
    lw.ffn_down = bind_matrix(ff, *r_fd);

    for (const auto* mv : {&lw.wq, &lw.wk, &lw.wv, &lw.wqkv, &lw.wgate, &lw.wo}) {
      if (mv->valid()) {
        if (mv->is_packed()) {
          if (const auto* cs = vx::fitq::code_spec(static_cast<vx::fitq::CodeType>(mv->code))) {
            attn_code_hist[cs->name]++;
          }
        } else if (mv->is_plain8()) {
          attn_code_hist["plain8"]++;
        } else if (mv->is_exact()) {
          attn_code_hist[vx::fitq::exact_dtype_name(mv->exact_dtype)]++;
        }
      }
    }
    for (const auto* mv : {&lw.ffn_gate, &lw.ffn_up, &lw.ffn_down}) {
      if (mv->valid()) {
        if (mv->is_packed()) {
          if (const auto* cs = vx::fitq::code_spec(static_cast<vx::fitq::CodeType>(mv->code))) {
            ffn_code_hist[cs->name]++;
          }
        } else if (mv->is_plain8()) {
          ffn_code_hist["plain8"]++;
        } else if (mv->is_exact()) {
          ffn_code_hist[vx::fitq::exact_dtype_name(mv->exact_dtype)]++;
        }
      }
    }

    const auto* r_qn = find_first(ff, lpfx, {"self_attn.q_norm.weight"});
    const auto* r_kn = find_first(ff, lpfx, {"self_attn.k_norm.weight"});
    const auto* r_bq = find_first(ff, lpfx, {"self_attn.q_proj.bias"});
    const auto* r_bk = find_first(ff, lpfx, {"self_attn.k_proj.bias"});
    const auto* r_bv = find_first(ff, lpfx, {"self_attn.v_proj.bias"});
    const auto* r_bqkv = find_first(ff, lpfx, {"self_attn.qkv_proj.bias", "self_attn.Wqkv.bias"});
    const auto* r_bo = find_first(ff, lpfx, {"self_attn.o_proj.bias", "self_attn.dense.bias", "attn.c_proj.bias"});
    const auto* r_bfg = find_first(ff, lpfx, {"mlp.gate_proj.bias"});
    const auto* r_bfu = find_first(ff, lpfx, {"mlp.up_proj.bias", "mlp.fc1.bias", "mlp.c_fc.bias"});
    const auto* r_bfgu = find_first(ff, lpfx, {"mlp.gate_up_proj.bias"});
    const auto* r_bfd = find_first(ff, lpfx, {"mlp.down_proj.bias", "mlp.fc2.bias", "mlp.c_proj.bias"});
    const auto* r_ls = find_first(ff, lpfx, {"layer_scalar"});

    ls.k_eq_v = !lw.wqkv.valid() && !lw.wv.valid();
    ls.has_attn_gate = lw.wgate.valid();
    ls.has_v_norm = (s.family == axd::model::Family::Gemma4) || ls.k_eq_v;
    ls.qk_scale_factor = default_qk_scale;
    ls.n_ff = lw.ffn_up.nrows;
    if (ls.n_ff <= 0) ls.n_ff = default_n_ff;

    if (r_qn) {
      lw.q_norm = decode_norm_vec(ff, r_qn, is_gemma_centered);
      ls.head_dim = static_cast<int>(lw.q_norm.size());
    } else {
      ls.head_dim = default_head_dim;
    }
    if (r_kn) lw.k_norm = decode_norm_vec(ff, r_kn, is_gemma_centered);

    if (lw.wqkv.valid()) {
      ls.n_head = default_n_head;
      ls.n_head_kv = default_n_kv;
      const int expected = ls.q_dim() + 2 * ls.kv_dim();
      if (lw.wqkv.nrows != expected) {
        const int rem = lw.wqkv.nrows - ls.q_dim();
        if (rem > 0 && (rem % (2 * std::max(1, ls.head_dim))) == 0) {
          ls.n_head_kv = rem / (2 * ls.head_dim);
        } else {
          vx::fail("bind_dense_fitq: layer {} fused qkv_proj nrows={} != q_dim+2*kv_dim={}", l, lw.wqkv.nrows, expected);
        }
      }
      if (r_bqkv) {
        auto bqkv = decode_norm_vec(ff, r_bqkv, false);
        if (static_cast<int>(bqkv.size()) == ls.q_dim() + 2 * ls.kv_dim()) {
          lw.bq.assign(bqkv.begin(), bqkv.begin() + ls.q_dim());
          lw.bk.assign(bqkv.begin() + ls.q_dim(), bqkv.begin() + ls.q_dim() + ls.kv_dim());
          lw.bv.assign(bqkv.begin() + ls.q_dim() + ls.kv_dim(), bqkv.end());
        }
      }
    } else {
      ls.n_head = lw.wq.nrows / std::max(1, ls.head_dim);
      ls.n_head_kv = lw.wk.nrows / std::max(1, ls.head_dim);
      if (ls.n_head <= 0) ls.n_head = default_n_head;
      if (ls.n_head_kv <= 0) ls.n_head_kv = default_n_kv;
      if (r_bq) lw.bq = decode_norm_vec(ff, r_bq, false);
      if (r_bk) lw.bk = decode_norm_vec(ff, r_bk, false);
      if (r_bv) lw.bv = decode_norm_vec(ff, r_bv, false);
    }
    ls.has_qkv_bias = !lw.bq.empty() || !lw.bk.empty() || !lw.bv.empty();

    if (r_bo) {
      lw.bo = decode_norm_vec(ff, r_bo, false);
      ls.has_o_bias = !lw.bo.empty();
    }
    if (r_bfgu && !r_bfg && !r_bfu) {
      auto bfgu = decode_norm_vec(ff, r_bfgu, false);
      if (static_cast<int>(bfgu.size()) == 2 * ls.n_ff) {
        lw.b_ffn_gate.assign(bfgu.begin(), bfgu.begin() + ls.n_ff);
        lw.b_ffn_up.assign(bfgu.begin() + ls.n_ff, bfgu.end());
      }
    } else {
      if (r_bfg) lw.b_ffn_gate = decode_norm_vec(ff, r_bfg, false);
      if (r_bfu) lw.b_ffn_up = decode_norm_vec(ff, r_bfu, false);
    }
    if (r_bfd) lw.b_ffn_down = decode_norm_vec(ff, r_bfd, false);
    ls.has_ffn_bias = !lw.b_ffn_gate.empty() || !lw.b_ffn_up.empty() || !lw.b_ffn_down.empty();

    ls.has_qk_norm = (!lw.q_norm.empty() && !lw.k_norm.empty()) || is_muse;
    if (ls.has_qk_norm && lw.q_norm.empty()) {
      lw.q_norm.assign(static_cast<size_t>(ls.head_dim), ls.qk_scale_factor);
    }
    if (ls.has_qk_norm && lw.k_norm.empty()) {
      lw.k_norm.assign(static_cast<size_t>(ls.head_dim), 1.0f);
    }
    if (r_ls) {
      auto sv = decode_norm_vec(ff, r_ls, false);
      if (!sv.empty()) {
        lw.layer_scalar = sv[0];
        lw.has_layer_scalar = true;
        ls.has_layer_scalar = true;
      }
    }

    // Sliding window & RoPE / NoPE per layer.
    bool is_sliding = false;
    if (tc.contains("layer_types") && tc["layer_types"].is_array() &&
        static_cast<size_t>(l) < tc["layer_types"].size() &&
        tc["layer_types"][static_cast<size_t>(l)].is_string()) {
      const std::string lt_str = tc["layer_types"][static_cast<size_t>(l)].get<std::string>();
      is_sliding = (lt_str.find("sliding") != std::string::npos);
    } else if (default_swa > 0) {
      if (is_muse) is_sliding = ((l % 4) != 3);
      else if (s.family == axd::model::Family::Gemma4) is_sliding = !ls.k_eq_v && (((l + 1) % 6) != 0);
      else if (s.family == axd::model::Family::Gemma3) is_sliding = (((l + 1) % std::max(1, gemma3_swa_pattern)) != 0);
      else if (s.family == axd::model::Family::Gemma2) is_sliding = ((l % 2) == 0);
      else is_sliding = true;
    }
    ls.is_sliding = is_sliding;
    ls.sliding_window = is_sliding ? default_swa : 0;

    double rope_theta_l = default_rope_theta;
    if (tc.contains("layer_rope_theta") && tc["layer_rope_theta"].is_array() &&
        static_cast<size_t>(l) < tc["layer_rope_theta"].size() &&
        tc["layer_rope_theta"][static_cast<size_t>(l)].is_number()) {
      rope_theta_l = tc["layer_rope_theta"][static_cast<size_t>(l)].get<double>();
    } else if (is_muse && !is_sliding) {
      rope_theta_l = 0.0;
    } else if (is_sliding && (s.family == axd::model::Family::Gemma4 || s.family == axd::model::Family::Gemma3)) {
      rope_theta_l = local_rope_theta;
    }
    ls.rope_base = static_cast<float>(rope_theta_l);
    if (ls.rope_base <= 0.0f) {
      ls.rope_dim = 0;
      ls.rope_proportional = false;
    } else if (!is_sliding && global_rope_is_prop && global_rope_prop < 1.0) {
      ls.rope_dim = static_cast<int>(std::nearbyint(ls.head_dim * global_rope_prop)) & ~1;
      ls.rope_proportional = (ls.rope_dim > 0 && ls.rope_dim < ls.head_dim);
    } else if (top_partial_rotary > 0.0 && top_partial_rotary < 1.0) {
      ls.rope_dim = static_cast<int>(std::floor(ls.head_dim * top_partial_rotary)) & ~1;
      ls.rope_proportional = false;
    } else {
      ls.rope_dim = ls.head_dim;
      ls.rope_proportional = false;
    }

    // Apply RoPE scaling (Gemma 3/4 sliding layers keep unscaled local RoPE).
    const bool skip_rope_scaling = is_sliding &&
                                   (s.family == axd::model::Family::Gemma3 || s.family == axd::model::Family::Gemma4);
    if (!skip_rope_scaling && global_rope_kind != axd::model::RopeScalingKind::None) {
      ls.rope_scaling_kind = global_rope_kind;
      ls.rope_llama3_factor = rope_factor;
      ls.rope_llama3_low_freq = llama3_rope_low;
      ls.rope_llama3_high_freq = llama3_rope_high;
      ls.rope_llama3_orig_ctx = rope_orig_ctx;
      ls.rope_yarn_beta_fast = yarn_beta_fast;
      ls.rope_yarn_beta_slow = yarn_beta_slow;
      ls.rope_yarn_mscale = yarn_mscale;
      ls.rope_yarn_mscale_all_dim = yarn_mscale_all_dim;
      ls.rope_attn_factor = rope_attn_factor;
      ls.rope_short_factor = rope_short_factor;
      ls.rope_long_factor = rope_long_factor;
    }

    if (s.family == axd::model::Family::Gemma4) {
      ls.attn_scale = 1.0f;
    } else if (query_pre_attn_scalar > 0.0f) {
      ls.attn_scale = 1.0f / std::sqrt(query_pre_attn_scalar);
    } else {
      ls.attn_scale = 1.0f / std::sqrt(static_cast<float>(ls.head_dim));
    }
    ls.attn_softcap = default_attn_softcap;

    // Bit-exact horizontal FFN slicing alignment: must divide `rot_out` of gate/up AND `rot_in` of down!
    const int rot_req = lcm_int(
        lcm_int(ls.has_ffn_gate ? lw.ffn_gate.rot_out : 1, lw.ffn_up.rot_out),
        lw.ffn_down.rot_in);
    if (lw.ffn_up.is_packed() && lw.ffn_down.is_packed() && (!ls.has_ffn_gate || lw.ffn_gate.is_packed())) {
      const int ideal_align = lcm_int(128, rot_req);
      if ((ls.n_ff % ideal_align) == 0) {
        lw.ffn_rot_align = ideal_align;
        ls.ffn_slice_align_blocks128 = std::max(1, ideal_align / 128);
      } else {
        const int min_align = lcm_int(16, rot_req);
        if ((ls.n_ff % min_align) != 0) {
          vx::fail("bind_dense_fitq: layer {} n_ff={} is not divisible by min packed alignment {}", l, ls.n_ff, min_align);
        }
        lw.ffn_rot_align = min_align;
        ls.ffn_slice_align_blocks128 = 1;
      }
    } else {
      lw.ffn_rot_align = std::max(1, rot_req);
      ls.ffn_slice_align_blocks128 = 1;
    }

    const Fitq1MatrixView& attn_ref = lw.wqkv.valid() ? lw.wqkv : lw.wq;
    ls.layer_attn_type = matrix_view_to_ggml(attn_ref);
    ls.layer_ffn_type = matrix_view_to_ggml(lw.ffn_up);
    if (l == 0) {
      s.attn_type = ls.layer_attn_type;
      s.ffn_type = ls.layer_ffn_type;
      s.global_ffn_type = ls.layer_ffn_type;
    }
    if (!ls.is_sliding) s.global_ffn_type = ls.layer_ffn_type;

    const uint64_t ab = (lw.wqkv.valid() ? (lw.wqkv.total_bytes + lw.wqkv.sign_in_bytes)
                                         : (lw.wq.total_bytes + lw.wk.total_bytes +
                                            (lw.wv.valid() ? lw.wv.total_bytes : 0ull) + lw.wq.sign_in_bytes)) +
                        (lw.wgate.valid() ? lw.wgate.total_bytes : 0ull) +
                        lw.wo.total_bytes + lw.wo.sign_in_bytes +
                        static_cast<uint64_t>(lw.bq.size() + lw.bk.size() + lw.bv.size() + lw.bo.size()) * sizeof(float);
    const uint64_t fb = (lw.ffn_gate.valid() ? lw.ffn_gate.total_bytes : 0ull) +
                        lw.ffn_up.total_bytes + lw.ffn_down.total_bytes +
                        lw.ffn_up.sign_in_bytes + lw.ffn_down.sign_in_bytes +
                        static_cast<uint64_t>(lw.b_ffn_gate.size() + lw.b_ffn_up.size() + lw.b_ffn_down.size()) * sizeof(float);
    s.layer_attn_bytes[static_cast<size_t>(l)] = ab;
    s.layer_ffn_bytes[static_cast<size_t>(l)] = fb;
    s.bytes_attn_total += ab;
    s.bytes_ffn_total += fb;

    s.bytes_norms += static_cast<uint64_t>(lw.attn_norm.size() + lw.attn_norm_bias.size() +
                                           lw.post_attn_norm.size() +
                                           lw.ffn_norm.size() + lw.ffn_norm_bias.size() +
                                           lw.post_ffn_norm.size() +
                                           lw.q_norm.size() + lw.k_norm.size() +
                                           (lw.has_layer_scalar ? 1 : 0)) *
                     sizeof(float);
  }

  s.fitq1_recipe_summary = std::format("Attn={} | FFN={} | Head={}",
                                       format_code_hist(attn_code_hist),
                                       format_code_hist(ffn_code_hist),
                                       out.head.is_exact() ? vx::fitq::exact_dtype_name(out.head.exact_dtype)
                                                           : (out.head.is_plain8() ? "plain8" : "packed"));
  return out;
}

size_t packed_row_slice_streams_bytes(const Fitq1MatrixView& m, int nrows_slice) {
  if (!m.is_packed() || nrows_slice <= 0) return 0;
  return static_cast<size_t>(nrows_slice / 16) * static_cast<size_t>(m.ncols / 16) *
         static_cast<size_t>(m.tile_words) * sizeof(uint32_t);
}

void copy_packed_row_slice(const Fitq1MatrixView& m, int r0, int nrows_slice,
                           uint32_t* streams_dst, uint16_t* s_row_dst, uint32_t* out_signs_dst,
                           float* s_row_f32_dst) {
  if (!m.is_packed() || nrows_slice <= 0) return;
  if ((r0 % 16) != 0 || (nrows_slice % 16) != 0 || r0 < 0 || r0 + nrows_slice > m.nrows) {
    vx::fail("copy_packed_row_slice: invalid slice [{}, {}) for nrows={}", r0, r0 + nrows_slice, m.nrows);
  }
  if (m.rot_out > 1 && ((r0 % m.rot_out) != 0 || (nrows_slice % m.rot_out) != 0 || (r0 % 32) != 0)) {
    vx::fail("copy_packed_row_slice: slice [{}, {}) misaligned with rot_out={}", r0, r0 + nrows_slice, m.rot_out);
  }
  if (streams_dst) {
    const uint32_t* src_st = m.eff_streams();
    if (m.input_major) {
      // FITQ 2.0 input_major [K/16, N/16, W]: strided across K-tiles, contiguous within each K-tile!
      const size_t kt_n = static_cast<size_t>(m.ncols / 16);
      const size_t full_nt = static_cast<size_t>(m.nrows / 16);
      const size_t slice_nt = static_cast<size_t>(nrows_slice / 16);
      const size_t nt0 = static_cast<size_t>(r0 / 16);
      const size_t W = static_cast<size_t>(m.tile_words);
      for (size_t kt = 0; kt < kt_n; ++kt) {
        std::memcpy(streams_dst + kt * slice_nt * W,
                    src_st + (kt * full_nt + nt0) * W,
                    slice_nt * W * sizeof(uint32_t));
      }
    } else {
      const size_t row_tile_words = static_cast<size_t>(m.ncols / 16) * static_cast<size_t>(m.tile_words);
      const size_t src_word_off = static_cast<size_t>(r0 / 16) * row_tile_words;
      const size_t n_words = static_cast<size_t>(nrows_slice / 16) * row_tile_words;
      std::memcpy(streams_dst, src_st + src_word_off, n_words * sizeof(uint32_t));
    }
  }
  if (s_row_f32_dst && m.eff_s_row_f32()) {
    std::memcpy(s_row_f32_dst, m.eff_s_row_f32() + r0, static_cast<size_t>(nrows_slice) * sizeof(float));
  }
  if (s_row_dst && m.s_row) {
    std::memcpy(s_row_dst, m.s_row + r0, static_cast<size_t>(nrows_slice) * sizeof(uint16_t));
  }
  if (out_signs_dst && m.eff_out_signs() && m.rot_out > 1) {
    const size_t n_sign_words = static_cast<size_t>((nrows_slice + 31) / 32);
    std::memcpy(out_signs_dst, m.eff_out_signs() + (r0 / 32), n_sign_words * sizeof(uint32_t));
  }
}

size_t packed_col_slice_streams_bytes(const Fitq1MatrixView& m, int ncols_slice) {
  if (!m.is_packed() || ncols_slice <= 0) return 0;
  return static_cast<size_t>(m.nrows / 16) * static_cast<size_t>(ncols_slice / 16) *
         static_cast<size_t>(m.tile_words) * sizeof(uint32_t);
}

void copy_packed_col_slice(const Fitq1MatrixView& m, int c0, int ncols_slice,
                           uint32_t* streams_dst, uint32_t* sign_in_dst) {
  if (!m.is_packed() || ncols_slice <= 0) return;
  if ((c0 % 16) != 0 || (ncols_slice % 16) != 0 || c0 < 0 || c0 + ncols_slice > m.ncols) {
    vx::fail("copy_packed_col_slice: invalid slice [{}, {}) for ncols={}", c0, c0 + ncols_slice, m.ncols);
  }
  if (m.rot_in > 1 && ((c0 % m.rot_in) != 0 || (ncols_slice % m.rot_in) != 0 || (c0 % 32) != 0)) {
    vx::fail("copy_packed_col_slice: slice [{}, {}) misaligned with rot_in={}", c0, c0 + ncols_slice, m.rot_in);
  }
  if (streams_dst) {
    const uint32_t* src_st = m.eff_streams();
    const size_t W = static_cast<size_t>(m.tile_words);
    if (m.input_major) {
      // FITQ 2.0 input_major [K/16, N/16, W]: column slice is 100% CONTIGUOUS!
      const size_t nt_n = static_cast<size_t>(m.nrows / 16);
      const size_t c0_tiles = static_cast<size_t>(c0 / 16);
      const size_t slice_k_tiles = static_cast<size_t>(ncols_slice / 16);
      std::memcpy(streams_dst, src_st + c0_tiles * nt_n * W,
                  slice_k_tiles * nt_n * W * sizeof(uint32_t));
    } else {
      const int n_row_tiles = m.nrows / 16;
      const size_t full_k_tiles = static_cast<size_t>(m.ncols / 16);
      const size_t slice_k_tiles = static_cast<size_t>(ncols_slice / 16);
      const size_t c0_tiles = static_cast<size_t>(c0 / 16);
      for (int rt = 0; rt < n_row_tiles; ++rt) {
        const uint32_t* src_row = src_st + (static_cast<size_t>(rt) * full_k_tiles + c0_tiles) * W;
        uint32_t* dst_row = streams_dst + static_cast<size_t>(rt) * slice_k_tiles * W;
        std::memcpy(dst_row, src_row, slice_k_tiles * W * sizeof(uint32_t));
      }
    }
  }
  if (sign_in_dst && m.sign_in && m.rot_in > 1) {
    const size_t n_sign_words = static_cast<size_t>((ncols_slice + 31) / 32);
    std::memcpy(sign_in_dst, m.sign_in + (c0 / 32), n_sign_words * sizeof(uint32_t));
  }
}

}  // namespace axd::fitq
