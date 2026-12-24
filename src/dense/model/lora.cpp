#include "model/lora.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <unordered_map>

#include "core/error.h"
#include "gguf/gguf.h"
#include "platform/platform.h"
#include "quant/dequant.h"

namespace axd::model {

namespace {

bool parse_lora_tensor_name(std::string_view name, int& out_layer, LoraTarget& out_target, bool& out_is_b) {
  // Match `blk.<L>.<proj>[.weight].lora_a` or `.lora_b`
  if (!name.starts_with("blk.")) return false;
  size_t pos = 4;
  size_t dot = name.find('.', pos);
  if (dot == std::string_view::npos || dot == pos) return false;
  int layer = 0;
  for (size_t i = pos; i < dot; ++i) {
    if (!std::isdigit(static_cast<unsigned char>(name[i]))) return false;
    layer = layer * 10 + (name[i] - '0');
  }

  std::string_view rest = name.substr(dot + 1);
  bool is_b = false;
  if (rest.ends_with(".lora_a")) {
    rest.remove_suffix(7);
    is_b = false;
  } else if (rest.ends_with(".lora_b")) {
    rest.remove_suffix(7);
    is_b = true;
  } else {
    return false;
  }
  if (rest.ends_with(".weight")) {
    rest.remove_suffix(7);
  }

  LoraTarget tgt = LoraTarget::Count;
  if (rest == "attn_q") tgt = LoraTarget::AttnQ;
  else if (rest == "attn_k") tgt = LoraTarget::AttnK;
  else if (rest == "attn_v") tgt = LoraTarget::AttnV;
  else if (rest == "attn_output") tgt = LoraTarget::AttnO;
  else if (rest == "ffn_gate") tgt = LoraTarget::FfnGate;
  else if (rest == "ffn_up") tgt = LoraTarget::FfnUp;
  else if (rest == "ffn_down") tgt = LoraTarget::FfnDown;
  else return false;

  out_layer = layer;
  out_target = tgt;
  out_is_b = is_b;
  return true;
}

std::pair<int, int> expected_dims(const DenseModelSpec& spec, int layer, LoraTarget tgt) {
  const auto& ls = spec.layers[static_cast<size_t>(layer)];
  switch (tgt) {
    case LoraTarget::AttnQ: return {spec.n_embd, ls.q_dim()};
    case LoraTarget::AttnK: return {spec.n_embd, ls.kv_dim()};
    case LoraTarget::AttnV: return {spec.n_embd, ls.kv_dim()};
    case LoraTarget::AttnO: return {ls.q_dim(), spec.n_embd};
    case LoraTarget::FfnGate: return {spec.n_embd, ls.n_ff};
    case LoraTarget::FfnUp: return {spec.n_embd, ls.n_ff};
    case LoraTarget::FfnDown: return {ls.n_ff, spec.n_embd};
    default: return {0, 0};
  }
}

}  // namespace

LoraSpecArg parse_lora_cli_arg(std::string_view arg) {
  LoraSpecArg out;
  // Find trailing `:<float>` (ignoring Windows drive letter `C:\` at index 1!).
  const size_t colon = arg.rfind(':');
  if (colon != std::string_view::npos && colon > 1 && colon + 1 < arg.size()) {
    const std::string tail(arg.substr(colon + 1));
    char* endp = nullptr;
    const float sc = std::strtof(tail.c_str(), &endp);
    if (endp && *endp == '\0' && std::isfinite(sc)) {
      out.path = std::string(arg.substr(0, colon));
      out.scale = sc;
      return out;
    }
  }
  out.path = std::string(arg);
  out.scale = 1.0f;
  return out;
}

LoraAdapter load_lora_gguf(const std::filesystem::path& path,
                           const DenseModelSpec& spec,
                           float user_scale) {
  const auto mf = vx::gguf::ModelFiles::open(path);
  LoraAdapter adapter;
  adapter.path = path;
  adapter.user_scale = user_scale;
  adapter.name = vx::platform::path_to_utf8(path.filename());
  if (const auto* nm = mf.kv("general.name")) adapter.name = nm->s;

  float global_alpha = 0.0f;
  if (const auto* av = mf.kv("adapter.lora.alpha")) {
    global_alpha = static_cast<float>(av->as_float());
  }
  adapter.alpha = global_alpha;

  struct RawPair {
    const vx::gguf::TensorInfo* a = nullptr;
    const vx::gguf::TensorInfo* b = nullptr;
  };
  std::unordered_map<uint64_t, RawPair> grouped;
  auto make_key = [](int l, LoraTarget t) -> uint64_t {
    return (static_cast<uint64_t>(l) << 8) | static_cast<uint64_t>(t);
  };

  for (const auto* ti : mf.tensors()) {
    int layer = -1;
    LoraTarget tgt = LoraTarget::Count;
    bool is_b = false;
    if (!parse_lora_tensor_name(ti->name, layer, tgt, is_b)) continue;
    if (layer < 0 || layer >= spec.n_layer) continue;
    auto& rp = grouped[make_key(layer, tgt)];
    if (is_b) rp.b = ti;
    else rp.a = ti;
  }

  for (const auto& [key, rp] : grouped) {
    if (!rp.a || !rp.b) continue;
    if (rp.a->shape.size() != 2 || rp.b->shape.size() != 2) continue;
    const int layer = static_cast<int>(key >> 8);
    const LoraTarget tgt = static_cast<LoraTarget>(key & 0xFFu);
    const auto [exp_in, exp_out] = expected_dims(spec, layer, tgt);

    // GGUF shape[0] = inner dim (cols), shape[1] = outer dim (rows):
    //   lora_a: [in_dim, rank] -> rank rows x in_dim cols
    //   lora_b: [rank, out_dim] -> out_dim rows x rank cols
    const int a_cols = static_cast<int>(rp.a->shape[0]);
    const int a_rows = static_cast<int>(rp.a->shape[1]);
    const int b_cols = static_cast<int>(rp.b->shape[0]);
    const int b_rows = static_cast<int>(rp.b->shape[1]);

    if (a_cols != exp_in || b_rows != exp_out || a_rows != b_cols || a_rows <= 0) {
      vx::fail("load_lora_gguf({}): shape mismatch on layer {} target {} (A=[{},{}], B=[{},{}], expected in={} out={})",
               adapter.name, layer, static_cast<int>(tgt), a_rows, a_cols, b_rows, b_cols, exp_in, exp_out);
    }

    LoraPair pair;
    pair.layer = layer;
    pair.target = tgt;
    pair.rank = a_rows;
    pair.in_dim = exp_in;
    pair.out_dim = exp_out;
    const float alpha = (global_alpha > 0.0f) ? global_alpha : static_cast<float>(pair.rank);
    pair.scale = (alpha / static_cast<float>(pair.rank)) * user_scale;

    auto deq_2d = [&](const vx::gguf::TensorInfo* ti, int nrows, int ncols, std::vector<float>& dst) {
      dst.resize(static_cast<size_t>(nrows) * static_cast<size_t>(ncols));
      const size_t rb = vx::quant::row_bytes(ti->type, ncols);
      const uint8_t* src = mf.tensor_data(*ti);
      for (int r = 0; r < nrows; ++r) {
        vx::quant::dequant_row(ti->type, src + static_cast<size_t>(r) * rb, ncols,
                               dst.data() + static_cast<size_t>(r) * ncols);
      }
    };
    deq_2d(rp.a, pair.rank, pair.in_dim, pair.a_f32);
    deq_2d(rp.b, pair.out_dim, pair.rank, pair.b_f32);
    adapter.pairs.push_back(std::move(pair));
  }

  std::sort(adapter.pairs.begin(), adapter.pairs.end(), [](const LoraPair& x, const LoraPair& y) {
    if (x.layer != y.layer) return x.layer < y.layer;
    return static_cast<int>(x.target) < static_cast<int>(y.target);
  });

  if (adapter.pairs.empty()) {
    vx::fail("load_lora_gguf({}): no matching LoRA weight pairs found for this model", adapter.name);
  }
  return adapter;
}

}  // namespace axd::model
