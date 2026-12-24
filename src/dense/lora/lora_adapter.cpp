#include "lora/lora_adapter.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "core/error.h"
#include "core/parse_util.h"
#include "gguf/gguf.h"
#include "platform/platform.h"
#include "quant/dequant.h"

namespace axd::lora {

std::pair<std::string, float> parse_lora_spec(std::string_view spec) {
  if (spec.empty()) vx::fail("lora: empty --lora specification");
  // Find trailing `:<scale>` ONLY after any path separator (so `C:\dir\a.gguf` is never split at `C:`).
  const size_t last_sep = spec.find_last_of("/\\");
  const size_t colon = spec.rfind(':');
  if (colon != std::string_view::npos && colon > 1 &&
      (last_sep == std::string_view::npos || colon > last_sep)) {
    const std::string_view tail = spec.substr(colon + 1);
    if (!tail.empty()) {
      const double sc = vx::cli::parse_strict_double(tail, "--lora scale");
      if (!std::isfinite(sc)) vx::fail("lora: non-finite scale in '{}'", spec);
      return {std::string(spec.substr(0, colon)), static_cast<float>(sc)};
    }
  }
  return {std::string(spec), 1.0f};
}

namespace {

std::vector<float> dequant_tensor_f32(const vx::gguf::ModelFiles& mf, const vx::gguf::TensorInfo& ti) {
  if (ti.shape.size() != 2) {
    vx::fail("lora: tensor '{}' must be 2D (got {}D)", ti.name, ti.shape.size());
  }
  const int ncols = static_cast<int>(ti.shape[0]);
  const int nrows = static_cast<int>(ti.shape[1]);
  const uint8_t* src = mf.tensor_data(ti);
  const size_t rb = vx::quant::row_bytes(ti.type, ncols);
  std::vector<float> out(static_cast<size_t>(nrows) * static_cast<size_t>(ncols));
  for (int r = 0; r < nrows; ++r) {
    vx::quant::dequant_row(ti.type, src + static_cast<size_t>(r) * rb, ncols,
                           out.data() + static_cast<size_t>(r) * static_cast<size_t>(ncols));
  }
  return out;
}

}  // namespace

void load_gguf_lora_into_stack(std::string_view path_and_scale,
                               const model::DenseModelSpec& model_spec,
                               LoraAdapterStack& stack) {
  const auto [path, user_scale] = parse_lora_spec(path_and_scale);
  auto mf = vx::gguf::ModelFiles::open(vx::platform::utf8_path(path));

  float alpha = -1.0f;
  if (const auto* av = mf.kv("adapter.lora.alpha")) {
    alpha = static_cast<float>(av->as_float());
  }

  if (static_cast<int>(stack.layers.size()) < model_spec.n_layer) {
    stack.layers.resize(static_cast<size_t>(model_spec.n_layer));
  }

  struct ProjBind {
    const char* gguf_name;
    int expected_in;
    int expected_out;
    std::vector<LoraPair> LoraLayer::*member;
  };

  int loaded_here = 0;
  for (int l = 0; l < model_spec.n_layer; ++l) {
    const auto& ls = model_spec.layers[static_cast<size_t>(l)];
    const ProjBind binds[] = {
        {"attn_q", model_spec.n_embd, ls.q_dim(), &LoraLayer::wq},
        {"attn_k", model_spec.n_embd, ls.kv_dim(), &LoraLayer::wk},
        {"attn_v", model_spec.n_embd, ls.kv_dim(), &LoraLayer::wv},
        {"attn_gate", model_spec.n_embd, ls.q_dim(), &LoraLayer::wgate},
        {"attn_output", ls.q_dim(), model_spec.n_embd, &LoraLayer::wo},
        {"ffn_gate", model_spec.n_embd, ls.n_ff, &LoraLayer::ffn_gate},
        {"ffn_up", model_spec.n_embd, ls.n_ff, &LoraLayer::ffn_up},
        {"ffn_down", ls.n_ff, model_spec.n_embd, &LoraLayer::ffn_down},
    };
    for (const auto& pb : binds) {
      const std::string base = "blk." + std::to_string(l) + "." + pb.gguf_name + ".weight";
      const auto* ta = mf.tensor(base + ".lora_a");
      const auto* tb = mf.tensor(base + ".lora_b");
      if (!ta && !tb) continue;
      if (!ta || !tb) {
        vx::fail("lora: '{}' is missing matching lora_a/lora_b pair for {}", path, base);
      }
      if (ta->shape.size() != 2 || tb->shape.size() != 2) {
        vx::fail("lora: '{}' tensor '{}' must be 2D", path, base);
      }
      // llama.cpp GGUF convention:
      //   lora_a: shape = [in_dim, rank] -> nrows = rank, ncols = in_dim
      //   lora_b: shape = [rank, out_dim] -> nrows = out_dim, ncols = rank
      const int a_in = static_cast<int>(ta->shape[0]);
      const int a_rank = static_cast<int>(ta->shape[1]);
      const int b_rank = static_cast<int>(tb->shape[0]);
      const int b_out = static_cast<int>(tb->shape[1]);
      if (a_rank <= 0 || a_rank != b_rank) {
        vx::fail("lora: '{}' rank mismatch on '{}' (lora_a rank={}, lora_b rank={})", path, base, a_rank, b_rank);
      }
      if (a_in != pb.expected_in || b_out != pb.expected_out) {
        vx::fail("lora: '{}' shape mismatch on '{}' (got in={} out={}, expected in={} out={})",
                 path, base, a_in, b_out, pb.expected_in, pb.expected_out);
      }
      LoraPair pair;
      pair.rank = a_rank;
      pair.in_dim = a_in;
      pair.out_dim = b_out;
      const float eff_alpha = (alpha > 0.0f) ? alpha : static_cast<float>(a_rank);
      pair.scale = (eff_alpha / static_cast<float>(a_rank)) * user_scale;
      pair.a_f32 = dequant_tensor_f32(mf, *ta);
      pair.b_f32 = dequant_tensor_f32(mf, *tb);

      (stack.layers[static_cast<size_t>(l)].*pb.member).push_back(std::move(pair));
      ++stack.total_pairs;
      stack.max_rank = std::max(stack.max_rank, a_rank);
      ++loaded_here;
    }
  }
  if (loaded_here == 0) {
    vx::fail("lora: '{}' contained 0 matching layer LoRA pairs for model '{}'", path, model_spec.name);
  }
}

void apply_lora_vec_cpu(const std::vector<LoraPair>& pairs, const float* x, float* y) {
  if (pairs.empty()) return;
  std::vector<float> tmp;
  for (const auto& lp : pairs) {
    tmp.assign(static_cast<size_t>(lp.rank), 0.0f);
    for (int r = 0; r < lp.rank; ++r) {
      const float* ar = lp.a_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(lp.in_dim);
      double s = 0.0;
      for (int k = 0; k < lp.in_dim; ++k) s += static_cast<double>(ar[k]) * x[k];
      tmp[static_cast<size_t>(r)] = static_cast<float>(s);
    }
    for (int o = 0; o < lp.out_dim; ++o) {
      const float* br = lp.b_f32.data() + static_cast<size_t>(o) * static_cast<size_t>(lp.rank);
      double s = 0.0;
      for (int r = 0; r < lp.rank; ++r) s += static_cast<double>(br[r]) * tmp[static_cast<size_t>(r)];
      y[o] += static_cast<float>(s) * lp.scale;
    }
  }
}

uint64_t LoraAdapterStack::estimate_vram_bytes(int tp_world,
                                               int max_batch_tokens,
                                               const model::DenseModelSpec* model_spec) const {
  if (empty()) return 0ull;
  const uint64_t tp = static_cast<uint64_t>(std::max(1, tp_world));
  auto sum_col_sharded = [](const std::vector<LoraPair>& vec, uint64_t shard_div) -> uint64_t {
    uint64_t b = 0;
    for (const auto& p : vec) {
      // A [rank, in_dim] is replicated per rank; B [out_dim, rank] is row-sharded across TP ranks when sharded.
      const uint64_t a_bytes = static_cast<uint64_t>(p.rank) * static_cast<uint64_t>(p.in_dim) * sizeof(float);
      const uint64_t b_rows = (static_cast<uint64_t>(p.out_dim) + shard_div - 1ull) / shard_div;
      const uint64_t b_bytes = b_rows * static_cast<uint64_t>(p.rank) * sizeof(float);
      b += a_bytes + b_bytes;
    }
    return b;
  };
  auto sum_row_sharded = [tp](const std::vector<LoraPair>& vec) -> uint64_t {
    uint64_t b = 0;
    for (const auto& p : vec) {
      // A [rank, in_dim] is col-sharded across TP ranks; B [out_dim, rank] is replicated per rank.
      const uint64_t a_cols = (static_cast<uint64_t>(p.in_dim) + tp - 1ull) / tp;
      const uint64_t a_bytes = static_cast<uint64_t>(p.rank) * a_cols * sizeof(float);
      const uint64_t b_bytes = static_cast<uint64_t>(p.out_dim) * static_cast<uint64_t>(p.rank) * sizeof(float);
      b += a_bytes + b_bytes;
    }
    return b;
  };
  uint64_t total = 0;
  for (size_t l = 0; l < layers.size(); ++l) {
    const auto& ll = layers[l];
    uint64_t kv_div = tp;
    if (model_spec && l < model_spec->layers.size()) {
      const int nhkv = model_spec->layers[l].n_head_kv;
      if (tp > 1ull && (nhkv < static_cast<int>(tp) || (nhkv % static_cast<int>(tp)) != 0)) {
        kv_div = 1ull;  // Unsharded replicated KV heads on TP=2 keep full `B` per rank
      }
    }
    total += sum_col_sharded(ll.wq, tp);
    total += sum_col_sharded(ll.wk, kv_div);
    total += sum_col_sharded(ll.wv, kv_div);
    total += sum_col_sharded(ll.wgate, tp);
    total += sum_row_sharded(ll.wo);
    total += sum_col_sharded(ll.ffn_gate, tp);
    total += sum_col_sharded(ll.ffn_up, tp);
    total += sum_row_sharded(ll.ffn_down);
  }
  // Scratch `d_lora_tmp` [max_batch, max_rank] FP32
  total += static_cast<uint64_t>(std::max(1, max_batch_tokens)) *
           static_cast<uint64_t>(std::max(1, max_rank)) * sizeof(float);
  return total;
}

}  // namespace axd::lora
