#pragma once
#include <cstdlib>
#include <string>

namespace vx::plan {

template<class Shape> inline bool tp_dense_supported(const Shape& in, int K, bool shc_p, bool has_head) {
  const char* env_tpd = std::getenv("VX_TP_DENSE");
  return K > 1 &&
      (!env_tpd || !*env_tpd || std::atoi(env_tpd) != 0) &&
      in.k_heads > 0 && in.k_heads % K == 0 && in.v_heads > 0 && in.v_heads % K == 0 &&
      in.q_heads > 0 && in.q_heads % K == 0 &&
      in.kv_heads > 0 && (in.kv_heads % K == 0 || K % in.kv_heads == 0) &&
      (!in.vd || ((in.k_heads / K) * in.vd) % 256 == 0) &&
      (!in.hd || ((in.q_heads / K) * in.hd) % 256 == 0) &&
      (!shc_p || (in.hc_count > 0 && in.hc_count % K == 0)) &&
      (!has_head || (in.vocab > 0 && in.vocab % K == 0 && (in.vocab / K) % 4 == 0));
}

inline bool tp_shardable_dense(const std::string& name, bool shc_in) {
  if (name.find("attn_qkv") != std::string::npos || name.find("attn_gate") != std::string::npos ||
      name.find("ssm_alpha") != std::string::npos || name.find("ssm_beta") != std::string::npos ||
      name.find("ssm_out") != std::string::npos || name.find("ssm_conv1d") != std::string::npos ||
      name.find("attn_q.") != std::string::npos || name.find("attn_k.") != std::string::npos ||
      name.find("attn_v.") != std::string::npos || name.find("attn_output") != std::string::npos ||
      name.ends_with(".attn_q") || name.ends_with(".attn_k") || name.ends_with(".attn_v") ||
      name.find("ffn_gate_shexp") != std::string::npos || name.find("ffn_up_shexp") != std::string::npos ||
      name.find("ffn_down_shexp") != std::string::npos ||
      name.find("ffn_up.") != std::string::npos || name.find("ffn_down.") != std::string::npos ||
      name.ends_with(".ffn_up") || name.ends_with(".ffn_down") ||
      name.find("ffn_routed_down") != std::string::npos || name.find("ffn_routed_up") != std::string::npos)
    return true;
  if (shc_in && (name.find("hc_attn_down") != std::string::npos || name.find("hc_attn_up") != std::string::npos ||
                 name.find("hc_attn_inject") != std::string::npos || name.find("hc_ffn_down") != std::string::npos ||
                 name.find("hc_ffn_up") != std::string::npos || name.find("hc_ffn_inject") != std::string::npos))
    return true;
  return false;
}

}  // namespace vx::plan
