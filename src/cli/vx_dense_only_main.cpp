// Lightweight canonical `vx` (and `vxd` / `axd` / `adx` / `bxd` alias) CLI entrypoint for Dense-only builds (`CX_MODEL_SCOPE=dense`).
// Excludes MoE libraries completely while retaining `vx arch-matrix`, `vx version`, and 100% of Xceed-Dense CLI commands.
#ifndef CX_BRAND_NAME
#define CX_BRAND_NAME "CUDAXceed-Dense"
#endif

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "arch/arch_hooks.h"
#include "arch/execution_tier.h"
#include "core/error.h"
#include "core/json.h"
#include "core/version.h"
#include "dense/cli/axd_cli.h"
#include "platform/platform.h"

namespace {

int cmd_arch_matrix_dense(int argc, char** argv) {
  std::string json_out;
  for (int i = 2; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--json" && i + 1 < argc) {
      json_out = argv[++i];
    } else if (arg.rfind("--json=", 0) == 0) {
      json_out = std::string(arg.substr(7));
    } else {
      std::fprintf(stderr, "vx arch-matrix: unsupported option '%s'\n", argv[i]);
      return 1;
    }
  }
  struct ArchCol { int maj; int min; const char* id; const char* label; };
  static constexpr ArchCol kArchs[] = {
      {7, 0, "sm_70", "Volta (sm_70)"},
      {7, 5, "sm_75", "Turing (sm_75)"},
      {8, 6, "sm_80_86", "Ampere (sm_80/86)"},
      {8, 9, "sm_89", "Ada (sm_89)"},
      {9, 0, "sm_90a", "Hopper (sm_90a)"},
      {12, 0, "sm_120a", "Blackwell (sm_100a/120a/121a)"},
  };
  if (!json_out.empty()) {
    vx::JsonWriter j;
    j.begin_object()
        .key("brand").value(std::string(CX_BRAND_NAME))
        .key("version").value(std::string(VX_VERSION_STR))
        .key("model_scope").value(std::string("dense"))
        .key("active_arch_packs").value(std::string(vx::arch::active_packs_csv()))
        .key("matrix").begin_array();
    j.begin_object()
        .key("model").value(std::string("dense"))
        .key("label").value(std::string("Universal Dense / VLM"))
        .key("targets").begin_object();
    for (const auto& ac : kArchs) {
      const auto st = vx::arch::query_model_support(vx::arch::ModelFamily::Dense, ac.maj, ac.min);
      j.key(ac.id).value(std::string(st.tier_slug));
    }
    j.end_object().end_object().end_array().end_object();
    if (json_out == "-") {
      std::printf("%s\n", j.str().c_str());
    } else {
      std::ofstream out(vx::platform::utf8_path(json_out), std::ios::binary);
      if (!out) {
        std::fprintf(stderr, "cannot write %s\n", json_out.c_str());
        return 1;
      }
      out << j.str();
      std::printf("wrote %s\n", json_out.c_str());
    }
    return 0;
  }
  std::printf("%s %s — model_scope=dense | active_arch_packs=%s\n\n",
              CX_BRAND_NAME, VX_VERSION_STR, vx::arch::active_packs_csv());
  std::printf("%-28s %-18s %-18s %-18s %-18s %-18s %-20s\n",
              "MODEL FAMILY", "Volta (sm_70)", "Turing (sm_75)", "Ampere (sm_80/86)", "Ada (sm_89)",
              "Hopper (sm_90a)", "Blackwell (sm_120a+)");
  const auto s0 = vx::arch::query_model_support(vx::arch::ModelFamily::Dense, 7, 0);
  const auto s1 = vx::arch::query_model_support(vx::arch::ModelFamily::Dense, 7, 5);
  const auto s2 = vx::arch::query_model_support(vx::arch::ModelFamily::Dense, 8, 6);
  const auto s3 = vx::arch::query_model_support(vx::arch::ModelFamily::Dense, 8, 9);
  const auto s4 = vx::arch::query_model_support(vx::arch::ModelFamily::Dense, 9, 0);
  const auto s5 = vx::arch::query_model_support(vx::arch::ModelFamily::Dense, 12, 0);
  std::printf("%-28s %-18s %-18s %-18s %-18s %-18s %-20s\n",
              "Universal Dense / VLM",
              s0.tier_slug, s1.tier_slug, s2.tier_slug, s3.tier_slug, s4.tier_slug, s5.tier_slug);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const auto utf8_cli = vx::platform::init_cli_utf8(argc, argv);
  vx::platform::ensure_cuda_runtime_env();
  if (argc >= 2) {
    const std::string_view cmd(argv[1]);
    if (cmd == "version" || cmd == "--version" || cmd == "-V" || cmd == "-v") {
      vx::print_version_banner(vx::platform::build_id(), vx::arch::active_packs_csv());
      return 0;
    }
    if (cmd == "arch-matrix") {
      return cmd_arch_matrix_dense(argc, argv);
    }
    if (cmd == "dense") {
      std::vector<char*> sub_argv;
      sub_argv.reserve(static_cast<size_t>(argc));
      sub_argv.push_back(argv[0]);
      for (int i = 2; i < argc; ++i) sub_argv.push_back(argv[i]);
      sub_argv.push_back(nullptr);
      return axd::cli::run_dense_cli(argc - 1, sub_argv.data());
    }
  }
  return axd::cli::run_dense_cli(argc, argv);
}
