// SPDX-License-Identifier: MIT
#pragma once

namespace vx::cli {

int vx_serve_main(int argc, char** argv);
int vx_spec_main(int argc, char** argv);
#if defined(VX_HAVE_CUDA)
int vx_tier_main(int argc, char** argv);
int vx_pf_main(int argc, char** argv);
#endif

}  // namespace vx::cli
