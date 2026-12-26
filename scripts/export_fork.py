#!/usr/bin/env python3
"""Deterministic SSOT Fork Exporter for the CUDAXceed v1.0.0 Ecosystem.

Exports specialized repositories directly from the unified CUDAXceed source tree:
  - MoE + Dense specialized repos (`voltaxceed`, `turingxceed`, `amperexceed`, `adaxceed`, `blackwellxceed`):
      Full CUDAXceed source tree + active `fork/profile.cmake` + architecture-tailored CI.
  - Lean standalone Dense/VLM repos (`voltaxceed-dense`, `turingxceed-dense`, `amperexceed-dense`,
    `adaxceed-dense`, `blackwellxceed-dense`):
      Lightweight ~175-file Dense-only tree (`src/dense/*` -> `src/*` + exact shared core
      closure + standalone `CMakeLists.txt` v1.0.0 + unified CI + `ptxas` zero-spill gate),
      completely free of MoE source bloat.

Usage:
  python scripts/export_fork.py --target voltaxceed-dense --dest D:/xceed-v1/fanout/VoltaXceed-Dense --sync-existing
  python scripts/export_fork.py --target all --dest-root D:/xceed-v1/fanout --sync-existing
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


VERSION = "1.0.0"

INCLUDE_DENSE_RE = re.compile(r'^(\s*#\s*include\s+")dense/([^"]+")', re.M)


@dataclass(frozen=True)
class TargetSpec:
    slug: str
    repo_name: str
    brand_name: str
    cmake_project: str
    scope: str  # "dense" or "moe"
    bin_name: str  # primary executable: vxd / txd / axd / adx / bxd / vx
    prefix: str  # CMake option prefix: VXD / TXD / AXD / ADX / BXD / VX
    arch_packs: str  # semicolon-separated packs
    default_cuda_arch: str  # default CUDA arch spec
    arm64_cuda_arch: str  # optional ARM64 override (e.g. 121a-real for GB10)
    cuda_desc: str
    ci_cuda_pkg: str  # Ubuntu 24.04 apt CUDA version suffix, e.g. "12-8" or "12-9"
    ci_cuda_dir: str  # e.g. "/usr/local/cuda-12.9"
    ci_cuda_arch: str  # e.g. "70-real"
    ci_arm64_sm121a: bool = False
    require_blackwell_a_suffix: bool = False


TARGETS: dict[str, TargetSpec] = {
    "voltaxceed": TargetSpec(
        slug="voltaxceed",
        repo_name="VoltaXceed",
        brand_name="VoltaXceed",
        cmake_project="VoltaXceed",
        scope="moe",
        bin_name="vx",
        prefix="VX",
        arch_packs="volta;portable",
        default_cuda_arch="70-real",
        arm64_cuda_arch="",
        cuda_desc="Volta sm_70 (V100 / TITAN V) MoE + Dense",
        ci_cuda_pkg="12-9",
        ci_cuda_dir="/usr/local/cuda-12.9",
        ci_cuda_arch="70-real",
    ),
    "turingxceed": TargetSpec(
        slug="turingxceed",
        repo_name="TuringXceed",
        brand_name="TuringXceed",
        cmake_project="TuringXceed",
        scope="moe",
        bin_name="vx",
        prefix="VX",
        arch_packs="turing;portable",
        default_cuda_arch="75-real",
        arm64_cuda_arch="",
        cuda_desc="Turing sm_75 (Quadro RTX 6000/8000 / Titan RTX / RTX 2080 Ti / T4) MoE + Dense",
        ci_cuda_pkg="12-9",
        ci_cuda_dir="/usr/local/cuda-12.9",
        ci_cuda_arch="75-real",
    ),
    "amperexceed": TargetSpec(
        slug="amperexceed",
        repo_name="AmpereXceed",
        brand_name="AmpereXceed",
        cmake_project="AmpereXceed",
        scope="moe",
        bin_name="vx",
        prefix="VX",
        arch_packs="ampere;portable",
        default_cuda_arch="80-real;86-real",
        arm64_cuda_arch="",
        cuda_desc="Ampere sm_80/sm_86 (RTX 30xx / A100) MoE + Dense",
        ci_cuda_pkg="12-9",
        ci_cuda_dir="/usr/local/cuda-12.9",
        ci_cuda_arch="86-real",
    ),
    "adaxceed": TargetSpec(
        slug="adaxceed",
        repo_name="AdaXceed",
        brand_name="AdaXceed",
        cmake_project="AdaXceed",
        scope="moe",
        bin_name="vx",
        prefix="VX",
        arch_packs="ada;ampere;portable",
        default_cuda_arch="89-real",
        arm64_cuda_arch="",
        cuda_desc="Ada Lovelace sm_89 (RTX 40xx / L40S) MoE + Dense",
        ci_cuda_pkg="12-9",
        ci_cuda_dir="/usr/local/cuda-12.9",
        ci_cuda_arch="89-real",
    ),
    "blackwellxceed": TargetSpec(
        slug="blackwellxceed",
        repo_name="BlackwellXceed",
        brand_name="BlackwellXceed",
        cmake_project="BlackwellXceed",
        scope="moe",
        bin_name="vx",
        prefix="VX",
        arch_packs="blackwell;ampere;portable",
        default_cuda_arch="120a-real",
        arm64_cuda_arch="121a-real",
        cuda_desc="Blackwell sm_120a/sm_121a (RTX 50xx / DGX Spark GB10) MoE + Dense",
        ci_cuda_pkg="12-9",
        ci_cuda_dir="/usr/local/cuda-12.9",
        ci_cuda_arch="120a-real",
        ci_arm64_sm121a=True,
        require_blackwell_a_suffix=True,
    ),
    "voltaxceed-dense": TargetSpec(
        slug="voltaxceed-dense",
        repo_name="VoltaXceed-Dense",
        brand_name="VoltaXceed-Dense",
        cmake_project="VoltaXceedDense",
        scope="dense",
        bin_name="vxd",
        prefix="VXD",
        arch_packs="volta;portable",
        default_cuda_arch="70-real",
        arm64_cuda_arch="",
        cuda_desc="Volta sm_70 (V100 / TITAN V) Universal Dense/VLM Engine",
        ci_cuda_pkg="12-9",
        ci_cuda_dir="/usr/local/cuda-12.9",
        ci_cuda_arch="70-real",
    ),
    "turingxceed-dense": TargetSpec(
        slug="turingxceed-dense",
        repo_name="TuringXceed-Dense",
        brand_name="TuringXceed-Dense",
        cmake_project="TuringXceedDense",
        scope="dense",
        bin_name="txd",
        prefix="TXD",
        arch_packs="turing;portable",
        default_cuda_arch="75-real",
        arm64_cuda_arch="",
        cuda_desc="Turing sm_75 (Quadro RTX 6000/8000 / Titan RTX / RTX 2080 Ti / T4) Universal Dense/VLM Engine",
        ci_cuda_pkg="12-9",
        ci_cuda_dir="/usr/local/cuda-12.9",
        ci_cuda_arch="75-real",
    ),
    "amperexceed-dense": TargetSpec(
        slug="amperexceed-dense",
        repo_name="AmpereXceed-Dense",
        brand_name="AmpereXceed-Dense",
        cmake_project="AmpereXceedDense",
        scope="dense",
        bin_name="axd",
        prefix="AXD",
        arch_packs="ampere;portable",
        default_cuda_arch="86-real;80-real",
        arm64_cuda_arch="",
        cuda_desc="Ampere sm_86/sm_80 (RTX 30xx / A100) Universal Dense/VLM Engine",
        ci_cuda_pkg="12-9",
        ci_cuda_dir="/usr/local/cuda-12.9",
        ci_cuda_arch="86-real",
    ),
    "adaxceed-dense": TargetSpec(
        slug="adaxceed-dense",
        repo_name="AdaXceed-Dense",
        brand_name="AdaXceed-Dense",
        cmake_project="AdaXceedDense",
        scope="dense",
        bin_name="adx",
        prefix="ADX",
        arch_packs="ada;ampere;portable",
        default_cuda_arch="89-real",
        arm64_cuda_arch="",
        cuda_desc="Ada Lovelace sm_89 (RTX 40xx / L40S / RTX 6000 Ada) Universal Dense/VLM Engine",
        ci_cuda_pkg="12-9",
        ci_cuda_dir="/usr/local/cuda-12.9",
        ci_cuda_arch="89-real",
    ),
    "blackwellxceed-dense": TargetSpec(
        slug="blackwellxceed-dense",
        repo_name="BlackwellXceed-Dense",
        brand_name="BlackwellXceed-Dense",
        cmake_project="BlackwellXceedDense",
        scope="dense",
        bin_name="bxd",
        prefix="BXD",
        arch_packs="blackwell;ampere;portable",
        default_cuda_arch="120a-real",
        arm64_cuda_arch="121a-real",
        cuda_desc="Blackwell sm_120a (RTX 50xx / PRO 6000) & sm_121a (DGX Spark GB10) Universal Dense/VLM Engine",
        ci_cuda_pkg="12-9",
        ci_cuda_dir="/usr/local/cuda-12.9",
        ci_cuda_arch="120a-real",
        ci_arm64_sm121a=True,
        require_blackwell_a_suffix=True,
    ),
}

# Minimal shared core files copied from CUDAXceed/src/ into lean standalone Dense repos.
DENSE_SHARED_SRC_FILES = [
    "arch/arch_hooks.h",
    "arch/execution_tier.h",
    "arch/rank_route.h",
    "arch/ada/ada_fp8_gemm_sm89.cuh",
    "arch/ada/ada_l2_policy.cuh",
    "arch/ada/ada_nvfp4_e4m3_sm89.cuh",
    "arch/ada/ada_policy.h",
    "arch/ada/adapair_s8_imma_sm89.cuh",
    "arch/blackwell/gpu_mxfp8_gemm_sm120.cuh",
    "arch/blackwell/gpu_vtq_sm120.cuh",
    "arch/turing/turingq_imma4_sm75.cuh",
    "core/cuda_arch_compat.h",
    "core/error.h",
    "core/ggml_types.cpp",
    "core/ggml_types.h",
    "core/json.cpp",
    "core/json.h",
    "core/kv_mode.h",
    "core/parallel.h",
    "core/parse_util.h",
    "core/sha256.cpp",
    "core/sha256.h",
    "fitq/fitq_file.cpp",
    "fitq/fitq_file.h",
    "gguf/gguf.cpp",
    "gguf/gguf.h",
    "gpu/arch_policy.cuh",
    "gpu/device_ctx.cuh",
    "kern/expert_lane_layout.h",
    "multi/peer_link_policy.h",
    "platform/platform.h",
    "platform/platform_common.cpp",
    "platform/platform_internal.h",
    "platform/platform_linux.cpp",
    "platform/platform_windows.cpp",
    "platform/ram_probe.h",
    "probe/probe.h",
    "probe/probe_cuda.cu",
    "probe/probe_host.cpp",
    "quant/dequant.cpp",
    "quant/dequant.h",
    "quant/fitq.h",
    "quant/ggml_tables.h",
    "quant/nl3.h",
    "quant/nl4.h",
    "quant/nvfp4.h",
    "quant/nvfp4_bxd.h",
    "quant/vtq.h",
]

DENSE_SHARED_THIRD_PARTY_FILES = [
    "nlohmann/json.hpp",
    "nlohmann/json_fwd.hpp",
    "nlohmann/LICENSE",
    "nlohmann/SOURCE.txt",
    "stb/stb_image.h",
]

DENSE_SHARED_TEST_FILES = [
    "test_axd_host.cpp",
    "dense_hyper_w3_fixture.cpp",
    "test_audit_ptxas_spills.py",
    "test_no_global_cuda_static.py",
]

DENSE_SHARED_SCRIPT_FILES = [
    "audit_ptxas_spills.py",
    "ptxas_spill_allowlist.json",
    "install.sh",
    "install.ps1",
]

DENSE_COMMON_TOOL_DIRS = (
    "fitq128",
    "vtq128",
)

DENSE_TURING_TOOL_FILES = (
    "turing/verify_turingq_imma4.py",
)

DENSE_BLACKWELL_TOOL_FILES = (
    "blackwell/convert_hf_dense_blackwell.py",
    "blackwell/convert_hf_dflash_blackwell.py",
    "blackwell/convert_hf_gemma4_mmproj_blackwell.py",
    "blackwell/convert_hf_mmproj_blackwell.py",
    "blackwell/convert_hf_muse_glimmer_blackwell.py",
)

CODE_SUFFIXES = {".h", ".hpp", ".cuh", ".cpp", ".cu", ".inl", ".c"}


def write_text_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def copy_file_maybe_rewrite(src: Path, dst: Path, rewrite_dense_inc: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if rewrite_dense_inc and src.suffix.lower() in CODE_SUFFIXES:
        raw = src.read_text(encoding="utf-8", errors="surrogateescape")
        fixed = INCLUDE_DENSE_RE.sub(r"\1\2", raw)
        dst.write_text(fixed, encoding="utf-8", errors="surrogateescape", newline="\n")
    else:
        shutil.copy2(src, dst)


def clean_dir_if_exists(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def render_arch_pack_dense_stub(spec: TargetSpec) -> str:
    packs = [p.strip() for p in spec.arch_packs.split(";") if p.strip()]
    csv = ",".join(packs)
    checks = "\n".join(f'  if (pack == "{p}") return true;' for p in packs)
    return f"""// Auto-generated by CUDAXceed scripts/export_fork.py for {spec.brand_name} ({VERSION}).
// Lightweight arch-pack metadata implementation without MoE kernel registry dependencies.
#include "arch/arch_hooks.h"

namespace vx::arch {{

const char* active_packs_csv() {{
  return "{csv}";
}}

const char* pack_name() {{
  return "{csv}";
}}

bool is_pack_compiled(std::string_view pack) {{
{checks}
  return false;
}}

}}  // namespace vx::arch
"""


def render_dense_cmakelists(spec: TargetSpec) -> str:
    pfx = spec.prefix
    bin_name = spec.bin_name
    host_lib = f"{bin_name}host"
    cuda_lib = f"{bin_name}cuda"
    test_bin = f"{bin_name}-host-tests"
    packs = [p.strip() for p in spec.arch_packs.split(";") if p.strip()]
    pack_defs = [f'CX_ARCH_PACK_NAME="{",".join(packs)}"']
    for p in packs:
        pack_defs.append(f"CX_ARCH_PACK_{p.upper()}=1")
    pack_defs_str = " ".join(pack_defs)

    if spec.slug == "voltaxceed-dense":
        arch_select_block = f"""  if(NOT DEFINED {pfx}_CUDA_ARCH)
    if(DEFINED VX_CUDA_ARCH)
      set({pfx}_CUDA_ARCH "${{VX_CUDA_ARCH}}")
    elseif(DEFINED CX_CUDA_ARCH)
      set({pfx}_CUDA_ARCH "${{CX_CUDA_ARCH}}")
    elseif(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${{CMAKE_CUDA_ARCHITECTURES}}" STREQUAL "" AND NOT "${{CMAKE_CUDA_ARCHITECTURES}}" STREQUAL "52")
      set({pfx}_CUDA_ARCH "${{CMAKE_CUDA_ARCHITECTURES}}")
    elseif(CUDAToolkit_VERSION VERSION_LESS "13.0")
      set({pfx}_CUDA_ARCH "70-real")
    else()
      message(STATUS "{spec.brand_name}: CUDA ${{CUDAToolkit_VERSION}} >= 13.0 dropped sm_70; building sm_75/sm_80/sm_86 fatbin (use CUDA 12.x on V100 for native sm_70 SASS).")
      set({pfx}_CUDA_ARCH "75-real;80-real;86-real")
    endif()
  endif()"""
    elif spec.slug == "blackwellxceed-dense":
        arch_select_block = f"""  if(NOT DEFINED {pfx}_CUDA_ARCH)
    if(DEFINED VX_CUDA_ARCH)
      set({pfx}_CUDA_ARCH "${{VX_CUDA_ARCH}}")
    elseif(DEFINED CX_CUDA_ARCH)
      set({pfx}_CUDA_ARCH "${{CX_CUDA_ARCH}}")
    elseif(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${{CMAKE_CUDA_ARCHITECTURES}}" STREQUAL "" AND NOT "${{CMAKE_CUDA_ARCHITECTURES}}" STREQUAL "52")
      set({pfx}_CUDA_ARCH "${{CMAKE_CUDA_ARCHITECTURES}}")
    elseif(_XCEED_IS_ARM64)
      if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.9")
        set({pfx}_CUDA_ARCH "121a-real")
      else()
        message(FATAL_ERROR "{spec.brand_name}: ARM64 DGX Spark (sm_121a) requires CUDA Toolkit >= 12.9 (found ${{CUDAToolkit_VERSION}}).")
      endif()
    elseif(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
      set({pfx}_CUDA_ARCH "120a-real")
    else()
      message(WARNING "{spec.brand_name}: CUDA ${{CUDAToolkit_VERSION}} < 12.8 lacks sm_120a; falling back to sm_86.")
      set({pfx}_CUDA_ARCH "86-real")
    endif()
  endif()
  foreach(_bw_arch IN LISTS {pfx}_CUDA_ARCH)
    if(_bw_arch MATCHES "^12[01](-real|-virtual)?$")
      message(FATAL_ERROR
        "{spec.brand_name}: {pfx}_CUDA_ARCH='${{_bw_arch}}' lacks the Blackwell 'a' suffix needed for block-scaled MMA. "
        "Use -D{pfx}_CUDA_ARCH=120a-real (or 121a-real for DGX Spark) instead.")
    endif()
  endforeach()"""
    else:
        arch_select_block = f"""  if(NOT DEFINED {pfx}_CUDA_ARCH)
    if(DEFINED VX_CUDA_ARCH)
      set({pfx}_CUDA_ARCH "${{VX_CUDA_ARCH}}")
    elseif(DEFINED CX_CUDA_ARCH)
      set({pfx}_CUDA_ARCH "${{CX_CUDA_ARCH}}")
    elseif(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${{CMAKE_CUDA_ARCHITECTURES}}" STREQUAL "" AND NOT "${{CMAKE_CUDA_ARCHITECTURES}}" STREQUAL "52")
      set({pfx}_CUDA_ARCH "${{CMAKE_CUDA_ARCHITECTURES}}")
    else()
      set({pfx}_CUDA_ARCH "{spec.default_cuda_arch}")
    endif()
  endif()"""

    return f"""# Auto-generated from CUDAXceed v{VERSION} SSOT via scripts/export_fork.py ({spec.slug})
cmake_minimum_required(VERSION 3.24)
project({spec.cmake_project} VERSION {VERSION} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Accept unified VX_* / CX_* aliases as defaults without letting stale cached aliases
# silently override an explicit -D{pfx}_CUDA / -D{pfx}_WERROR / -D{pfx}_PTXAS_AUDIT.
set(_XCEED_DEFAULT_CUDA ON)
if(DEFINED VX_CUDA)
  set(_XCEED_DEFAULT_CUDA "${{VX_CUDA}}")
elseif(DEFINED CX_CUDA)
  set(_XCEED_DEFAULT_CUDA "${{CX_CUDA}}")
endif()
set(_XCEED_DEFAULT_WERROR OFF)
if(DEFINED VX_WERROR)
  set(_XCEED_DEFAULT_WERROR "${{VX_WERROR}}")
elseif(DEFINED CX_WERROR)
  set(_XCEED_DEFAULT_WERROR "${{CX_WERROR}}")
endif()
set(_XCEED_DEFAULT_PTXAS_AUDIT OFF)
if(DEFINED VX_PTXAS_AUDIT)
  set(_XCEED_DEFAULT_PTXAS_AUDIT "${{VX_PTXAS_AUDIT}}")
elseif(DEFINED CX_PTXAS_AUDIT)
  set(_XCEED_DEFAULT_PTXAS_AUDIT "${{CX_PTXAS_AUDIT}}")
endif()

option({pfx}_CUDA "Enable CUDA GPU execution ({spec.cuda_desc})" "${{_XCEED_DEFAULT_CUDA}}")
option({pfx}_WERROR "Treat compiler warnings as errors" "${{_XCEED_DEFAULT_WERROR}}")
option({pfx}_PTXAS_AUDIT "Emit verbose ptxas register/spill telemetry (-Xptxas=-v)" "${{_XCEED_DEFAULT_PTXAS_AUDIT}}")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(_XCEED_IS_X86 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
  set(_XCEED_IS_X86 TRUE)
endif()
set(_XCEED_IS_ARM64 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(_XCEED_IS_ARM64 TRUE)
endif()

if(MSVC)
  if(_XCEED_IS_X86)
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/utf-8;/Zc:__cplusplus;/EHsc;/bigobj;/arch:AVX2;/wd4100;/wd4189;/wd4244;/wd4267;/wd4324;/wd4456;/wd4458>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:__cplusplus,/EHsc,/permissive-,/bigobj,/arch:AVX2,/wd4100,/wd4189,/wd4244,/wd4267,/wd4324,/wd4456,/wd4458>"
    )
  else()
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/utf-8;/Zc:__cplusplus;/EHsc;/bigobj;/wd4100;/wd4189;/wd4244;/wd4267;/wd4324;/wd4456;/wd4458>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:__cplusplus,/EHsc,/permissive-,/bigobj,/wd4100,/wd4189,/wd4244,/wd4267,/wd4324,/wd4456,/wd4458>"
    )
  endif()
  if({pfx}_WERROR)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/WX>")
  endif()
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
  if(_XCEED_IS_X86)
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wno-unused-parameter;-mavx2;-mfma;-mf16c;-ffp-contract=off>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets;-Xcompiler=-mavx2,-mfma,-mf16c,-ffp-contract=off>"
    )
  else()
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wno-unused-parameter;-ffp-contract=off>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets;-Xcompiler=-ffp-contract=off>"
    )
  endif()
  if({pfx}_WERROR)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Werror>")
  endif()
endif()

if({pfx}_CUDA)
  find_package(CUDAToolkit REQUIRED)
{arch_select_block}
  if({pfx}_CUDA_ARCH MATCHES "(^|;)[0-9]+a(-|;|$)" AND CMAKE_VERSION VERSION_LESS "3.26")
    message(FATAL_ERROR "{spec.brand_name}: CUDA architecture 'a' targets (${{{pfx}_CUDA_ARCH}}) require CMake >= 3.26 (found ${{CMAKE_VERSION}}).")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES "${{{pfx}_CUDA_ARCH}}")
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  if(MSVC)
    if(NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
      set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
    endif()
    add_link_options(
      "$<$<CONFIG:Debug>:/NODEFAULTLIB:LIBCMTD>"
      "$<$<NOT:$<CONFIG:Debug>>:/NODEFAULTLIB:LIBCMT>"
    )
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--threads=0;--split-compile=8;-Xptxas=--split-compile=8>")
  endif()
  if({pfx}_PTXAS_AUDIT)
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>")
  endif()
  if(UNIX AND EXISTS "${{CUDAToolkit_LIBRARY_DIR}}/libcudart_static.a")
    get_target_property(_xceed_cudart_loc CUDA::cudart_static IMPORTED_LOCATION)
    if(_xceed_cudart_loc AND EXISTS "${{_xceed_cudart_loc}}")
      file(REAL_PATH "${{_xceed_cudart_loc}}" _xceed_cudart_real)
      file(REAL_PATH "${{CUDAToolkit_LIBRARY_DIR}}/libcudart_static.a" _xceed_tk_cudart_real)
      if(NOT "${{_xceed_cudart_real}}" STREQUAL "${{_xceed_tk_cudart_real}}")
        set_target_properties(CUDA::cudart_static PROPERTIES IMPORTED_LOCATION "${{_xceed_tk_cudart_real}}")
      endif()
    endif()
  endif()
  list(JOIN {pfx}_CUDA_ARCH "," _XCEED_ARCH_CSV)
  set_source_files_properties(
    src/probe/probe_cuda.cu
    PROPERTIES COMPILE_DEFINITIONS
      "VX_VERSION_STR=\\"${{PROJECT_VERSION}}\\";CX_BRAND_NAME=\\"{spec.brand_name}\\";CX_BRAND_SLUG=\\"{spec.slug}\\";VX_COMPILED_CUDA_ARCHS=\\"${{_XCEED_ARCH_CSV}}\\""
  )
  message(STATUS "{spec.brand_name} v${{PROJECT_VERSION}} CUDA ${{CUDAToolkit_VERSION}} architectures: ${{CMAKE_CUDA_ARCHITECTURES}}")
endif()

set(_XCEED_BUILD_ID "${{PROJECT_VERSION}}-{spec.slug}")
set_source_files_properties(
  src/platform/platform_common.cpp
  PROPERTIES COMPILE_DEFINITIONS "VX_BUILD_ID=\\"${{_XCEED_BUILD_ID}}\\""
)
set_source_files_properties(
  src/cli/vx_dense_only_main.cpp
  src/cli/axd_main.cpp
  src/plan/dense_planner.cpp
  src/probe/probe_host.cpp
  src/server/protocol_adapters.cpp
  src/server/openai_server.cpp
  PROPERTIES COMPILE_DEFINITIONS
    "VX_VERSION_STR=\\"${{PROJECT_VERSION}}\\";CX_BRAND_NAME=\\"{spec.brand_name}\\";CX_BRAND_SLUG=\\"{spec.slug}\\""
)

add_library({host_lib} STATIC
  src/arch/arch_pack_dense_stub.cpp
  src/platform/platform_common.cpp
  src/platform/platform_linux.cpp
  src/platform/platform_windows.cpp
  src/core/ggml_types.cpp
  src/core/json.cpp
  src/core/sha256.cpp
  src/gguf/gguf.cpp
  src/gguf/gguf_writer.cpp
  src/fitq/fitq_file.cpp
  src/fitq/fitq_dense_model.cpp
  src/probe/probe_host.cpp
  src/quant/dequant.cpp
  src/tokenizer/tokenizer.cpp
  src/model/dense_model.cpp
  src/model/engram_adapter.cpp
  src/model/lora.cpp
  src/lora/lora_adapter.cpp
  src/plan/dense_planner.cpp
  src/engine/kv_page_pool.cpp
  src/kern/cpu_fitq_avx2.cpp
  src/kern/cpu_fitq1_avx2.cpp
  src/spec/batch_scheduler_core.cpp
  src/spec/json_grammar.cpp
  src/spec/prose.cpp
  src/cli/bundle_hub.cpp
  src/cli/axd_main.cpp
  src/server/openai_server.cpp
  src/server/protocol_adapters.cpp
  src/ref/dense_ref.cpp
  src/vision/vision_image.cpp
)
target_include_directories({host_lib} PUBLIC "${{CMAKE_CURRENT_SOURCE_DIR}}/src")
target_include_directories({host_lib} SYSTEM PRIVATE "${{CMAKE_CURRENT_SOURCE_DIR}}/third_party")
target_compile_definitions({host_lib} PUBLIC {pack_defs_str})
if(WIN32)
  target_link_libraries({host_lib} PUBLIC synchronization ws2_32 shell32 secur32 crypt32)
else()
  find_package(Threads REQUIRED)
  target_link_libraries({host_lib} PUBLIC Threads::Threads ${{CMAKE_DL_LIBS}})
endif()

if({pfx}_CUDA)
  target_compile_definitions({host_lib} PUBLIC AXD_HAVE_CUDA=1 VXD_HAVE_CUDA=1 TXD_HAVE_CUDA=1 ADX_HAVE_CUDA=1 BXD_HAVE_CUDA=1 VX_HAVE_CUDA=1)
  add_library({cuda_lib} STATIC
    src/probe/probe_cuda.cu
    src/quant/fitq_encoder_128.cu
    src/quant/vtq_encoder_sm70.cu
    src/kern/gpu_fitq1.cu
    src/engine/hybrid_engine.cu
    src/engine/fitq1_engine_backend.cu
    src/engine/fitq1_tp2_backend.cu
    src/engine/tp2_engine.cu
    src/engine/pp_engine.cu
    src/vision/vision_encoder.cu
    src/spec/dflash_drafter.cu
    src/spec/speculative.cpp
    src/spec/batch_scheduler.cpp
    src/cli/axd_kcheck.cu
  )
  target_compile_definitions({cuda_lib} PUBLIC AXD_HAVE_CUDA=1 VXD_HAVE_CUDA=1 TXD_HAVE_CUDA=1 ADX_HAVE_CUDA=1 BXD_HAVE_CUDA=1 VX_HAVE_CUDA=1 {pack_defs_str})
  if(DEFINED CUDAToolkit_LIBRARY_DIR AND NOT "${{CUDAToolkit_LIBRARY_DIR}}" STREQUAL "")
    target_compile_definitions({cuda_lib} PUBLIC "VXD_CUDATOOLKIT_LIBDIR=\\"${{CUDAToolkit_LIBRARY_DIR}}\\"")
  endif()
  target_include_directories({cuda_lib} PUBLIC "${{CMAKE_CURRENT_SOURCE_DIR}}/src")
  target_include_directories({cuda_lib} SYSTEM PRIVATE "${{CMAKE_CURRENT_SOURCE_DIR}}/third_party")
  target_link_libraries({cuda_lib} PUBLIC {host_lib} CUDA::cudart_static)
  target_link_libraries({host_lib} PUBLIC CUDA::cudart_static)

  add_library(fitq_encoder SHARED src/quant/fitq_encoder_128.cu)
  target_compile_definitions(fitq_encoder PRIVATE AXD_FITQ_DLL_EXPORT=1)
  target_link_libraries(fitq_encoder PRIVATE CUDA::cudart_static)

  add_library(vtq_encoder SHARED src/quant/vtq_encoder_sm70.cu)
  target_include_directories(vtq_encoder PRIVATE "${{CMAKE_CURRENT_SOURCE_DIR}}/src")
  target_compile_definitions(vtq_encoder PRIVATE AXD_VTQ_DLL_EXPORT=1)
  target_link_libraries(vtq_encoder PRIVATE CUDA::cudart_static)
endif()

set(_XCEED_WIN_MANIFEST "")
if(MSVC AND EXISTS "${{CMAKE_CURRENT_SOURCE_DIR}}/cmake/utf8.manifest")
  set(_XCEED_WIN_MANIFEST "${{CMAKE_CURRENT_SOURCE_DIR}}/cmake/utf8.manifest")
endif()

add_executable({bin_name} src/cli/vx_dense_only_main.cpp ${{_XCEED_WIN_MANIFEST}})
if({pfx}_CUDA)
  target_link_libraries({bin_name} PRIVATE {cuda_lib} {host_lib} {cuda_lib})
  if(UNIX AND DEFINED CUDAToolkit_LIBRARY_DIR AND NOT "${{CUDAToolkit_LIBRARY_DIR}}" STREQUAL "")
    set_target_properties({bin_name} PROPERTIES BUILD_RPATH "${{CUDAToolkit_LIBRARY_DIR}}")
  endif()
else()
  target_link_libraries({bin_name} PRIVATE {host_lib})
endif()

# Emit unified `vx` CLI alias alongside `{bin_name}` for ecosystem command parity.
add_custom_command(TARGET {bin_name} POST_BUILD
  COMMAND ${{CMAKE_COMMAND}} -E copy_if_different
    "$<TARGET_FILE:{bin_name}>"
    "$<TARGET_FILE_DIR:{bin_name}>/vx${{CMAKE_EXECUTABLE_SUFFIX}}"
  COMMENT "Creating unified vx compatibility binary alias"
)

enable_testing()
add_executable({test_bin} tests/test_axd_host.cpp ${{_XCEED_WIN_MANIFEST}})
if({pfx}_CUDA)
  target_link_libraries({test_bin} PRIVATE {cuda_lib} {host_lib} {cuda_lib})
else()
  target_link_libraries({test_bin} PRIVATE {host_lib})
endif()
add_test(NAME {test_bin} COMMAND {test_bin})

add_executable(dense_hyper_w3_fixture tests/dense_hyper_w3_fixture.cpp ${{_XCEED_WIN_MANIFEST}})
if({pfx}_CUDA)
  target_link_libraries(dense_hyper_w3_fixture PRIVATE {cuda_lib} {host_lib} {cuda_lib})
else()
  target_link_libraries(dense_hyper_w3_fixture PRIVATE {host_lib})
endif()
add_test(NAME dense-hyper-w3-fixture COMMAND dense_hyper_w3_fixture)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND AND EXISTS "${{CMAKE_CURRENT_SOURCE_DIR}}/tests/test_no_global_cuda_static.py")
  add_test(NAME vx-no-global-cuda-static
    COMMAND ${{Python3_EXECUTABLE}} "${{CMAKE_CURRENT_SOURCE_DIR}}/tests/test_no_global_cuda_static.py"
    WORKING_DIRECTORY "${{CMAKE_CURRENT_SOURCE_DIR}}")
endif()
if(Python3_FOUND AND EXISTS "${{CMAKE_CURRENT_SOURCE_DIR}}/tests/test_audit_ptxas_spills.py")
  add_test(NAME vx-audit-ptxas-spills-selftest
    COMMAND ${{Python3_EXECUTABLE}} -I "${{CMAKE_CURRENT_SOURCE_DIR}}/tests/test_audit_ptxas_spills.py"
      --script "${{CMAKE_CURRENT_SOURCE_DIR}}/scripts/audit_ptxas_spills.py"
    WORKING_DIRECTORY "${{CMAKE_CURRENT_SOURCE_DIR}}")
endif()
"""


def render_dense_ci_yml(spec: TargetSpec) -> str:
    pfx = spec.prefix
    bin_name = spec.bin_name
    test_bin = f"{bin_name}-host-tests"
    cuda_ver_dot = spec.ci_cuda_pkg.replace("-", ".")
    arm64_job = ""
    if spec.ci_arm64_sm121a:
        arm64_job = f"""
  build-linux-arm64-sm121a:
    runs-on: ubuntu-24.04-arm
    steps:
      - uses: actions/checkout@v4
      - name: Install CUDA 13.0 SBSA Compiler & Runtime Dev (sm_121a)
        run: |
          set -euo pipefail
          wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/cuda-keyring_1.1-1_all.deb
          sudo dpkg -i cuda-keyring_1.1-1_all.deb
          sudo apt-get update -qq
          sudo apt-get install -y -qq ninja-build cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-cccl-13-0 cuda-crt-13-0
          echo "/usr/local/cuda-13.0/bin" >> "$GITHUB_PATH"
          echo "CUDAToolkit_ROOT=/usr/local/cuda-13.0" >> "$GITHUB_ENV"
      - name: Configure, Build & Test DGX Spark sm_121a ARM64 (-Werror)
        run: |
          set -euo pipefail
          cmake -S . -B build-arm64 -G Ninja -DCMAKE_BUILD_TYPE=Release \\
            -D{pfx}_CUDA=ON -D{pfx}_CUDA_ARCH=121a-real -D{pfx}_WERROR=ON
          cmake --build build-arm64 --target {bin_name} {test_bin} dense_hyper_w3_fixture fitq_encoder vtq_encoder -j 1
          ctest --test-dir build-arm64 --output-on-failure
"""

    return f"""name: CI ({spec.brand_name} v{VERSION})

on:
  pull_request:
    branches: [main]
  push:
    branches: [main]

concurrency:
  group: ci-${{{{ github.ref }}}}
  cancel-in-progress: true

jobs:
  host-linux-werror:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@v4
      - name: Install Build Dependencies
        run: |
          sudo apt-get update -qq
          sudo apt-get install -y -qq ninja-build
      - name: Configure, Build & Test Host (-Werror)
        run: |
          set -euo pipefail
          cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release \\
            -D{pfx}_CUDA=OFF -D{pfx}_WERROR=ON
          cmake --build build-host -j
          ctest --test-dir build-host --output-on-failure

  build-linux-cuda:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@v4
      - name: Install CUDA {cuda_ver_dot} Compiler & Runtime Dev
        run: |
          set -euo pipefail
          wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
          sudo dpkg -i cuda-keyring_1.1-1_all.deb
          sudo apt-get update -qq
          sudo apt-get install -y -qq ninja-build cuda-nvcc-{spec.ci_cuda_pkg} cuda-cudart-dev-{spec.ci_cuda_pkg} cuda-cccl-{spec.ci_cuda_pkg}
          echo "{spec.ci_cuda_dir}/bin" >> "$GITHUB_PATH"
          echo "CUDAToolkit_ROOT={spec.ci_cuda_dir}" >> "$GITHUB_ENV"
      - name: Configure, Build & Test ({spec.ci_cuda_arch}, -Werror)
        run: |
          set -euo pipefail
          cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \\
            -D{pfx}_CUDA=ON -D{pfx}_CUDA_ARCH={spec.ci_cuda_arch} -D{pfx}_WERROR=ON
          cmake --build build-cuda --target {bin_name} {test_bin} dense_hyper_w3_fixture fitq_encoder vtq_encoder -j
          ctest --test-dir build-cuda --output-on-failure
{arm64_job}"""


def export_dense_target(cx_root: Path, spec: TargetSpec, dest: Path, sync_existing: bool) -> dict[str, int]:
    dest.mkdir(parents=True, exist_ok=True)
    if sync_existing:
        # Clean only managed code directories so repo-specific docs/benchmarks/assets/.git stay intact.
        for d in ("src", "tests", "third_party", "cmake", "fork", "profiles", "tools", "benchmarks/prompts"):
            p = dest / d
            if p.exists() and d != "benchmarks/prompts":
                clean_dir_if_exists(p)
        # Remove leftover MoE top-level dirs if converting a former monorepo fork (e.g. AdaXceed-Dense).
        for stale in ("assets/moe", "scripts/vx_pull.py", "scripts/export_fork.py"):
            sp = dest / stale
            if sp.exists():
                clean_dir_if_exists(sp)

    copied = 0
    # 1. Copy src/dense/** -> dest/src/** (excluding dense.cmake)
    dense_src = cx_root / "src" / "dense"
    for f in sorted(dense_src.rglob("*")):
        if not f.is_file() or f.name == "dense.cmake":
            continue
        rel = f.relative_to(dense_src)
        copy_file_maybe_rewrite(f, dest / "src" / rel, rewrite_dense_inc=True)
        copied += 1

    # 2. Copy lightweight dense-only CLI entrypoint
    copy_file_maybe_rewrite(
        cx_root / "src" / "cli" / "vx_dense_only_main.cpp",
        dest / "src" / "cli" / "vx_dense_only_main.cpp",
        rewrite_dense_inc=True,
    )
    copied += 1

    # 3. Copy exact shared core closure from CUDAXceed/src/
    for rel_s in DENSE_SHARED_SRC_FILES:
        src_f = cx_root / "src" / rel_s
        if not src_f.is_file():
            raise FileNotFoundError(f"Missing shared source file: {src_f}")
        copy_file_maybe_rewrite(src_f, dest / "src" / rel_s, rewrite_dense_inc=True)
        copied += 1

    # 4. Generate lightweight arch-pack stub (zero MoE dependency)
    write_text_lf(dest / "src" / "arch" / "arch_pack_dense_stub.cpp", render_arch_pack_dense_stub(spec))
    copied += 1

    # 5. Copy third_party/
    for rel_t in DENSE_SHARED_THIRD_PARTY_FILES:
        copy_file_maybe_rewrite(cx_root / "third_party" / rel_t, dest / "third_party" / rel_t)
        copied += 1

    # 6. Copy cmake/utf8.manifest
    manifest = cx_root / "cmake" / "utf8.manifest"
    if manifest.is_file():
        copy_file_maybe_rewrite(manifest, dest / "cmake" / "utf8.manifest")
        copied += 1

    # 7. Copy scripts/ (zero-spill ptxas gate + install helpers)
    for rel_sc in DENSE_SHARED_SCRIPT_FILES:
        sf = cx_root / "scripts" / rel_sc
        if sf.is_file():
            copy_file_maybe_rewrite(sf, dest / "scripts" / rel_sc)
            copied += 1

    # 7b. Copy per-target Dense converter tools/
    for tdir in DENSE_COMMON_TOOL_DIRS:
        src_td = cx_root / "tools" / tdir
        if not src_td.is_dir():
            continue
        for tf in sorted(src_td.rglob("*")):
            if not tf.is_file() or "__pycache__" in tf.parts:
                continue
            rel = tf.relative_to(cx_root)
            copy_file_maybe_rewrite(tf, dest / rel)
            copied += 1
    if spec.slug == "turingxceed-dense":
        for rel_tt in DENSE_TURING_TOOL_FILES:
            ttf = cx_root / "tools" / rel_tt
            if ttf.is_file():
                copy_file_maybe_rewrite(ttf, dest / "tools" / rel_tt)
                copied += 1
    if spec.slug in ("adaxceed-dense", "blackwellxceed-dense"):
        for rel_bt in DENSE_BLACKWELL_TOOL_FILES:
            btf = cx_root / "tools" / rel_bt
            if btf.is_file():
                copy_file_maybe_rewrite(btf, dest / "tools" / rel_bt)
                copied += 1

    # 8. Copy tests/
    for rel_ts in DENSE_SHARED_TEST_FILES:
        tf = cx_root / "tests" / rel_ts
        if tf.is_file():
            copy_file_maybe_rewrite(tf, dest / "tests" / rel_ts, rewrite_dense_inc=True)
            copied += 1

    # 8b. Ensure MIT license, third-party notices, and LF attributes are always present.
    for root_meta in ("LICENSE", "THIRD_PARTY_NOTICES.md", ".gitattributes"):
        mf = cx_root / root_meta
        if mf.is_file():
            copy_file_maybe_rewrite(mf, dest / root_meta)
            copied += 1
    gi_src = cx_root / ".gitignore"
    if gi_src.is_file() and not (dest / ".gitignore").exists():
        copy_file_maybe_rewrite(gi_src, dest / ".gitignore")
        copied += 1

    # 9. Generate standalone CMakeLists.txt & unified CI workflow
    write_text_lf(dest / "CMakeLists.txt", render_dense_cmakelists(spec))
    write_text_lf(dest / ".github" / "workflows" / "ci.yml", render_dense_ci_yml(spec))
    copied += 2
    funding_src = cx_root / ".github" / "FUNDING.yml"
    if funding_src.is_file():
        copy_file_maybe_rewrite(funding_src, dest / ".github" / "FUNDING.yml")
        copied += 1

    # Verify zero leftover `#include "dense/` references in exported code
    bad_refs: list[str] = []
    for f in list((dest / "src").rglob("*")) + list((dest / "tests").rglob("*")):
        if f.is_file() and f.suffix.lower() in CODE_SUFFIXES:
            txt = f.read_text(encoding="utf-8", errors="replace")
            if INCLUDE_DENSE_RE.search(txt):
                bad_refs.append(str(f.relative_to(dest)))
    if bad_refs:
        raise RuntimeError(f"Unrewritten dense/ includes found in {spec.slug}: {bad_refs}")

    total_files = sum(1 for p in dest.rglob("*") if p.is_file() and ".git" not in p.parts)
    return {"copied": copied, "total_files": total_files}


def export_moe_target(cx_root: Path, spec: TargetSpec, dest: Path, sync_existing: bool) -> dict[str, int]:
    dest.mkdir(parents=True, exist_ok=True)
    # Managed source/build/test/script/cmake/fork dirs synced 1:1 from CUDAXceed SSOT.
    managed_dirs = ("src", "tests", "third_party", "cmake", "fork", "scripts", "tools", "profiles", "benchmarks/prompts")
    if sync_existing:
        for d in managed_dirs:
            p = dest / d
            if p.exists():
                clean_dir_if_exists(p)

    copied = 0
    for d in managed_dirs:
        src_d = cx_root / d
        if not src_d.is_dir():
            continue
        for f in sorted(src_d.rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(cx_root)
            if rel.as_posix() == "fork/profile.cmake":
                continue
            if "__pycache__" in f.parts:
                continue
            copy_file_maybe_rewrite(f, dest / rel, rewrite_dense_inc=False)
            copied += 1

    # Additive-sync runtime assets/ without deleting fork-specific media (e.g. README charts/GIFs).
    src_assets = cx_root / "assets"
    if src_assets.is_dir():
        for af in sorted(src_assets.rglob("*")):
            if not af.is_file() or "__pycache__" in af.parts:
                continue
            rel = af.relative_to(cx_root)
            copy_file_maybe_rewrite(af, dest / rel, rewrite_dense_inc=False)
            copied += 1

    # Copy top-level CMakeLists.txt, MIT license, third-party notices, and LF attributes.
    for root_meta in ("CMakeLists.txt", "LICENSE", "THIRD_PARTY_NOTICES.md", ".gitattributes"):
        mf = cx_root / root_meta
        if mf.is_file():
            copy_file_maybe_rewrite(mf, dest / root_meta)
            copied += 1
    gi_src = cx_root / ".gitignore"
    if gi_src.is_file() and not (dest / ".gitignore").exists():
        copy_file_maybe_rewrite(gi_src, dest / ".gitignore")
        copied += 1

    # Activate the specialized fork profile (`fork/profile.cmake`)
    prof_src = cx_root / "fork" / "profiles" / f"{spec.slug}.cmake"
    if not prof_src.is_file():
        raise FileNotFoundError(f"Missing fork profile: {prof_src}")
    copy_file_maybe_rewrite(prof_src, dest / "fork" / "profile.cmake")
    copied += 1

    # Copy & render upstream CI workflow with target fork brand slug for install layout checks.
    # Use regex over all known MoE slugs so re-exporting from a fork remains idempotent.
    ci_src = cx_root / ".github" / "workflows" / "ci.yml"
    if ci_src.is_file():
        ci_txt = ci_src.read_text(encoding="utf-8")
        ci_txt = re.sub(
            r"\b(share|licenses)/(?:cudaxceed|voltaxceed|turingxceed|amperexceed|adaxceed|blackwellxceed)\b",
            rf"\1/{spec.slug}",
            ci_txt,
        )
        write_text_lf(dest / ".github" / "workflows" / "ci.yml", ci_txt)
        copied += 1
    funding_src = cx_root / ".github" / "FUNDING.yml"
    if funding_src.is_file():
        copy_file_maybe_rewrite(funding_src, dest / ".github" / "FUNDING.yml")
        copied += 1

    total_files = sum(1 for p in dest.rglob("*") if p.is_file() and ".git" not in p.parts)
    return {"copied": copied, "total_files": total_files}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export specialized Xceed v1.0.0 repos from CUDAXceed SSOT")
    ap.add_argument(
        "--target",
        required=True,
        help="Target slug (voltaxceed, turingxceed, amperexceed, adaxceed, blackwellxceed, "
        "voltaxceed-dense, turingxceed-dense, amperexceed-dense, adaxceed-dense, blackwellxceed-dense, "
        "all-dense, all-moe, or all)",
    )
    ap.add_argument("--dest", help="Destination directory (single target)")
    ap.add_argument("--dest-root", help="Destination parent directory (for multi-target export)")
    ap.add_argument(
        "--sync-existing",
        action="store_true",
        help="Sync into an existing git checkout while preserving .git/, docs/, assets/, README*.md",
    )
    ap.add_argument("--source", help="CUDAXceed source root (defaults to parent of scripts/)")
    args = ap.parse_args(argv)

    cx_root = Path(args.source).resolve() if args.source else Path(__file__).resolve().parent.parent
    if not (cx_root / "CMakeLists.txt").is_file() or not (cx_root / "src" / "dense").is_dir():
        print(f"ERROR: {cx_root} does not look like a CUDAXceed root.", file=sys.stderr)
        return 2

    if args.target == "all":
        selected = list(TARGETS.values())
    elif args.target == "all-dense":
        selected = [t for t in TARGETS.values() if t.scope == "dense"]
    elif args.target == "all-moe":
        selected = [t for t in TARGETS.values() if t.scope == "moe"]
    elif args.target in TARGETS:
        selected = [TARGETS[args.target]]
    else:
        print(f"ERROR: Unknown target '{args.target}'. Valid: {', '.join(sorted(TARGETS))}", file=sys.stderr)
        return 2

    if len(selected) == 1 and args.dest:
        pairs = [(selected[0], Path(args.dest).resolve())]
    elif args.dest_root:
        dr = Path(args.dest_root).resolve()
        pairs = [(spec, dr / spec.repo_name) for spec in selected]
    else:
        print("ERROR: Specify --dest (single target) or --dest-root (multi-target).", file=sys.stderr)
        return 2

    for spec, dst in pairs:
        if spec.scope == "dense":
            stats = export_dense_target(cx_root, spec, dst, args.sync_existing)
        else:
            stats = export_moe_target(cx_root, spec, dst, args.sync_existing)
        print(
            f"[EXPORT OK] {spec.repo_name:22s} ({spec.scope:5s}, bin={spec.bin_name:3s}) "
            f"-> {dst} | synced={stats['copied']} files, total={stats['total_files']} files"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
