#!/usr/bin/env python3
"""Deterministic SSOT Fork Exporter for the CUDAXceed v1.2.4 Ecosystem.

Exports specialized repositories directly from the unified CUDAXceed source tree:
  - MoE + Dense specialized repos (`voltaxceed`, `turingxceed`, `amperexceed`, `adaxceed`, `hopperxceed`, `blackwellxceed`):
      Full CUDAXceed source tree + active `fork/profile.cmake` + architecture-tailored CI & Release workflows.
  - Lean standalone Dense/VLM repos (`voltaxceed-dense`, `turingxceed-dense`, `amperexceed-dense`,
    `adaxceed-dense`, `hopperxceed-dense`, `blackwellxceed-dense`):
      Lightweight ~175-file Dense-only tree (`src/dense/*` -> `src/*` + exact shared core
      closure + standalone `CMakeLists.txt` v1.2.4 + unified CI/Release workflows + `ptxas` zero-spill gate),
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


VERSION = "1.2.4"

INCLUDE_DENSE_RE = re.compile(r'^(\s*#\s*include\s+")dense/([^"]+")', re.M)


@dataclass(frozen=True)
class TargetSpec:
    slug: str
    repo_name: str
    brand_name: str
    cmake_project: str
    scope: str  # "dense" or "moe"
    bin_name: str  # primary executable: vxd / txd / axd / adx / hxd / bxd / vx
    prefix: str  # CMake option prefix: VXD / TXD / AXD / ADX / HXD / BXD / VX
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
    "hopperxceed": TargetSpec(
        slug="hopperxceed",
        repo_name="HopperXceed",
        brand_name="HopperXceed",
        cmake_project="HopperXceed",
        scope="moe",
        bin_name="vx",
        prefix="VX",
        arch_packs="hopper;ampere;portable",
        default_cuda_arch="90a-real",
        arm64_cuda_arch="",
        cuda_desc="Hopper sm_90a (H100 SXM5 / H100 PCIe / H100 NVL / H200 / GH200) MoE + Dense",
        ci_cuda_pkg="12-9",
        ci_cuda_dir="/usr/local/cuda-12.9",
        ci_cuda_arch="90a-real",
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
        cuda_desc="Blackwell sm_120a/sm_121a/sm_100a/sm_103a (RTX 50xx / PRO 6000 / DGX Spark GB10 / B200 / B300 Ultra) MoE + Dense",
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
    "hopperxceed-dense": TargetSpec(
        slug="hopperxceed-dense",
        repo_name="HopperXceed-Dense",
        brand_name="HopperXceed-Dense",
        cmake_project="HopperXceedDense",
        scope="dense",
        bin_name="hxd",
        prefix="HXD",
        arch_packs="hopper;ampere;portable",
        default_cuda_arch="90a-real",
        arm64_cuda_arch="",
        cuda_desc="Hopper sm_90a (H100 SXM5 / H100 PCIe / H100 NVL / H200 / GH200) Universal Dense/VLM Engine",
        ci_cuda_pkg="12-9",
        ci_cuda_dir="/usr/local/cuda-12.9",
        ci_cuda_arch="90a-real",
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
        cuda_desc="Blackwell sm_120a/sm_121a (RTX 50xx / PRO 6000 / DGX Spark) & sm_100a/sm_103a (B200 / B300 Ultra) Universal Dense/VLM Engine",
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
    "arch/ada/ada_xq_fp8_sm89.cuh",
    "arch/ada/adapair_s8_imma_sm89.cuh",
    "arch/blackwell/bw_datacenter_policy.h",
    "arch/blackwell/bw_tcgen05_sm100.cuh",
    "arch/blackwell/bw_tcgen05_sm100.h",
    "arch/blackwell/bw_tma_reduce.cuh",
    "arch/blackwell/bxq_tcgen05_sm100.cuh",
    "arch/blackwell/bxq_xq_mxfp8_sm120.cuh",
    "arch/blackwell/gpu_mxfp8_gemm_sm120.cuh",
    "arch/blackwell/gpu_vtq_sm120.cuh",
    "arch/hopper/hopper_decode_sm90.cuh",
    "arch/hopper/hopper_fitq2_sm90.cuh",
    "arch/hopper/hopper_fp8_sm90.cuh",
    "arch/hopper/hopper_kernels.h",
    "arch/hopper/hopper_nvfp4_e4m3_sm90.cuh",
    "arch/hopper/hopper_fa3_d128_sm90.cuh",
    "arch/hopper/hopper_m5_mxfp4_sm90.cuh",
    "arch/hopper/hopper_q8s_sm90.cuh",
    "arch/hopper/hopper_pdl.cuh",
    "arch/hopper/hopper_policy.h",
    "arch/hopper/hopper_tma.cuh",
    "arch/hopper/hopper_wgmma.cuh",
    "arch/hopper/hxq_wgmma_sm90.cuh",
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
    "core/version.h",
    "exec/window.h",
    "fitq/fitq_file.cpp",
    "fitq/fitq_file.h",
    "fitq/fitq2_codec.h",
    "fitq/fitq2_file.cpp",
    "fitq/fitq2_file.h",
    "gguf/gguf.cpp",
    "gguf/gguf.h",
    "gpu/arch_policy.cuh",
    "gpu/device_ctx.cuh",
    "gpu/green_ctx.cuh",
    "kern/expert_lane_layout.h",
    "kern/dense_gemv_dec.cuh",
    "kern/dense_tc2_mma.cuh",
    "kern/deq.cuh",
    "kern/fitq_common.cuh",
    "kern/fitq_kernels.cuh",
    "kern/gemv.cuh",
    "kern/kcommon.cuh",
    "kern/vtq_common.cuh",
    "kern/vtq_kernels.cuh",
    "kern/xq_moe_common.cuh",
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
    "quant/xq/atxq.h",
    "quant/xq/bxq.h",
    "quant/xq/txq.h",
    "quant/xq/vxq.h",
    "quant/xq/xq_common.h",
    "quant/xq/xq_kv.h",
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


def _fork_cuda_arch_tag(default_cuda_arch: str) -> str:
    sms: list[str] = []
    for item in default_cuda_arch.split(";"):
        m = re.match(r"^(\d+a?)(?:-(?:real|virtual))?$", item.strip())
        if m:
            sm = f"sm{m.group(1)}"
            if sm not in sms:
                sms.append(sm)
    if not sms:
        return "cuda12.9"
    if len(sms) == 1:
        return f"cuda12.9-{sms[0]}"
    ordered = sorted(sms, key=lambda s: int(re.sub(r"[^0-9]", "", s)))
    return f"cuda12.9-{ordered[0]}-{ordered[-1]}"


def render_fork_install_sh(cx_root: Path, spec: TargetSpec) -> str:
    txt = (cx_root / "scripts" / "install.sh").read_text(encoding="utf-8")
    txt = txt.replace("# CUDAXceed (`vx`) One-Line Linux Installer", f"# {spec.brand_name} (`{spec.bin_name}`) One-Line Linux Installer")
    txt = txt.replace("wjsghk7664/CUDAXceed", f"wjsghk7664/{spec.repo_name}")
    txt = txt.replace('BRAND="${VX_BRAND:-CUDAXceed}"', f'BRAND="${{VX_BRAND:-{spec.brand_name}}}"')
    txt = txt.replace('ASSET_PREFIX="${VX_ASSET_PREFIX:-cudaxceed}"', f'ASSET_PREFIX="${{VX_ASSET_PREFIX:-{spec.slug}}}"')
    txt = txt.replace('PRIMARY_BIN="${VX_PRIMARY_BIN:-vx}"', f'PRIMARY_BIN="${{VX_PRIMARY_BIN:-{spec.bin_name}}}"')
    return txt


def render_fork_install_ps1(cx_root: Path, spec: TargetSpec) -> str:
    txt = (cx_root / "scripts" / "install.ps1").read_text(encoding="utf-8")
    txt = txt.replace("CUDAXceed (`vx`) One-Line Windows Installer", f"{spec.brand_name} (`{spec.bin_name}`) One-Line Windows Installer")
    txt = txt.replace("wjsghk7664/CUDAXceed", f"wjsghk7664/{spec.repo_name}")
    txt = txt.replace('[string]$InstallDir = "$env:LOCALAPPDATA\\CUDAXceed\\bin"', f'[string]$InstallDir = "$env:LOCALAPPDATA\\{spec.repo_name}\\bin"')
    txt = txt.replace('[string]$Brand = "CUDAXceed"', f'[string]$Brand = "{spec.brand_name}"')
    txt = txt.replace('[string]$AssetPrefix = "cudaxceed"', f'[string]$AssetPrefix = "{spec.slug}"')
    txt = txt.replace('[string]$PrimaryBin = "vx.exe"', f'[string]$PrimaryBin = "{spec.bin_name}.exe"')
    return txt


def render_fork_release_yml(spec: TargetSpec) -> str:
    pfx = spec.prefix
    bin_name = spec.bin_name
    slug = spec.slug
    brand = spec.brand_name
    cuda_suffix = _fork_cuda_arch_tag(spec.default_cuda_arch)
    cuda_flag = f"-D{pfx}_CUDA"
    arch_flag = f"-D{pfx}_CUDA_ARCH"
    werror_flag = f"-D{pfx}_WERROR"
    if spec.scope == "moe":
        linux_verify_bins = "build-cuda/vx build-cuda/vx-serve build-cuda/vx-spec build-cuda/vx-prefill build-cuda/vx-tier"
        host_verify_bins = "build-host/vx build-host/vx-serve build-host/vx-spec"
        extra_nvcc = "-DVX_NVCC_THREADS=1"
    else:
        linux_verify_bins = f"build-cuda/{bin_name} build-cuda/vx"
        host_verify_bins = f"build-host/{bin_name} build-host/vx"
        extra_nvcc = ""

    extra_nvcc_lin = f"            {extra_nvcc} \\\n" if extra_nvcc else ""
    extra_nvcc_win = ', "-DVX_NVCC_THREADS=1"' if extra_nvcc else ""

    arm64_job = ""
    needs_list = "[build-host, build-cuda, build-windows]"
    if spec.ci_arm64_sm121a:
        needs_list = "[build-host, build-cuda, build-windows, build-arm64]"
        arm64_job = f"""
  build-arm64:
    name: Build ARM64 DGX Spark Tarball (sm_121a, CUDA 13.0)
    runs-on: ubuntu-24.04-arm
    timeout-minutes: 180
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Install CUDA 13.0 SBSA Compiler & Runtime Dev (sm_121a)
        run: |
          set -euo pipefail
          wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/cuda-keyring_1.1-1_all.deb
          sudo dpkg -i cuda-keyring_1.1-1_all.deb
          sudo apt-get update -qq
          sudo apt-get install -y -qq ninja-build cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-cccl-13-0 cuda-crt-13-0
          echo "/usr/local/cuda-13.0/bin" >> "$GITHUB_PATH"
          echo "CUDAToolkit_ROOT=/usr/local/cuda-13.0" >> "$GITHUB_ENV"

      - name: Configure, Build & Test (ARM64 sm_121a, -Werror)
        run: |
          set -euo pipefail
          SHORT_SHA="$(printf '%s' "${{GITHUB_SHA}}" | cut -c1-12)"
          cmake -S . -B build-arm64 -G Ninja \\
            -DCMAKE_BUILD_TYPE=Release \\
            {cuda_flag}=ON \\
            {arch_flag}="121a-real" \\
            {werror_flag}=ON \\
            -DVX_GIT_SHA="${{SHORT_SHA}}"
          cmake --build build-arm64 -j 2
          ctest --test-dir build-arm64 --output-on-failure

      - name: Package ARM64 Tarball
        env:
          REL_TAG: ${{{{ inputs.tag || github.ref_name }}}}
        run: |
          set -euo pipefail
          SAFE_TAG="$(printf '%s' "${{REL_TAG}}" | tr -c 'A-Za-z0-9._-' '-')"
          PKG="{slug}-${{SAFE_TAG}}-linux-arm64-cuda13.0-sm121a"
          cmake --install build-arm64 --prefix "${{PWD}}/dist/${{PKG}}"
          rm -rf build-arm64
          tar -C "${{PWD}}/dist" -czf "${{PKG}}.tar.gz" "${{PKG}}"
          rm -rf "${{PWD}}/dist"
          sha256sum "${{PKG}}.tar.gz" > "${{PKG}}.sha256"

      - name: Upload ARM64 Artifact
        uses: actions/upload-artifact@v4
        with:
          name: release-arm64-sm121a
          path: |
            {slug}-*-linux-arm64-cuda13.0-sm121a.tar.gz
            {slug}-*-linux-arm64-cuda13.0-sm121a.sha256
"""

    return f"""# Auto-generated from CUDAXceed v{VERSION} SSOT via scripts/export_fork.py ({slug})
name: Release ({brand})

on:
  push:
    tags:
      - 'v*'
  workflow_dispatch:
    inputs:
      tag:
        description: 'Release tag to package (defaults to github.ref_name)'
        required: false
        type: string

permissions:
  contents: read

jobs:
  build-host:
    name: Build Host Tarball (Linux x86_64, glibc 2.35+)
    runs-on: ubuntu-24.04
    timeout-minutes: 25
    container:
      image: ubuntu:22.04
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Install build tools (Ubuntu 22.04 glibc 2.35 + GCC 13 + CMake 3.28+)
        env:
          DEBIAN_FRONTEND: noninteractive
        run: |
          apt-get update
          apt-get install -y --no-install-recommends \\
            ca-certificates curl software-properties-common gpg-agent ninja-build python3 python3-pip binutils
          add-apt-repository -y ppa:ubuntu-toolchain-r/test
          apt-get update
          apt-get install -y --no-install-recommends g++-13
          pip3 install --no-cache-dir "cmake>=3.28,<4.0"

      - name: Configure & Build (Host-Only, WERROR, Portable glibc 2.35)
        run: |
          SHORT_SHA="$(printf '%s' "${{GITHUB_SHA}}" | cut -c1-12)"
          cmake -S . -B build-host -G Ninja \\
            -DCMAKE_BUILD_TYPE=Release \\
            -DCMAKE_CXX_COMPILER=g++-13 \\
            -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" \\
            -DCMAKE_SHARED_LINKER_FLAGS="-static-libstdc++ -static-libgcc" \\
            {cuda_flag}=OFF \\
            {werror_flag}=ON \\
            -DVX_GIT_SHA="${{SHORT_SHA}}"
          cmake --build build-host -j
          ctest --test-dir build-host --output-on-failure

      - name: Verify GLIBC <= 2.35 & Static libstdc++ Portability
        run: |
          for bin in {host_verify_bins} build-host/lib*.so; do
            test -f "$bin" || continue
            if ldd "$bin" | grep -q 'libstdc++\\.so'; then
              echo "ERROR: $bin dynamically links libstdc++.so" >&2
              exit 1
            fi
            BAD_GLIBC="$(readelf --version-info -W "$bin" | grep -oE 'GLIBC_2\\.(3[6-9]|[4-9][0-9])' | sort -u || true)"
            if [ -n "$BAD_GLIBC" ]; then
              echo "ERROR: $bin requires glibc > 2.35: $BAD_GLIBC" >&2
              exit 1
            fi
          done

      - name: Package Host Tarball
        env:
          REL_TAG: ${{{{ inputs.tag || github.ref_name }}}}
        run: |
          SAFE_TAG="$(printf '%s' "${{REL_TAG}}" | tr -c 'A-Za-z0-9._-' '-')"
          PKG="{slug}-${{SAFE_TAG}}-linux-x86_64-host"
          cmake --install build-host --prefix "${{PWD}}/dist/${{PKG}}"
          tar -C "${{PWD}}/dist" -czf "${{PKG}}.tar.gz" "${{PKG}}"
          sha256sum "${{PKG}}.tar.gz" > "${{PKG}}.sha256"

      - name: Upload Host Artifact
        uses: actions/upload-artifact@v4
        with:
          name: release-host
          path: |
            {slug}-*-linux-x86_64-host.tar.gz
            {slug}-*-linux-x86_64-host.sha256

  build-cuda:
    name: Build CUDA 12.9 Tarball ({spec.default_cuda_arch}, Linux x86_64, glibc 2.35+)
    runs-on: ubuntu-24.04
    timeout-minutes: 180
    container:
      image: nvidia/cuda:12.9.1-devel-ubuntu22.04
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Install build tools (Ubuntu 22.04 glibc 2.35 + GCC 13 + CMake 3.28+)
        env:
          DEBIAN_FRONTEND: noninteractive
        run: |
          apt-get update
          apt-get install -y --no-install-recommends \\
            ca-certificates curl software-properties-common gpg-agent ninja-build python3 python3-pip binutils
          add-apt-repository -y ppa:ubuntu-toolchain-r/test
          apt-get update
          apt-get install -y --no-install-recommends g++-13
          pip3 install --no-cache-dir "cmake>=3.28,<4.0"

      - name: Configure & Build ({spec.default_cuda_arch}, WERROR, Portable glibc 2.35)
        run: |
          SHORT_SHA="$(printf '%s' "${{GITHUB_SHA}}" | cut -c1-12)"
          cmake -S . -B build-cuda -G Ninja \\
            -DCMAKE_BUILD_TYPE=Release \\
            -DCMAKE_CXX_COMPILER=g++-13 \\
            -DCMAKE_CUDA_HOST_COMPILER=g++-13 \\
            -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" \\
            -DCMAKE_SHARED_LINKER_FLAGS="-static-libstdc++ -static-libgcc" \\
            {cuda_flag}=ON \\
            {arch_flag}="{spec.default_cuda_arch}" \\
{extra_nvcc_lin}            {werror_flag}=ON \\
            -DVX_GIT_SHA="${{SHORT_SHA}}"
          cmake --build build-cuda -j 2
          ctest --test-dir build-cuda --output-on-failure

      - name: Verify GLIBC <= 2.35 & Static libstdc++ Portability
        run: |
          for bin in {linux_verify_bins} build-cuda/lib*.so; do
            test -f "$bin" || continue
            if ldd "$bin" | grep -q 'libstdc++\\.so'; then
              echo "ERROR: $bin dynamically links libstdc++.so" >&2
              exit 1
            fi
            BAD_GLIBC="$(readelf --version-info -W "$bin" | grep -oE 'GLIBC_2\\.(3[6-9]|[4-9][0-9])' | sort -u || true)"
            if [ -n "$BAD_GLIBC" ]; then
              echo "ERROR: $bin requires glibc > 2.35: $BAD_GLIBC" >&2
              exit 1
            fi
          done

      - name: Package CUDA Tarball ({cuda_suffix})
        env:
          REL_TAG: ${{{{ inputs.tag || github.ref_name }}}}
        run: |
          SAFE_TAG="$(printf '%s' "${{REL_TAG}}" | tr -c 'A-Za-z0-9._-' '-')"
          PKG="{slug}-${{SAFE_TAG}}-linux-x86_64-{cuda_suffix}"
          cmake --install build-cuda --prefix "${{PWD}}/dist/${{PKG}}"
          rm -rf build-cuda
          tar -C "${{PWD}}/dist" -czf "${{PKG}}.tar.gz" "${{PKG}}"
          rm -rf "${{PWD}}/dist"
          sha256sum "${{PKG}}.tar.gz" > "${{PKG}}.sha256"

      - name: Upload CUDA Artifact ({cuda_suffix})
        uses: actions/upload-artifact@v4
        with:
          name: release-{cuda_suffix}
          path: |
            {slug}-*-linux-x86_64-{cuda_suffix}.tar.gz
            {slug}-*-linux-x86_64-{cuda_suffix}.sha256

  build-windows:
    name: Build Windows x64 Archive (${{{{ matrix.label }}}})
    runs-on: windows-2022
    timeout-minutes: 180
    strategy:
      fail-fast: false
      matrix:
        include:
          - suffix: {cuda_suffix}
            label: "CUDA 12.9 ({spec.default_cuda_arch})"
            cuda: "ON"
            archs: "{spec.default_cuda_arch}"
          - suffix: host
            label: "Host-Only"
            cuda: "OFF"
            archs: ""
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Activate Visual Studio 2022 x64 MSVC toolchain
        uses: ilammy/msvc-dev-cmd@v1
        with:
          arch: x64

      - name: Ensure Ninja is installed
        shell: pwsh
        run: |
          if (-not (Get-Command ninja -ErrorAction SilentlyContinue)) {{
            choco install -y --no-progress ninja
          }}

      - name: Install CUDA 12.9 Toolkit (official redistrib archives)
        if: matrix.cuda == 'ON'
        shell: pwsh
        run: |
          $ErrorActionPreference = "Stop"
          $baseUrl = "https://developer.download.nvidia.com/compute/cuda/redist"
          $manifest = Invoke-RestMethod -Uri "$baseUrl/redistrib_12.9.1.json"
          $cudaRoot = "C:\\cuda-12.9"
          New-Item -ItemType Directory -Force -Path $cudaRoot | Out-Null
          $stage = Join-Path $env:RUNNER_TEMP "cuda-redist-12.9.1"
          New-Item -ItemType Directory -Force -Path $stage | Out-Null
          foreach ($pkg in @("cuda_nvcc", "cuda_cudart", "cuda_cccl", "cuda_nvml_dev")) {{
            $entry = $manifest.$pkg.'windows-x86_64'
            if (-not $entry) {{ throw "Missing windows-x86_64 entry for $pkg in redistrib_12.9.1.json" }}
            $zipPath = Join-Path $stage "$pkg.zip"
            Write-Host "Downloading $pkg ($($entry.relative_path))..."
            curl.exe -fsSL --retry 3 --retry-delay 2 "$baseUrl/$($entry.relative_path)" -o "$zipPath"
            if ($LASTEXITCODE -ne 0) {{ throw "curl failed for $pkg (exit $LASTEXITCODE)" }}
            $gotHash = (Get-FileHash -Path $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($entry.sha256 -and $gotHash -ne $entry.sha256.ToLowerInvariant()) {{
              throw "SHA-256 mismatch for $pkg : expected $($entry.sha256), got $gotHash"
            }}
            tar.exe -xf "$zipPath" --strip-components=1 -C "$cudaRoot"
            if ($LASTEXITCODE -ne 0) {{ throw "tar extraction failed for $pkg (exit $LASTEXITCODE)" }}
            Remove-Item -Force -ErrorAction SilentlyContinue $zipPath
          }}
          Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $stage
          if (-not (Test-Path "$cudaRoot\\bin\\nvcc.exe")) {{ throw "nvcc.exe not found under $cudaRoot" }}
          if (-not (Test-Path "$cudaRoot\\lib\\x64\\cudart_static.lib")) {{ throw "cudart_static.lib not found under $cudaRoot" }}
          & "$cudaRoot\\bin\\nvcc.exe" --version
          if ($LASTEXITCODE -ne 0) {{ throw "nvcc.exe --version failed" }}
          "$cudaRoot\\bin" | Out-File -FilePath $env:GITHUB_PATH -Encoding utf8 -Append
          "CUDA_PATH=$cudaRoot" | Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append
          "CUDAToolkit_ROOT=$cudaRoot" | Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append

      - name: Configure, Build & Test (${{{{ matrix.label }}}}, /WX)
        shell: pwsh
        run: |
          $ErrorActionPreference = "Stop"
          $shortSha = $env:GITHUB_SHA.Substring(0, [Math]::Min(12, $env:GITHUB_SHA.Length))
          $cmakeArgs = @(
            "-S", ".", "-B", "build-win", "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "{cuda_flag}=${{{{ matrix.cuda }}}}",
            "{werror_flag}=ON",
            "-DVX_GIT_SHA=$shortSha"
          )
          if ("${{{{ matrix.cuda }}}}" -eq "ON") {{
            $nvccPath = (Join-Path $env:CUDA_PATH "bin\\nvcc.exe") -replace '\\\\', '/'
            $cmakeArgs += @("-DCMAKE_CUDA_COMPILER=$nvccPath", "{arch_flag}=${{{{ matrix.archs }}}}"{extra_nvcc_win})
          }}
          cmake @cmakeArgs
          if ($LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}
          $jobs = if ("${{{{ matrix.cuda }}}}" -eq "ON") {{ 2 }} else {{ 4 }}
          cmake --build build-win --parallel $jobs
          if ($LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}
          ctest --test-dir build-win --output-on-failure
          if ($LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}

      - name: Package Windows Zip Archive (${{{{ matrix.suffix }}}})
        shell: pwsh
        env:
          REL_TAG: ${{{{ inputs.tag || github.ref_name }}}}
        run: |
          $ErrorActionPreference = "Stop"
          $safeTag = ($env:REL_TAG -replace '[^A-Za-z0-9._-]', '-')
          $pkg = "{slug}-$safeTag-windows-x64-${{{{ matrix.suffix }}}}"
          $stage = Join-Path $PWD "dist\\$pkg"
          cmake --install build-win --prefix "$stage"
          if ($LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}
          Remove-Item -Recurse -Force build-win
          Compress-Archive -Path "$stage" -DestinationPath "$pkg.zip" -CompressionLevel Optimal
          Remove-Item -Recurse -Force dist
          $hash = (Get-FileHash -Path "$pkg.zip" -Algorithm SHA256).Hash.ToLowerInvariant()
          [System.IO.File]::WriteAllText("$PWD\\$pkg.sha256", "$hash  $pkg.zip`n", [System.Text.UTF8Encoding]::new($false))

      - name: Upload Windows Artifact (${{{{ matrix.suffix }}}})
        uses: actions/upload-artifact@v4
        with:
          name: release-windows-${{{{ matrix.suffix }}}}
          path: |
            {slug}-*-windows-x64-${{{{ matrix.suffix }}}}.zip
            {slug}-*-windows-x64-${{{{ matrix.suffix }}}}.sha256
{arm64_job}
  publish-release:
    name: Publish GitHub Release Assets
    needs: {needs_list}
    runs-on: ubuntu-24.04
    if: startsWith(github.ref, 'refs/tags/v') || (github.event_name == 'workflow_dispatch' && inputs.tag != '')
    permissions:
      contents: write
    steps:
      - name: Download artifacts
        uses: actions/download-artifact@v4
        with:
          path: release-assets
          merge-multiple: true

      - name: Combine SHA256SUMS.txt
        run: |
          cd release-assets
          cat *.sha256 | tr -d '\\r' | sort -k2,2 > SHA256SUMS.txt
          cat SHA256SUMS.txt

      - name: Upload assets to GitHub Release
        env:
          GH_TOKEN: ${{{{ github.token }}}}
          GH_REPO: ${{{{ github.repository }}}}
          REL_TAG: ${{{{ inputs.tag || github.ref_name }}}}
        run: |
          shopt -s nullglob
          ASSETS=(release-assets/*.tar.gz release-assets/*.zip release-assets/SHA256SUMS.txt)
          if gh release view "${{REL_TAG}}" >/dev/null 2>&1; then
            gh release upload "${{REL_TAG}}" "${{ASSETS[@]}}" --clobber
          else
            gh release create "${{REL_TAG}}" "${{ASSETS[@]}}" \\
              --verify-tag --title "{brand} ${{REL_TAG}}" --generate-notes
          fi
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
    if any(p in ("ampere", "ada", "hopper", "blackwell") for p in packs):
        pack_defs.append("CX_ARCH_HAS_SM80_PLUS=1")
    pack_defs_str = " ".join(pack_defs)

    if spec.slug == "voltaxceed-dense":
        arch_select_block = f"""  if(NOT DEFINED {pfx}_CUDA_ARCH)
    if({pfx}_NATIVE_ARCH)
      set({pfx}_CUDA_ARCH "${{_XCEED_NATIVE_SM}}")
    elseif(DEFINED VX_CUDA_ARCH)
      set({pfx}_CUDA_ARCH "${{VX_CUDA_ARCH}}")
    elseif(DEFINED CX_CUDA_ARCH)
      set({pfx}_CUDA_ARCH "${{CX_CUDA_ARCH}}")
    elseif(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${{CMAKE_CUDA_ARCHITECTURES}}" STREQUAL "" AND NOT "${{CMAKE_CUDA_ARCHITECTURES}}" STREQUAL "52")
      set({pfx}_CUDA_ARCH "${{CMAKE_CUDA_ARCHITECTURES}}")
    else()
      set({pfx}_CUDA_ARCH "70-real")
    endif()
  endif()
  if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0")
    foreach(_v_arch IN LISTS {pfx}_CUDA_ARCH)
      if(_v_arch MATCHES "^(61|70)(a)?(-(real|virtual))?$")
        message(FATAL_ERROR
          "CUDA ${{CUDAToolkit_VERSION}} does not support sm_${{CMAKE_MATCH_1}} offline compilation "
          "(requested in {pfx}_CUDA_ARCH='${{{pfx}_CUDA_ARCH}}'). "
          "Pascal/Volta (sm_61/sm_70) require CUDA 12.8-12.9; CUDA 13.x+ supports Turing (sm_75) and newer.")
      endif()
    endforeach()
  endif()"""
    elif spec.slug == "hopperxceed-dense":
        arch_select_block = f"""  if(NOT DEFINED {pfx}_CUDA_ARCH)
    if({pfx}_NATIVE_ARCH)
      set({pfx}_CUDA_ARCH "${{_XCEED_NATIVE_SM}}")
    elseif(DEFINED VX_CUDA_ARCH)
      set({pfx}_CUDA_ARCH "${{VX_CUDA_ARCH}}")
    elseif(DEFINED CX_CUDA_ARCH)
      set({pfx}_CUDA_ARCH "${{CX_CUDA_ARCH}}")
    elseif(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${{CMAKE_CUDA_ARCHITECTURES}}" STREQUAL "" AND NOT "${{CMAKE_CUDA_ARCHITECTURES}}" STREQUAL "52")
      set({pfx}_CUDA_ARCH "${{CMAKE_CUDA_ARCHITECTURES}}")
    else()
      set({pfx}_CUDA_ARCH "90a-real")
    endif()
  endif()
  set(_hp_norm_archs "")
  foreach(_hp_arch IN LISTS {pfx}_CUDA_ARCH)
    if(_hp_arch STREQUAL "90-real")
      list(APPEND _hp_norm_archs "90a-real")
    elseif(_hp_arch STREQUAL "90a-virtual")
      list(APPEND _hp_norm_archs "90-virtual")
    elseif(_hp_arch STREQUAL "90")
      message(FATAL_ERROR
        "{spec.brand_name}: {pfx}_CUDA_ARCH='${{_hp_arch}}' lacks the Hopper 'a' suffix needed for WGMMA. "
        "Use -D{pfx}_CUDA_ARCH=90a-real (or '90a-real;90-virtual') instead.")
    elseif(NOT _hp_arch STREQUAL "")
      list(APPEND _hp_norm_archs "${{_hp_arch}}")
    endif()
  endforeach()
  set({pfx}_CUDA_ARCH "${{_hp_norm_archs}}")"""
    elif spec.slug == "blackwellxceed-dense":
        arch_select_block = f"""  if(NOT DEFINED {pfx}_CUDA_ARCH)
    if({pfx}_NATIVE_ARCH)
      set({pfx}_CUDA_ARCH "${{_XCEED_NATIVE_SM}}")
    elseif(DEFINED VX_CUDA_ARCH)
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
  set(_bw_norm_archs "")
  foreach(_bw_arch IN LISTS {pfx}_CUDA_ARCH)
    if(_bw_arch STREQUAL "100-real")
      list(APPEND _bw_norm_archs "100a-real")
    elseif(_bw_arch STREQUAL "103-real")
      list(APPEND _bw_norm_archs "103a-real")
    elseif(_bw_arch STREQUAL "120-real")
      list(APPEND _bw_norm_archs "120a-real")
    elseif(_bw_arch STREQUAL "121-real")
      list(APPEND _bw_norm_archs "121a-real")
    elseif(_bw_arch STREQUAL "100a-virtual")
      list(APPEND _bw_norm_archs "100-virtual")
    elseif(_bw_arch STREQUAL "103a-virtual")
      list(APPEND _bw_norm_archs "103-virtual")
    elseif(_bw_arch STREQUAL "120a-virtual")
      list(APPEND _bw_norm_archs "120-virtual")
    elseif(_bw_arch STREQUAL "121a-virtual")
      list(APPEND _bw_norm_archs "121-virtual")
    elseif(_bw_arch STREQUAL "100" OR _bw_arch STREQUAL "103" OR _bw_arch STREQUAL "120" OR _bw_arch STREQUAL "121")
      message(FATAL_ERROR
        "{spec.brand_name}: {pfx}_CUDA_ARCH='${{_bw_arch}}' lacks the Blackwell 'a' suffix needed for block-scaled / tcgen05 MMA. "
        "Use -D{pfx}_CUDA_ARCH=${{_bw_arch}}a-real (or '${{_bw_arch}}a-real;${{_bw_arch}}-virtual') instead.")
    elseif(NOT _bw_arch STREQUAL "")
      list(APPEND _bw_norm_archs "${{_bw_arch}}")
    endif()
  endforeach()
  set({pfx}_CUDA_ARCH "${{_bw_norm_archs}}")"""
    else:
        arch_select_block = f"""  if(NOT DEFINED {pfx}_CUDA_ARCH)
    if({pfx}_NATIVE_ARCH)
      set({pfx}_CUDA_ARCH "${{_XCEED_NATIVE_SM}}")
    elseif(DEFINED VX_CUDA_ARCH)
      set({pfx}_CUDA_ARCH "${{VX_CUDA_ARCH}}")
    elseif(DEFINED CX_CUDA_ARCH)
      set({pfx}_CUDA_ARCH "${{CX_CUDA_ARCH}}")
    elseif(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${{CMAKE_CUDA_ARCHITECTURES}}" STREQUAL "" AND NOT "${{CMAKE_CUDA_ARCHITECTURES}}" STREQUAL "52")
      set({pfx}_CUDA_ARCH "${{CMAKE_CUDA_ARCHITECTURES}}")
    else()
      set({pfx}_CUDA_ARCH "{spec.default_cuda_arch}")
    endif()
  endif()"""

    extra_cuda_src = ""
    if spec.slug == "hopperxceed-dense":
        extra_cuda_src = "    src/arch/hopper/hopper_kernels.cu\n"
    elif spec.slug == "blackwellxceed-dense":
        extra_cuda_src = "    src/arch/blackwell/bw_tcgen05_sm100.cu\n"
    extra_hopper_test = ""
    if spec.slug == "hopperxceed-dense":
        extra_hopper_test = f"""
add_executable(hopper_policy_fixture tests/hopper_policy_fixture.cpp ${{_XCEED_WIN_MANIFEST}})
target_compile_definitions(hopper_policy_fixture PRIVATE CX_DENSE_STANDALONE=1)
target_link_libraries(hopper_policy_fixture PRIVATE {host_lib})
add_test(NAME hopper-policy-fixture COMMAND hopper_policy_fixture)
"""
    elif spec.slug == "blackwellxceed-dense":
        extra_hopper_test = f"""
add_executable(blackwell_wave4_policy_fixture tests/blackwell_wave4_policy_fixture.cpp ${{_XCEED_WIN_MANIFEST}})
target_compile_definitions(blackwell_wave4_policy_fixture PRIVATE CX_DENSE_STANDALONE=1)
target_link_libraries(blackwell_wave4_policy_fixture PRIVATE {host_lib})
add_test(NAME blackwell-wave4-policy-fixture COMMAND blackwell_wave4_policy_fixture)
"""
    return f"""# Auto-generated from CUDAXceed v{VERSION} SSOT via scripts/export_fork.py ({spec.slug})
cmake_minimum_required(VERSION 3.24)
project({spec.cmake_project} VERSION {VERSION} LANGUAGES CXX)
include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Resolve real git SHA (overridable via -DVX_GIT_SHA=<sha> for release builds).
if(EXISTS "${{CMAKE_SOURCE_DIR}}/.git/HEAD")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${{CMAKE_SOURCE_DIR}}/.git/HEAD")
  file(READ "${{CMAKE_SOURCE_DIR}}/.git/HEAD" _XCEED_GIT_HEAD_RAW)
  string(STRIP "${{_XCEED_GIT_HEAD_RAW}}" _XCEED_GIT_HEAD_STR)
  if(_XCEED_GIT_HEAD_STR MATCHES "^ref: (.+)$")
    if(EXISTS "${{CMAKE_SOURCE_DIR}}/.git/${{CMAKE_MATCH_1}}")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${{CMAKE_SOURCE_DIR}}/.git/${{CMAKE_MATCH_1}}")
    endif()
    if(EXISTS "${{CMAKE_SOURCE_DIR}}/.git/packed-refs")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${{CMAKE_SOURCE_DIR}}/.git/packed-refs")
    endif()
  endif()
endif()
if(NOT VX_GIT_SHA OR VX_GIT_SHA STREQUAL "unknown")
  execute_process(
    COMMAND git describe --always --dirty --abbrev=12
    WORKING_DIRECTORY ${{CMAKE_SOURCE_DIR}}
    OUTPUT_VARIABLE VX_GIT_SHA
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
endif()
if(NOT VX_GIT_SHA)
  set(VX_GIT_SHA "unknown")
endif()

# Host compiler lower-bound checks (C++20 <format>).
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13)
    message(FATAL_ERROR "{spec.brand_name} needs GCC >= 13 for C++20 <format> (found ${{CMAKE_CXX_COMPILER_VERSION}})")
  endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 17)
    message(FATAL_ERROR "{spec.brand_name} needs Clang >= 17 for C++20 <format> (found ${{CMAKE_CXX_COMPILER_VERSION}})")
  endif()
elseif(MSVC)
  if(MSVC_VERSION LESS 1930)
    message(FATAL_ERROR "{spec.brand_name} needs MSVC >= 1930 (Visual Studio 2022+) for C++20 <format> (found ${{MSVC_VERSION}})")
  endif()
else()
  message(FATAL_ERROR "{spec.brand_name} supports GCC, Clang and MSVC only (found ${{CMAKE_CXX_COMPILER_ID}})")
endif()

# Accept unified VX_* / CX_* aliases as defaults without letting stale cached aliases
# silently override an explicit -D{pfx}_CUDA / -D{pfx}_WERROR / -D{pfx}_PTXAS_AUDIT / -D{pfx}_NATIVE_ARCH.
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
set(_XCEED_DEFAULT_NATIVE_ARCH OFF)
if(DEFINED VX_NATIVE_ARCH)
  set(_XCEED_DEFAULT_NATIVE_ARCH "${{VX_NATIVE_ARCH}}")
elseif(DEFINED CX_NATIVE_ARCH)
  set(_XCEED_DEFAULT_NATIVE_ARCH "${{CX_NATIVE_ARCH}}")
endif()
set(_XCEED_DEFAULT_ALLOW_UNSUP OFF)
if(DEFINED VX_ALLOW_UNSUPPORTED_COMPILER)
  set(_XCEED_DEFAULT_ALLOW_UNSUP "${{VX_ALLOW_UNSUPPORTED_COMPILER}}")
endif()

option({pfx}_CUDA "Enable CUDA GPU execution ({spec.cuda_desc})" "${{_XCEED_DEFAULT_CUDA}}")
option({pfx}_WERROR "Treat compiler warnings as errors" "${{_XCEED_DEFAULT_WERROR}}")
option({pfx}_PTXAS_AUDIT "Emit verbose ptxas register/spill telemetry (-Xptxas=-v)" "${{_XCEED_DEFAULT_PTXAS_AUDIT}}")
option({pfx}_NATIVE_ARCH "Compile CUDA kernels only for the locally detected GPU (fast developer build)" "${{_XCEED_DEFAULT_NATIVE_ARCH}}")
option({pfx}_ALLOW_UNSUPPORTED_COMPILER "Downgrade CUDA host compiler ceiling checks to warnings" "${{_XCEED_DEFAULT_ALLOW_UNSUP}}")
if({pfx}_ALLOW_UNSUPPORTED_COMPILER)
  set(_XCEED_COMP_CHECK_LEVEL WARNING)
else()
  set(_XCEED_COMP_CHECK_LEVEL FATAL_ERROR)
endif()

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
  if(WIN32 AND NOT DEFINED CUDAToolkit_ROOT AND "$ENV{{CUDA_PATH}}" STREQUAL "")
    set(_XCEED_WIN_PF "$ENV{{ProgramFiles}}")
    if(NOT _XCEED_WIN_PF)
      set(_XCEED_WIN_PF "C:/Program Files")
    endif()
    foreach(_cuda_cand "v12.9" "v12.8")
      if(EXISTS "${{_XCEED_WIN_PF}}/NVIDIA GPU Computing Toolkit/CUDA/${{_cuda_cand}}/bin/nvcc.exe")
        set(CUDAToolkit_ROOT "${{_XCEED_WIN_PF}}/NVIDIA GPU Computing Toolkit/CUDA/${{_cuda_cand}}")
        break()
      endif()
    endforeach()
  endif()
  find_package(CUDAToolkit REQUIRED)
  set(_XCEED_NATIVE_SM "{spec.default_cuda_arch}")
  if({pfx}_NATIVE_ARCH)
    execute_process(
      COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
      RESULT_VARIABLE _xceed_nvsmi_rc
      OUTPUT_VARIABLE _xceed_nvsmi_out
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(_xceed_nvsmi_rc EQUAL 0 AND _xceed_nvsmi_out MATCHES "([0-9]+)\\.([0-9]+)")
      set(_xceed_cc "${{CMAKE_MATCH_1}}${{CMAKE_MATCH_2}}")
      if(_xceed_cc STREQUAL "90" OR _xceed_cc STREQUAL "100" OR _xceed_cc STREQUAL "103" OR _xceed_cc STREQUAL "120" OR _xceed_cc STREQUAL "121")
        set(_XCEED_NATIVE_SM "${{_xceed_cc}}a-real")
      else()
        set(_XCEED_NATIVE_SM "${{_xceed_cc}}-real")
      endif()
      message(STATUS "{spec.brand_name}: {pfx}_NATIVE_ARCH=ON detected local GPU -> ${{_XCEED_NATIVE_SM}}")
    else()
      message(WARNING "{spec.brand_name}: {pfx}_NATIVE_ARCH=ON could not query nvidia-smi; falling back to {spec.default_cuda_arch}")
    endif()
  endif()
{arch_select_block}
  if({pfx}_CUDA_ARCH MATCHES "(^|;)[0-9]+a(-|;|$)" AND CMAKE_VERSION VERSION_LESS "3.26")
    message(FATAL_ERROR "{spec.brand_name}: CUDA architecture 'a' targets (${{{pfx}_CUDA_ARCH}}) require CMake >= 3.26 (found ${{CMAKE_VERSION}}).")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES "${{{pfx}_CUDA_ARCH}}")
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  if(UNIX AND NOT CMAKE_CUDA_HOST_COMPILER AND "$ENV{{CUDAHOSTCXX}}" STREQUAL "" AND CMAKE_CXX_COMPILER)
    set(CMAKE_CUDA_HOST_COMPILER "${{CMAKE_CXX_COMPILER}}" CACHE FILEPATH "CUDA host compiler" FORCE)
  endif()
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
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "12.8")
    message(FATAL_ERROR "{spec.brand_name} requires CUDA >= 12.8 (found nvcc ${{CMAKE_CUDA_COMPILER_VERSION}})")
  endif()
  set(_XCEED_CUDA12_HINT "Pass -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14 (Linux) or -T v143 (VS 2022)")
  set(_XCEED_CUDA13_HINT "Pass -DCMAKE_CXX_COMPILER=g++-15 -DCMAKE_CUDA_HOST_COMPILER=g++-15 (Linux) or -T v143 (VS 2022)")
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "13.0")
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 15)
      message(${{_XCEED_COMP_CHECK_LEVEL}} "CUDA ${{CMAKE_CUDA_COMPILER_VERSION}} needs GCC 13-14 (found ${{CMAKE_CXX_COMPILER_VERSION}}). ${{_XCEED_CUDA12_HINT}}, or pass -D{pfx}_ALLOW_UNSUPPORTED_COMPILER=ON.")
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 20)
      message(${{_XCEED_COMP_CHECK_LEVEL}} "CUDA ${{CMAKE_CUDA_COMPILER_VERSION}} needs Clang 17-19 (found ${{CMAKE_CXX_COMPILER_VERSION}}). ${{_XCEED_CUDA12_HINT}}, or pass -D{pfx}_ALLOW_UNSUPPORTED_COMPILER=ON.")
    elseif(MSVC AND MSVC_VERSION GREATER 1944)
      message(${{_XCEED_COMP_CHECK_LEVEL}} "CUDA ${{CMAKE_CUDA_COMPILER_VERSION}} needs MSVC of VS 2022 (_MSC_VER 1930-1944, found ${{MSVC_VERSION}}). ${{_XCEED_CUDA12_HINT}}, or pass -D{pfx}_ALLOW_UNSUPPORTED_COMPILER=ON.")
    endif()
  elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "13.2")
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 16)
      message(${{_XCEED_COMP_CHECK_LEVEL}} "CUDA ${{CMAKE_CUDA_COMPILER_VERSION}} supports GCC 13-15 (found ${{CMAKE_CXX_COMPILER_VERSION}}). ${{_XCEED_CUDA13_HINT}}, or pass -D{pfx}_ALLOW_UNSUPPORTED_COMPILER=ON.")
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 21)
      message(${{_XCEED_COMP_CHECK_LEVEL}} "CUDA ${{CMAKE_CUDA_COMPILER_VERSION}} supports Clang 17-20 (found ${{CMAKE_CXX_COMPILER_VERSION}}). ${{_XCEED_CUDA13_HINT}}, or pass -D{pfx}_ALLOW_UNSUPPORTED_COMPILER=ON.")
    elseif(MSVC AND MSVC_VERSION GREATER 1944)
      message(${{_XCEED_COMP_CHECK_LEVEL}} "CUDA ${{CMAKE_CUDA_COMPILER_VERSION}} supports MSVC of VS 2022 (_MSC_VER 1930-1944, found ${{MSVC_VERSION}}). ${{_XCEED_CUDA13_HINT}}, or pass -D{pfx}_ALLOW_UNSUPPORTED_COMPILER=ON.")
    endif()
  endif()
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--threads=0;--split-compile=8;-Xptxas=--split-compile=8>")
  endif()
  option({pfx}_CUDA_FATBIN_COMPRESS "Compress embedded CUDA fatbinaries (--compress-mode=size on CUDA 12.9+, -Xfatbin=-compress-all on older)" ON)
  if({pfx}_CUDA_FATBIN_COMPRESS)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.9")
      string(APPEND CMAKE_CUDA_FLAGS " --compress-mode=size")
    else()
      string(APPEND CMAKE_CUDA_FLAGS " -Xfatbin=-compress-all")
    endif()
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
  if(CMAKE_CUDA_COMPILER_VERSION MATCHES "^([0-9]+)\\.([0-9]+)")
    set(_XCEED_CUDA_MAJ "${{CMAKE_MATCH_1}}")
    set(_XCEED_CUDA_MIN "${{CMAKE_MATCH_2}}")
  else()
    set(_XCEED_CUDA_MAJ "${{CUDAToolkit_VERSION_MAJOR}}")
    set(_XCEED_CUDA_MIN "${{CUDAToolkit_VERSION_MINOR}}")
  endif()
  list(JOIN {pfx}_CUDA_ARCH "," _XCEED_ARCH_CSV)
  add_compile_definitions(
    VX_CUDA_VERSION_MAJOR=${{_XCEED_CUDA_MAJ}}
    VX_CUDA_VERSION_MINOR=${{_XCEED_CUDA_MIN}}
    VX_COMPILED_CUDA_ARCHS="${{_XCEED_ARCH_CSV}}"
  )
  set_source_files_properties(
    src/probe/probe_cuda.cu
    PROPERTIES COMPILE_DEFINITIONS
      "VX_VERSION_STR=\\"${{PROJECT_VERSION}}\\";CX_VERSION_STR=\\"${{PROJECT_VERSION}}\\";VX_GIT_SHA=\\"${{VX_GIT_SHA}}\\";CX_BRAND_NAME=\\"{spec.brand_name}\\";CX_BRAND_SLUG=\\"{spec.slug}\\""
  )
  message(STATUS "{spec.brand_name} v${{PROJECT_VERSION}} CUDA ${{CUDAToolkit_VERSION}} architectures: ${{CMAKE_CUDA_ARCHITECTURES}}")
else()
  add_compile_definitions(VX_COMPILED_CUDA_ARCHS="none")
endif()

set(_XCEED_BUILD_ID "${{VX_GIT_SHA}}-{spec.slug}")
set_source_files_properties(
  src/platform/platform_common.cpp
  PROPERTIES COMPILE_DEFINITIONS "VX_BUILD_ID=\\"${{_XCEED_BUILD_ID}}\\""
)
set_source_files_properties(
  src/cli/vx_dense_only_main.cpp
  src/cli/axd_main.cpp
  src/cli/bundle_hub.cpp
  src/plan/dense_planner.cpp
  src/probe/probe_host.cpp
  src/server/protocol_adapters.cpp
  src/server/openai_server.cpp
  PROPERTIES COMPILE_DEFINITIONS
    "VX_VERSION_STR=\\"${{PROJECT_VERSION}}\\";CX_VERSION_STR=\\"${{PROJECT_VERSION}}\\";VX_GIT_SHA=\\"${{VX_GIT_SHA}}\\";CX_BRAND_NAME=\\"{spec.brand_name}\\";CX_BRAND_SLUG=\\"{spec.slug}\\";CX_DENSE_CLI_NAME=\\"{bin_name}\\""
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
  src/fitq/fitq2_file.cpp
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
  src/kern/cpu_fitq2_avx2.cpp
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
  target_compile_definitions({host_lib} PUBLIC AXD_HAVE_CUDA=1 VXD_HAVE_CUDA=1 TXD_HAVE_CUDA=1 ADX_HAVE_CUDA=1 HXD_HAVE_CUDA=1 BXD_HAVE_CUDA=1 VX_HAVE_CUDA=1)
  add_library({cuda_lib} STATIC
    src/probe/probe_cuda.cu
    src/quant/fitq_encoder_128.cu
    src/quant/vtq_encoder_sm70.cu
    src/quant/xq_encoder.cu
    src/kern/gpu_fitq1.cu
    src/kern/gpu_fitq2.cu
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
{extra_cuda_src}  )
  target_compile_definitions({cuda_lib} PUBLIC AXD_HAVE_CUDA=1 VXD_HAVE_CUDA=1 TXD_HAVE_CUDA=1 ADX_HAVE_CUDA=1 HXD_HAVE_CUDA=1 BXD_HAVE_CUDA=1 VX_HAVE_CUDA=1 {pack_defs_str})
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
    set_target_properties({bin_name} PROPERTIES BUILD_RPATH "${{CUDAToolkit_LIBRARY_DIR}}" INSTALL_RPATH "${{CUDAToolkit_LIBRARY_DIR}}")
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

# Standard install layout (`cmake --install <build> --prefix <prefix>`)
install(TARGETS {bin_name} RUNTIME DESTINATION "${{CMAKE_INSTALL_BINDIR}}")
install(PROGRAMS "$<TARGET_FILE_DIR:{bin_name}>/vx${{CMAKE_EXECUTABLE_SUFFIX}}"
  DESTINATION "${{CMAKE_INSTALL_BINDIR}}" OPTIONAL)
if({pfx}_CUDA)
  install(TARGETS fitq_encoder vtq_encoder
    RUNTIME DESTINATION "${{CMAKE_INSTALL_BINDIR}}"
    LIBRARY DESTINATION "${{CMAKE_INSTALL_LIBDIR}}"
    ARCHIVE DESTINATION "${{CMAKE_INSTALL_LIBDIR}}")
endif()
install(FILES LICENSE THIRD_PARTY_NOTICES.md
  DESTINATION "${{CMAKE_INSTALL_DATADIR}}/licenses/{spec.slug}" OPTIONAL)
install(FILES scripts/install.sh scripts/install.ps1
  DESTINATION "${{CMAKE_INSTALL_DATADIR}}/{spec.slug}/scripts" OPTIONAL)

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
{extra_hopper_test}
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
          cmake --build build-arm64 -j 1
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
          cmake --build build-cuda -j 2
          ctest --test-dir build-cuda --output-on-failure
{arm64_job}"""


FORK_HUB_BANNER_MARKER = "<!-- XCEED-HUB-BANNER-V1 -->"

FORK_HUB_BANNERS: dict[str, str] = {
    "README.md": (
        f"{FORK_HUB_BANNER_MARKER}\n"
        f"> 🚀 **Unified Hub `v{VERSION}` is Live:** Built from **[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)** "
        f"(all 6 NVIDIA architectures `sm_70..sm_121a` + `sm_61`, MoE + Dense + Mixed-GPU). "
        f"Star & Watch **[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)** · "
        f"[Interactive Setup Hub](https://wjsghk7664.github.io/CUDAXceed/) · "
        f"[XceedSimulator](https://karwin7664-xceed-simulator.static.hf.space) · "
        f"[Discussions](https://github.com/wjsghk7664/CUDAXceed/discussions) · "
        f"[Sponsor](https://github.com/sponsors/wjsghk7664)"
    ),
    "README.ko.md": (
        f"{FORK_HUB_BANNER_MARKER}\n"
        f"> 🚀 **통합 본진 `CUDAXceed v{VERSION}` 출시:** 이 세대 특화 포크는 6개 네이티브 아키텍처(`sm_70..sm_121a` + `sm_61`) 통합 엔진 "
        f"**[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)**에서 빌드됩니다. "
        f"**[본진 Star & Watch](https://github.com/wjsghk7664/CUDAXceed)** · "
        f"[인터랙티브 셋업 허브](https://wjsghk7664.github.io/CUDAXceed/) · "
        f"[XceedSimulator](https://karwin7664-xceed-simulator.static.hf.space) · "
        f"[Discussions](https://github.com/wjsghk7664/CUDAXceed/discussions) · "
        f"[후원하기](https://github.com/sponsors/wjsghk7664)"
    ),
    "README.zh-CN.md": (
        f"{FORK_HUB_BANNER_MARKER}\n"
        f"> 🚀 **统一主仓库 `CUDAXceed v{VERSION}` 发布：** 本架构专用分支构建自 6 大原生架构（`sm_70..sm_121a` + `sm_61`）统一引擎 "
        f"**[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)**。"
        f"**[主仓库 Star & Watch](https://github.com/wjsghk7664/CUDAXceed)** · "
        f"[交互式配置中心](https://wjsghk7664.github.io/CUDAXceed/) · "
        f"[XceedSimulator](https://karwin7664-xceed-simulator.static.hf.space) · "
        f"[Discussions](https://github.com/wjsghk7664/CUDAXceed/discussions) · "
        f"[赞助支持](https://github.com/sponsors/wjsghk7664)"
    ),
    "README.ja.md": (
        f"{FORK_HUB_BANNER_MARKER}\n"
        f"> 🚀 **統合ハブ `CUDAXceed v{VERSION}` リリース：** 本アーキテクチャ特化フォークは 6 世代ネイティブ統合エンジン "
        f"**[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)**（`sm_70..sm_121a` + `sm_61`）からビルドされています。"
        f"**[統合ハブを Star & Watch](https://github.com/wjsghk7664/CUDAXceed)** · "
        f"[インタラクティブセットアップハブ](https://wjsghk7664.github.io/CUDAXceed/) · "
        f"[XceedSimulator](https://karwin7664-xceed-simulator.static.hf.space) · "
        f"[Discussions](https://github.com/wjsghk7664/CUDAXceed/discussions) · "
        f"[スポンサー](https://github.com/sponsors/wjsghk7664)"
    ),
}

_FORK_HUB_BANNER_RE = re.compile(
    r"<!-- XCEED-HUB-BANNER-V1 -->\r?\n>[^\r\n]*",
    re.M,
)
_FORK_BADGE_VER_URL_RE = re.compile(r"(img\.shields\.io/badge/Version-v)\d+\.\d+\.\d+(-)")
_FORK_BADGE_VER_ALT_RE = re.compile(r'(alt="Version:\s*v)\d+\.\d+\.\d+(")')
_FORK_BADGE_UPSTREAM_URL_RE = re.compile(r"(img\.shields\.io/badge/Upstream-CUDAXceed%20v)\d+\.\d+\.\d+(-)")
_FORK_BADGE_UPSTREAM_ALT_RE = re.compile(r'(alt="Upstream CUDAXceed v)\d+\.\d+\.\d+(")')
_FORK_INTRO_UPSTREAM_RE = re.compile(
    r"(\*\*\[CUDAXceed v)\d+\.\d+\.\d+(\]\(https://github\.com/wjsghk7664/CUDAXceed\)\*\*)"
)
_FORK_TABLE_RELEASE_ROW_RE = re.compile(
    r"^(\|\s*\*\*(?:Release Version|릴리즈 버전|发布版本|リリースバージョン)\*\*\s*\|\s*\*\*`v)\d+\.\d+\.\d+(`\*\*[^\r\n]*)$",
    re.M,
)
_FORK_INLINE_UPSTREAM_VER_RE = re.compile(r"(`CUDAXceed v)\d+\.\d+\.\d+(`)")
_FORK_TABLE_CODECS_VER_RE = re.compile(
    r"^(\|\s*\*\*(?:Quantization Codecs|양자화 코덱|量化编解码器|量子化コーデック)[\s(（]+`v)\d+\.\d+\.\d+(`[)）]\*\*\s*\|)",
    re.M,
)


def sync_fork_readme_hub_banners(dest: Path) -> int:
    """Idempotently refresh 4-language hub banners and version badges/tables to VERSION.

    Leaves custom/sentinel READMEs without matching banner/badge/table patterns untouched,
    and preserves historical benchmark campaign versions (e.g. `v1.0.0`).
    """
    updated = 0
    for fname, replacement in FORK_HUB_BANNERS.items():
        p = dest / fname
        if not p.is_file():
            continue
        raw = p.read_text(encoding="utf-8", errors="surrogateescape")
        new_txt = raw
        if FORK_HUB_BANNER_MARKER in new_txt:
            new_txt, _ = _FORK_HUB_BANNER_RE.subn(lambda _m: replacement, new_txt, count=1)
        new_txt = _FORK_BADGE_VER_URL_RE.sub(rf"\g<1>{VERSION}\g<2>", new_txt)
        new_txt = _FORK_BADGE_VER_ALT_RE.sub(rf"\g<1>{VERSION}\g<2>", new_txt)
        new_txt = _FORK_BADGE_UPSTREAM_URL_RE.sub(rf"\g<1>{VERSION}\g<2>", new_txt)
        new_txt = _FORK_BADGE_UPSTREAM_ALT_RE.sub(rf"\g<1>{VERSION}\g<2>", new_txt)
        new_txt = _FORK_INTRO_UPSTREAM_RE.sub(rf"\g<1>{VERSION}\g<2>", new_txt)
        new_txt = _FORK_TABLE_RELEASE_ROW_RE.sub(
            lambda m: m.group(1) + VERSION + _FORK_INLINE_UPSTREAM_VER_RE.sub(rf"\g<1>{VERSION}\g<2>", m.group(2)),
            new_txt,
        )
        new_txt = _FORK_TABLE_CODECS_VER_RE.sub(rf"\g<1>{VERSION}\g<2>", new_txt)
        if new_txt != raw:
            write_text_lf(p, new_txt)
            updated += 1
    return updated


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
    if spec.slug == "hopperxceed-dense":
        copy_file_maybe_rewrite(
            cx_root / "src" / "arch" / "hopper" / "hopper_kernels.cu",
            dest / "src" / "arch" / "hopper" / "hopper_kernels.cu",
            rewrite_dense_inc=True,
        )
        copied += 1
    elif spec.slug == "blackwellxceed-dense":
        copy_file_maybe_rewrite(
            cx_root / "src" / "arch" / "blackwell" / "bw_tcgen05_sm100.cu",
            dest / "src" / "arch" / "blackwell" / "bw_tcgen05_sm100.cu",
            rewrite_dense_inc=True,
        )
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

    # 7. Copy scripts/ (zero-spill ptxas gate) + render fork-parameterized installers
    for rel_sc in DENSE_SHARED_SCRIPT_FILES:
        sf = cx_root / "scripts" / rel_sc
        if sf.is_file():
            copy_file_maybe_rewrite(sf, dest / "scripts" / rel_sc)
            copied += 1
    write_text_lf(dest / "scripts" / "install.sh", render_fork_install_sh(cx_root, spec))
    write_text_lf(dest / "scripts" / "install.ps1", render_fork_install_ps1(cx_root, spec))
    copied += 2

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
    if spec.slug == "hopperxceed-dense":
        htf = cx_root / "tests" / "hopper_policy_fixture.cpp"
        if htf.is_file():
            copy_file_maybe_rewrite(htf, dest / "tests" / "hopper_policy_fixture.cpp", rewrite_dense_inc=True)
            copied += 1
    elif spec.slug == "blackwellxceed-dense":
        btf = cx_root / "tests" / "blackwell_wave4_policy_fixture.cpp"
        if btf.is_file():
            copy_file_maybe_rewrite(btf, dest / "tests" / "blackwell_wave4_policy_fixture.cpp", rewrite_dense_inc=True)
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

    # 9. Generate standalone CMakeLists.txt, unified CI workflow & Release workflow
    write_text_lf(dest / "CMakeLists.txt", render_dense_cmakelists(spec))
    write_text_lf(dest / ".github" / "workflows" / "ci.yml", render_dense_ci_yml(spec))
    write_text_lf(dest / ".github" / "workflows" / "release.yml", render_fork_release_yml(spec))
    copied += 3
    funding_src = cx_root / ".github" / "FUNDING.yml"
    if funding_src.is_file():
        copy_file_maybe_rewrite(funding_src, dest / ".github" / "FUNDING.yml")
        copied += 1

    # 9b. Idempotently update existing 4-language top hub banners (version + Setup Hub & XceedSimulator links).
    copied += sync_fork_readme_hub_banners(dest)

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

    # Additive-sync shared upstream CLI/ENV docs and 4-language release notes without deleting fork-specific docs.
    src_docs = cx_root / "docs"
    if src_docs.is_dir():
        cli_env_doc = src_docs / "CLI_AND_ENV.md"
        if cli_env_doc.is_file():
            copy_file_maybe_rewrite(cli_env_doc, dest / "docs" / cli_env_doc.name, rewrite_dense_inc=False)
            copied += 1
        for rn_doc in sorted(src_docs.glob("RELEASE_NOTES_v*.md")):
            if rn_doc.is_file():
                copy_file_maybe_rewrite(rn_doc, dest / "docs" / rn_doc.name, rewrite_dense_inc=False)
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

    # Activate the specialized fork profile (`fork/profile.cmake`) with synchronized VERSION
    prof_src = cx_root / "fork" / "profiles" / f"{spec.slug}.cmake"
    if not prof_src.is_file():
        raise FileNotFoundError(f"Missing fork profile: {prof_src}")
    prof_txt = prof_src.read_text(encoding="utf-8")
    prof_txt = re.sub(
        r'(set\s*\(\s*CX_FORK_VERSION\s+")[^"]+("\s*\))',
        rf"\g<1>{VERSION}\g<2>",
        prof_txt,
    )
    write_text_lf(dest / "fork" / "profile.cmake", prof_txt)
    copied += 1

    # Parameterize scripts/install.sh and scripts/install.ps1 for this MoE fork
    write_text_lf(dest / "scripts" / "install.sh", render_fork_install_sh(cx_root, spec))
    write_text_lf(dest / "scripts" / "install.ps1", render_fork_install_ps1(cx_root, spec))
    copied += 2

    # Copy & render upstream CI workflow + fork-specific Release workflow.
    # Use regex over all known MoE slugs so re-exporting from a fork remains idempotent.
    ci_src = cx_root / ".github" / "workflows" / "ci.yml"
    if ci_src.is_file():
        ci_txt = ci_src.read_text(encoding="utf-8")
        ci_txt = re.sub(
            r"\b(share|licenses)/(?:cudaxceed|voltaxceed|turingxceed|amperexceed|adaxceed|hopperxceed|blackwellxceed)\b",
            rf"\1/{spec.slug}",
            ci_txt,
        )
        write_text_lf(dest / ".github" / "workflows" / "ci.yml", ci_txt)
        copied += 1
    write_text_lf(dest / ".github" / "workflows" / "release.yml", render_fork_release_yml(spec))
    copied += 1
    funding_src = cx_root / ".github" / "FUNDING.yml"
    if funding_src.is_file():
        copy_file_maybe_rewrite(funding_src, dest / ".github" / "FUNDING.yml")
        copied += 1

    # Idempotently update existing 4-language top hub banners (version + Setup Hub & XceedSimulator links).
    copied += sync_fork_readme_hub_banners(dest)

    total_files = sum(1 for p in dest.rglob("*") if p.is_file() and ".git" not in p.parts)
    return {"copied": copied, "total_files": total_files}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export specialized Xceed v1.2.4 repos from CUDAXceed SSOT")
    ap.add_argument(
        "--target",
        required=True,
        help="Target slug (voltaxceed, turingxceed, amperexceed, adaxceed, hopperxceed, blackwellxceed, "
        "voltaxceed-dense, turingxceed-dense, amperexceed-dense, adaxceed-dense, hopperxceed-dense, blackwellxceed-dense, "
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
