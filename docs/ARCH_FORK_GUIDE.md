# VoltaXceed (`sm_70`) Optimization Pack & Extension Guide

**VoltaXceed** is a dedicated **NVIDIA Volta (`sm_70`)** inference engine for **`qwen4exp`-family MoE models** (**Qwen3.8-Flash-Next** and **Qwen4-35B-A3B**).

Supported GPUs include **Tesla V100-SXM2 (16/32 GB)**, **Tesla V100-PCIe (16/32 GB)**, and **Titan V (12 GB)** on **Linux `x86_64` (`AVX2`) + CUDA 12.8 / 12.9**.

To keep the engine modular and easy to audit, Volta-specific micro-architecture hooks are isolated cleanly under `src/arch/volta/` and `profiles/volta/`.

Shared GGUF loading, 3-tier memory planning, speculative decoding, and HTTP serving live in the core directories:

```text
VoltaXceed (sm_70 · cmake/fork_default.cmake -> CX_ARCH_PACK=volta, CX_CUDA_ARCH=70-real)
 ├── src/arch/volta/
 │    ├── arch_pack.cmake        — Volta pack sources & sm_70 build wiring
 │    ├── hc_tc_volta.cuh        — mma.sync.aligned.m8n8k4 FP16 Tensor Core HC / dense GEMV
 │    ├── l1x_tc2_volta.cuh      — Volta multi-row L1X decode TC2 kernels
 │    ├── arch_decode_hooks.cuh  — Volta decode HC-TC / router / L1X kernel hooks
 │    ├── arch_tc2_table.cuh     — Static per-shape Volta decode TC2 winner table
 │    ├── arch_pf_gemm_hook.cuh  — Volta T64 shared-unpack MoE prefill
 │    │                            (VTQ, FITQ, IQ2..IQ4, Q2_0/Q5_0/Q6_K/Q8_0, MXFP4/NVFP4, BF16/F16, NL3/NL4)
 │    └── arch_registry_hook.cpp — Volta arch-pack identity (pack_name() -> "volta") & registry extension hook
 ├── src/kern/vtq_direct.cuh     — Volta 8x128 Quadpair Direct-HMMA.884 register-codebook VTQ_T2..T5 MoE kernels
 └── profiles/volta/
      └── README.md              — Volta hardware profile & supported multi-GPU topology catalog
```

## Engineering Rules for Volta Kernel Changes

1. **Keep Volta-specific SASS/PTX tuning inside `src/arch/volta/`**:
   - Place all `mma.sync.aligned.m8n8k4` FP16 Tensor Core sequences, `T64` shared-memory unpack prefill paths, and static `V100` shape tables in `src/arch/volta/`.
   - Keeps core schedulers and 3-tier planners clean and testable without GPUs (`-DVX_CUDA=OFF`).
2. **Respect Volta Hardware Ceilings**:
   - **Compute capability `sm_70`**: `80` SMs on V100, `48 KB` default / `96 KB` configurable shared memory per SM, and `256 KB` register file per SM (`64K` 32-bit registers).
   - **Tensor Core ISA**: Native FP16 `mma.m8n8k4` Tensor Cores only — no `cp.async`, and no native INT8/BF16/FP4 Tensor Core MMA instructions.
   - **Shared memory budget**: Keep `DN4` / `T64` / `pf_gdn_gch6` static shared memory strictly `< 48 KB` (or explicitly opt into `cudaFuncAttributeMaxDynamicSharedMemorySize`).
   - **Zero-warning gate**: Check `ptxas` for zero register spills, `nvcc` for zero warnings, and verify clean C++ builds under `-DVX_WERROR=ON`.
3. **Every kernel or planner change MUST pass the verification gate**:

```bash
# 1. Clean Volta sm_70 build with warnings-as-errors + unit tests + policy simulator
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-volta -j
ctest --test-dir build-volta --output-on-failure
./build-volta/vx sim

# 2. Live V100 kernel numerical check against CPU FP32/FP64 references
./build-volta/vx gpu-kcheck /path/to/model.gguf --device 0 --rows 64
```

## Build Commands

```bash
# Default VoltaXceed release build (auto-configures CX_ARCH_PACK=volta, sm_70 SASS)
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-volta -j

# Minimal Volta build without DFlash2 plugin
cmake -S . -B build-volta-min -G Ninja -DCMAKE_BUILD_TYPE=Release -DCX_ENABLE_DFLASH2=OFF
cmake --build build-volta-min -j

# Host-only build for CTest / vx sim / vx inspect / vx plan --cards (no CUDA required)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```
