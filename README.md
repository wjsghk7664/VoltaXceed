# VoltaXceed

<!-- XCEED-HUB-BANNER-V1 -->
> 🚀 **Unified Hub `v1.2.3` is Live:** Built from **[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)** (all 6 NVIDIA architectures `sm_70..sm_121a` + `sm_61`, MoE + Dense + Mixed-GPU). Star & Watch **[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)** · [Interactive Setup Hub](https://wjsghk7664.github.io/CUDAXceed/) · [XceedSimulator](https://karwin7664-xceed-simulator.static.hf.space) · [Discussions](https://github.com/wjsghk7664/CUDAXceed/discussions) · [Sponsor](https://github.com/sponsors/wjsghk7664)


<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v1.1.0-10B981.svg" alt="Version: v1.1.0" />
  <img src="https://img.shields.io/badge/Arch-Volta%20(sm_70)-76B900.svg" alt="Volta sm_70" />
  <img src="https://img.shields.io/badge/Scope-MoE%20%2B%20Dense-0D9488.svg" alt="Scope" />
  <img src="https://img.shields.io/badge/Upstream-CUDAXceed%20v1.1.0-2563EB.svg" alt="Upstream CUDAXceed v1.1.0" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

Specialized derivative repository deterministically exported from upstream **[CUDAXceed v1.1.0](https://github.com/wjsghk7664/CUDAXceed)** (`CX_ARCH_PACKS=volta;portable`, `CX_MODEL_SCOPE=all`).

> [!NOTE]
> **`v1.1.0` + `XQ v2.2` Now Shipped**: Native **`FITQ 2.0`** (`Container v2`, 15 trellis codes, Plain8, Block-128 A8, 8-way AVX2 CPU offload) and **`XQ v2.2`** (`VXQ v2.1`/`ATXQ v2`/`TXQ v1`), **40-GPU Silicon Atlas Waves 1–4**, **Hopper `sm_90a`** 12-fork ecosystem, and community PRs (`#16`, `#17`, `#18`, `#19`, `VoltaXceed#76`) are now live across `CUDAXceed` and all 12 architecture forks.

---

## Key Architecture Highlights

- **Volta `sm_70` Native PTX/SASS Specialization**: `HMMA.884` Tensor Core prefill/decode, DirectRegBook `VTQ 1.0`, zero-spill `ptxas` audit, and 6× V100 NV2/PCIe `Lamport Hier-6` collectives.
- **Complete Frontier MoE/Hybrid + Universal Dense/VLM Suite**: Runs `Hy4.1-flash` (`220B`), `DeepSeek-V4.1-Flash`, `NemoChonk-Flash-422B`, `Qwen4-35B-A3B`, `VX-P6-120B`, and Dense/VLM (`Muse-Glimmer-1.5-30B`, `Gemma 4 12B/31B`) under one `vx` CLI.
- **3-Tier `VRAM ↔ RAM ↔ NVMe` & Lossless Speculative Decoding**: Zero-swap multi-GPU offload, `DFly2.1` / `DSpark` / `DFlash-2` / `Native MTP`, and OpenAI / Anthropic / Responses / Ollama HTTP serving.

---

## Repository Profile

| Property | Value |
| :--- | :--- |
| **Release Version** | **`v1.1.0`** (synced from `CUDAXceed` main incl. `FITQ 2.0`, `XQ v2.2` & PR #18/#19) |
| **Target Architecture** | **Volta (`sm_70`)** — Tesla V100 SXM2/PCIe (16GB / 32GB), Titan V |
| **Model Scope** | **Full MoE/Hybrid + Universal Dense/VLM** (`Hy4.1-flash`, `Qwen4`, `Mistral 5`, `Gemma 4`, `DeepSeek-V4.1`, `Muse-Glimmer`, `Llama 3.3`, `Qwen 3`) |
| **CMake Axes** | `CX_ARCH_PACKS=volta;portable` · `CX_MODEL_SCOPE=all` |
| **Emitted Binaries** | `vx`, `vx-serve`, `vx-prefill`, `vx-spec`, `vx-tier` |
| **CUDA Toolkit** | CUDA 12.8 / 12.9 |
| **Companion Sibling Fork** | **VoltaXceed-Dense** |
| **Quantization Codecs (`v1.1.0`)** | VTQ 1.0 (`HMMA.884` DirectRegBook), FITQ 1.0 / FITQ-128, 30+ GGUF + **`FITQ 2.0`**, **`XQ v2.2`** |

---

## Quick Start

### 1. Build & Test

```bash
# CUDA build (sm_70 profile pre-activated via fork/profile.cmake, -Werror)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-cuda -j

# Host-only unit tests (30/30 CTests, no GPU required)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

### 2. Run & Serve

```bash
# Verify compiled Architecture x Model matrix & GPU kernel self-checks (0 failures expected)
./build-cuda/vx arch-matrix --live
./build-cuda/vx gpu-kcheck --synthetic
./build-cuda/vx dense kcheck

# Probe GPUs & inspect VRAM/offload plan
./build-cuda/vx probe
./build-cuda/vx plan /path/to/model-00001.gguf --notice

# OpenAI / Anthropic / Responses / Ollama HTTP server (lossless default + DFlash2)
VX_DFLASH2_MODEL=./models/drafter_dflash2 \
  ./build-cuda/vx serve /path/to/model-00001.gguf --stages auto --lang-guard auto --host 127.0.0.1 --port 8080

# TTFT-separated pure prefill benchmark (opt-in hi-throughput prefill kernels)
./build-cuda/vx-prefill prefill /path/to/model-00001.gguf \
  --prompts benchmarks/prompts/qwen38_flash_next/en_16k.tok \
  --kv f16 --context 16384 --opt-in pf_hi,pf_far --bench 4

# Optional: explicit kernel opt-in/disable examples
./build-cuda/vx serve /path/to/model-00001.gguf --opt-in hobbit --disable */dense2 --port 8080
```

---

## Verified Physical Benchmarks (`v1.0.0`)

All figures below are verified verbatim on full-TDP physical **Volta (`sm_70`)** hardware from the frozen `CUDAXceed v1.0.0` campaign using TensorFold `sparkDash` (EN) + `sparkDash-KO` (KO), TTFT-separated `vx-prefill`, Best-of-3 excluding warmup (`--reps 4`), and strict lossless verification (`--no-relax`).

### Volta (`sm_70`) — 1x Tesla V100 (SXM2 16GB 300W / PCIe 32GB 250W)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Muse-Glimmer-1.5-30B`** | VTQ T3.5 (~3.5 bpw, V100-SXM2-16GB 300W) | — | mean `41.89` / max `42.50` (10p) | DFlash2 (Lossless): mean `192.72` / max `322.72`, E[τ] mean 9.69 / max 15.94 | — | RAW `25.33→41.89` (1.65×); Spec `146.80→192.72` (1.31×) |
| **`Muse-Glimmer-1.5-30B`** | VTQ T4 (4.0 bpw, V100-PCIE-32GB 250W, int8 KV) | 4K: `1,351.4` / 16K: `1,265.4` / 32K: `1,100.1` | EN Struct `36.26` | DFlash2 (Lossless): mean `180.38` / max `339.94`, E[τ] mean 9.25 / max 15.94 | C=4 `186.32 → 330.51`; C=16 agg `420.29` / pure `544.76` | — |
| **`VX-P6-120B (MoE)`** | VTQ 3.4 bpw (V100-PCIE-32GB 250W, f16 KV) | 4K: `898.8` / 16K: `857.5` / 32K: `840.0` | EN Struct `35.70` / EN Code `40.52` | DFlash2 (Lossless): mean `56.84` / max `77.02`, E[τ] mean 6.32 / max 11.09 | — | C1 P0 hang fixed |
| **`Qwen4-35B-A3B`** | FITQ 4.2 bpw (V100-PCIE-32GB 250W) | 4K: `3,937.8` | — | — | C=1 `328.80` · C=16 steady `809.59` / overlap `891.61` | — |

### Volta (`sm_70`) — 6x Tesla V100 SXM2 16GB (96 GiB HBM2, NV2 4-GPU + 2 PCIe, Dual EPYC 7452 1 TiB RAM)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`DeepSeek-V4.1-Flash-1214`** | VTQ-T3 + Engram-FP8 + DSpark (Zero-Swap Offload) | 4K: `855.2` / 16K: `1,100.3` / 32K: `1,141.1` | mean `47.65` / max `73.21` (10p) | DSpark (Lossless): mean `109.66` / max `148.10`, E[τ] mean 5.70 / max 6.83 | — | 4K PF `749.5→855.2` (1.14×); Spec `97.66→109.66` (1.12×) |
| **`NemoChonk-Flash-422B-Pruned`** | VTQ-mixed + Native MTP (Zero-Swap Offload) | 4K: `1,393.9` / 16K: `1,391.9` / 32K: `1,396.4` | mean `53.25` / max `66.74` (10p) | Native MTP (Lossless): mean `64.89` / max `121.85`, E[τ] mean 2.95 / max 3.96 | — | 4K PF `390.1→1,393.9` (3.57×); RAW `29.85→53.25` (1.78×); Spec `45.04→64.89` (1.44×) |
| **`Hy4.1-flash (220B MoE)`** | VTQ 3.1 bpw (100% HBM2 Experts + 0-VRAM Engram RAM) | 4K: `1,741.8` / 8K: `1,656.2` / 16K: `1,585.3` / 32K: `1,488.6` | mean `85.47` / max `87.55` (10p) | DFly2.1 (Lossless): mean `130.46` / max `180.91`, E[τ] mean 3.51 / max 5.77 | — | 4K PF `111.1→1,741.8` (15.68×); RAW `14.88→85.47` (5.74×); Spec `19.66→130.46` (6.64×); `CUPTI dropped=0` |

### `Hy4.1-flash` (`220B MoE`): Multi-Rig Scaling (Volta & Ampere)

| Configuration & Hardware | 8K Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless DFly2.1 Spec (`mean / max tok/s`) |
| :--- | ---: | ---: | ---: |
| CUDAXceed v1.0.0 (6x V100 SXM2 16GB sm_70, 2017 Volta) | **`1,656.2`** | **`85.47`** | `130.46` / **`180.91`** (E[τ]=3.51) |
| CUDAXceed v1.0.0 (1x A100 SXM4 80GB sm_80) | **`2,400.7`** | **`75.80`** | `101.05` / **`157.11`** |
| CUDAXceed v1.0.0 (2x A100 SXM4 80GB NV12 sm_80) | **`3,889.5`** | **`94.59`** | `137.55` / **`217.53`** |

---

## Verification & Release Gate Summary

| Verification Gate | Verified Result |
| :--- | :--- |
| **Upstream 6-Arch Linux CUDA 12.9 (`-DVX_WERROR=ON`)** | **247/247 targets**, 0 errors, 0 warnings, **30/30 CTest**, `119,938` kernels (`0` >64 KiB static SMEM) |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9** | **236/236 targets**, 0 errors, 0 warnings, **30/30 CTest** |
| **3-Lane Real-World E2E QA (`0 failed`)** | **178/178 passed**: Lane A Mock (`39/39`), Lane B Live V100 (`48/48` + `44/44`), Lane C Live Win11 RTX 3060 WDDM (`47/47`) |
| **Codex PR Review Gate v2.1 (`gpt-6.3-astra`)** | 3 bounded rounds + final 5 P1 closures & Self-Audit → **`P0=0 / P1=0`** |
| **License & Attribution** | **MIT License** ([LICENSE](LICENSE)) + [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) + banned-license scan **0 hits** |

---

<!-- XCEED_HF_MODELS_START -->
## Pre-Quantized Hugging Face Models (`karwin7664`)

**VoltaXceed** supports **144** compatible Hugging Face checkpoints under [**`karwin7664`**](https://huggingface.co/karwin7664) (**144** live + **0** uploading; **96** primary targets for this architecture, derived from `src/arch/execution_tier.h`). In-progress uploads are listed in backticks without links until publication completes.

| Model Family | Checkpoints | Execution Tier | Primary / Recommended & Compatible Checkpoints (`karwin7664`) |
| :--- | :--- | :--- | :--- |
| [**NemoChonk-Flash-422B**](docs/MODELS.md#1-nemochonk-flash-422b) | **6** (`6` live) | ⭐ Native Specialized | **Standard**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Pruned-FITQ)** · ⭐ **[VX-VTQ mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-VTQ-mixed-160g)** · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Pruned-MXFP4)<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Uncensored-Pruned-FITQ)** · ⭐ **[VX-VTQ mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-Uncensored-VTQ-mixed-160g)** · [BX-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Uncensored-Pruned-MXFP4) |
| [**Hy4.1-flash (220B)**](docs/MODELS.md#2-hy41-flash-220b) | **8** (`8` live) | ⭐ Native Specialized | **Shared / Engram**: ⭐ **[Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-Shared)** · ⭐ **[Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Shared)**<br>**Standard**: ⭐ **[VTQ 3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-3.1bpw)** · ⭐ **[VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-4.2bpw)** · ⭐ **[VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-5.1bpw)**<br>**Uncensored**: ⭐ **[VTQ 3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-3.1bpw)** · ⭐ **[VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-4.2bpw)** · ⭐ **[VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-5.1bpw)** |
| [**DeepSeek-V4.1-Flash-1214**](docs/MODELS.md#3-deepseek-v41-flash-1214) | **8** (`8` live) | ⭐ Native Specialized | **Shared / Engram**: ⭐ **[Engram-FITQ 4.0bpw](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw)** · ⭐ **[VX-Shared](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Shared)**<br>**Standard**: ⭐ **[FITQ 2.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4)** · ⭐ **[FITQ 2.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.5bpw-tp4)** · ⭐ **[FITQ 3.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4)** · ⭐ **[FITQ 3.25bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.25bpw-tp4)** · ⭐ **[FITQ 3.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4)**<br>**Uncensored**: ⭐ **[VX-VTQ-T3](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3)** |
| [**NemoChonk-Nano-95B**](docs/MODELS.md#4-nemochonk-nano-95b) | **18** (`18` live) | ⭐ Native Specialized | **Standard**: ⭐ **[FITQ 2.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-2.0bpw)** · ⭐ **[FITQ 3.25bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.25bpw)** · ⭐ **[FITQ 4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw)** · ⭐ **[VTQ 2.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-2.2bpw)** · ⭐ **[VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-4.2bpw)** · *(+5 more in full catalog)*<br>**Uncensored**: ⭐ **[FITQ 2.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-2.0bpw)** · ⭐ **[FITQ 3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-3.0bpw)** · ⭐ **[FITQ 4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-4.0bpw)** · ⭐ **[VTQ 2.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-2.2bpw)** · ⭐ **[VTQ 4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-4.2bpw)** · *(+3 more in full catalog)* |
| [**Qwen3.8-Flash-Next (125.7B / VX-P6)**](docs/MODELS.md#5-qwen38-flash-next-1257b--vx-p6) | **29** (`29` live) | ⭐ Native Specialized | **Standard**: ⭐ **[FITQ 3.25bpw-tp2](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2)** · ⭐ **[NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-NL3-CNY256)** · ⭐ **[NL3-XXS](https://huggingface.co/karwin7664/VX-P6-NL3-XXS)**<br>**Uncensored**: ⭐ **[FITQ 3.25bpw](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-3.25bpw)** · ⭐ **[FITQ 80G-256k](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-80G-256k-bf16kv)** · ⭐ **[FITQ 2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.2bpw)** · ⭐ **[FITQ 3.7bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.7bpw)** · ⭐ **[FITQ 5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-5.1bpw)** · *(+18 more in full catalog)*<br>**Drafters**: ⭐ **[DFlash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3)** · ⭐ **[DMTP-B8](https://huggingface.co/karwin7664/vx-p6-ko-dmtp)** · ⭐ **[DMTP-B16](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16)** |
| [**Qwen4-35B-A3B**](docs/MODELS.md#6-qwen4-35b-a3b) | **30** (`30` live) | ⭐ Native Specialized | **Standard**: ⭐ **[FITQ2 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-FITQ2-4.5bpw)** · ⭐ **[FITQ2 5.0bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-FITQ2-5.0bpw)** · ⭐ **[FITQ-128 2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw)** · ⭐ **[FITQ-128 3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.7bpw)** · ⭐ **[FITQ-128 5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw)** · *(+12 more in full catalog)*<br>**Uncensored**: ⭐ **[FITQ 3.0bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ-3.0bpw)** · ⭐ **[FITQ 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ-4.5bpw)** · ⭐ **[FITQ2 2.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-2.75bpw)** · ⭐ **[FITQ2 3.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-3.75bpw)** · ⭐ **[FITQ2 4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-4.5bpw)** · *(+4 more in full catalog)*<br>**Drafters**: ⭐ **[DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16)** · ⭐ **[DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16)** · ⭐ **[DMTP-v3](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v3)** · ⭐ **[DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4)** |
| [**Gemma-4-26B-A4B (MoE)**](docs/MODELS.md#7-gemma-4-26b-a4b-moe) | **5** (`5` live) | ⭐ Native Specialized | **Standard**: [FITQ 3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-FITQ-3.25bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-FITQ-4.5bpw)<br>**Uncensored**: [FITQ 3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-3.25bpw) · [Heretic FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw) · [FITQ 4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw) |
| [**Universal Dense & VLM**](docs/MODELS.md#8-universal-dense--vlm) | **40** (`40` live) | ⭐ Native Specialized | **Standard**: [Muse-30B (FITQ2 16G-32k)](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-16G-32k) · [Gemma-4-31B (VX-VTQ)](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ) · [MeroMero-31B (v2 FITQ 4.5bpw-tp2)](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-4.5bpw-tp2) · [Gemma-4-12B (VX-VTQ)](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ) · [Llama-3.3-70B (VX-VTQ)](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ) · [Qwen3-32B (VX-VTQ)](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ)<br>**Uncensored**: [Muse-30B (FITQ2 16G-32k)](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-16G-32k) · [Gemma-4-31B (VX-VTQ)](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ) · [Gemma-4-12B (VX-VTQ)](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ) · [Llama-3.3-70B (VX-VTQ)](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ) · [Qwen3-32B (VX-VTQ)](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ) |

- **Full 160-Checkpoint 4-Language Catalog (Local)**: **[docs/MODELS.md](docs/MODELS.md)** · **[한국어](docs/MODELS.ko.md)** · **[简体中文](docs/MODELS.zh-CN.md)** · **[日本語](docs/MODELS.ja.md)**
- **Upstream Catalog & Quantizers**: [**CUDAXceed `docs/MODELS.md`**](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.md) · [**fitq (FITQ 2.0)**](https://github.com/Morrowmake/fitq) · [**VTQ**](https://github.com/wjsghk7664/VTQ) · [**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) · [**fitq-engram-assembler**](https://github.com/wjsghk7664/fitq-engram-assembler) · `vx pull --list`
<!-- XCEED_HF_MODELS_END -->

---

## License

**MIT License** — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
