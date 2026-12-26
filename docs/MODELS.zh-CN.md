# CUDAXceed — 预量化 Hugging Face 模型目录（`karwin7664`）

<p align="center">
  <a href="MODELS.md">English</a> &nbsp;|&nbsp; <a href="MODELS.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="MODELS.ja.md">日本語</a>
</p>

托管于 Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664) 的全部 **147** 个预量化检查点完整目录（**147** 个已上线 + **0** 个上传中），直接依据 [`src/arch/execution_tier.h`](../src/arch/execution_tier.h) 映射至 [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) 与全部 **10** 个架构特化分支仓库。

> [!NOTE]
> **量化格式范围（`v1.0.0` → `v1.1`）**：下表所有已上线检查点均采用经过验证的 `v1.0.0` 格式（`VTQ 1.0`、`FITQ 1.0`、`FITQ-128`、`NVFP4`、`MXFP4`、`NL3`/`NL4`、`Q8_0` 与标准 GGUF）。专用 **`FITQ 2.0`** 支持已排期在即将发布的 **`v1.1`** 版本中提供。

---

## 按模型家族汇总

| # | 模型家族 | 范围 | 检查点数 | 量化格式 |
| ---: | :--- | :--- | :--- | :--- |
| 1 | [**NemoChonk-Flash-422B**](#1-nemochonk-flash-422b) | `MoE` | **6** (`6` 已上线) | `VTQ 1.0`, `FITQ 1.0`, `MXFP4` |
| 2 | [**Hy4.1-flash (220B)**](#2-hy41-flash-220b) | `MoE` | **8** (`8` 已上线) | `Shared`, `VTQ 1.0` |
| 3 | [**DeepSeek-V4.1-Flash-1214**](#3-deepseek-v41-flash-1214) | `MoE` | **8** (`8` 已上线) | `Shared`, `VTQ 1.0`, `FITQ 1.0`, `Engram` |
| 4 | [**NemoChonk-Nano-95B**](#4-nemochonk-nano-95b) | `MoE` | **18** (`18` 已上线) | `VTQ 1.0`, `FITQ 1.0`, `MXFP4` |
| 5 | [**Qwen3.8-Flash-Next (125.7B / VX-P6)**](#5-qwen38-flash-next-1257b--vx-p6) | `MoE` | **29** (`29` 已上线) | `VTQ`, `FITQ`, `NL3/NL4`, `Q8_0`, `GGML`, `Drafters` |
| 6 | [**Qwen4-35B-A3B**](#6-qwen4-35b-a3b) | `MoE` | **25** (`25` 已上线) | `VTQ`, `FITQ`, `Q8_0`, `DFlash2/DMTP` |
| 7 | [**Gemma-4-26B-A4B (MoE)**](#7-gemma-4-26b-a4b-moe) | `MoE` | **5** (`5` 已上线) | `FITQ 1.0` |
| 8 | [**通用 Dense 与 VLM**](#8-universal-dense--vlm) | `Dense/VLM` | **48** (`48` 已上线) | `VTQ 1.0`, `FITQ 1.0`, `NVFP4`, `NVFP4+VTQ` |
| — | **总计** | `MoE + Dense` | **147** (`147` 已上线) | `VTQ 1.0`, `FITQ 1.0`, `FITQ-128`, `NVFP4`, `MXFP4`, `GGUF` |

---

## 引擎兼容性矩阵（`src/arch/execution_tier.h`）

| 仓库 | 目标 GPU 架构 | 范围 | 兼容检查点 | 主力检查点 |
| :--- | :--- | :--- | :--- | ---: |
| [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) | All NVIDIA GPUs (Volta..Blackwell + Pascal) (`sm_61..sm_121a`) | `MoE + Dense` | **147** (`147` 已上线) | `147` |
| [**VoltaXceed**](https://github.com/wjsghk7664/VoltaXceed) | Volta (V100 / Titan V) (`sm_70`) | `MoE + Dense` | **131** (`131` 已上线) | `91` |
| [**TuringXceed**](https://github.com/wjsghk7664/TuringXceed) | Turing (Quadro RTX 6000/8000 / 2080 Ti / T4) (`sm_75`) | `MoE + Dense` | **131** (`131` 已上线) | `52` |
| [**AmpereXceed**](https://github.com/wjsghk7664/AmpereXceed) | Ampere (A100 / CMP 170HX / RTX 30) (`sm_80/86`) | `MoE + Dense` | **131** (`131` 已上线) | `58` |
| [**AdaXceed**](https://github.com/wjsghk7664/AdaXceed) | Ada Lovelace (RTX 40 / L40S / RTX 6000 Ada) (`sm_89`) | `MoE + Dense` | **147** (`147` 已上线) | `22` |
| [**BlackwellXceed**](https://github.com/wjsghk7664/BlackwellXceed) | Blackwell (B200 / RTX PRO 6000 / RTX 50 / DGX Spark) (`sm_100a/120a/121a`) | `MoE + Dense` | **147** (`147` 已上线) | `20` |
| [**VoltaXceed-Dense**](https://github.com/wjsghk7664/VoltaXceed-Dense) | Volta (V100 / Titan V) (`sm_70`) | `Dense/VLM` | **32** (`32` 已上线) | `32` |
| [**TuringXceed-Dense**](https://github.com/wjsghk7664/TuringXceed-Dense) | Turing (Quadro RTX 6000/8000 / 2080 Ti / T4) (`sm_75`) | `Dense/VLM` | **32** (`32` 已上线) | `0` |
| [**AmpereXceed-Dense**](https://github.com/wjsghk7664/AmpereXceed-Dense) | Ampere (A100 / CMP 170HX / RTX 30) (`sm_80/86`) | `Dense/VLM` | **32** (`32` 已上线) | `20` |
| [**AdaXceed-Dense**](https://github.com/wjsghk7664/AdaXceed-Dense) | Ada Lovelace (RTX 40 / L40S / RTX 6000 Ada) (`sm_89`) | `Dense/VLM` | **48** (`48` 已上线) | `2` |
| [**BlackwellXceed-Dense**](https://github.com/wjsghk7664/BlackwellXceed-Dense) | Blackwell (RTX PRO 6000 / RTX 50 / DGX Spark) (`sm_120a/121a`) | `Dense/VLM` | **48** (`48` 已上线) | `14` |

- **配套量化工具链**: [**VTQ**](https://github.com/wjsghk7664/VTQ) (Calibration-free VTQ 1.0 GGUF v3 vector/lattice quantizer) · [**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) (FITQ 1.0 / FITQ-128 trellis quantizer & verifier) · [**fitq-engram-assembler**](https://github.com/wjsghk7664/fitq-engram-assembler) (Zero-dependency DeepSeek-V4.1 FITQ Engram table assembler)

---

<a id="1-nemochonk-flash-422b"></a>
## 1. NemoChonk-Flash-422B

Mistral 5 Latent MoE（`mistral5`，422B 剪枝 / 可变 `ffn_exp_ff` —— Standard 与 Uncensored，覆盖 `VTQ`、`FITQ`、`MXFP4`） — **6** (`6` 已上线).

| Hugging Face 仓库（`karwin7664`） | 变体 | 格式 | 大小 (GiB) | 主力与兼容 Xceed 引擎 |
| :--- | :--- | :--- | ---: | :--- |
| [AX-NemoChonk-Flash-422B-Pruned-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Pruned-FITQ) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `139.95 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [BX-NemoChonk-Flash-422B-Pruned-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Pruned-MXFP4) | 标准版 (Standard) | `MXFP4 MoE + Q8_0 Dense (GGUF)` | `193.24 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed` · ✅ `AdaXceed`, `AmpereXceed`, `TuringXceed`, `VoltaXceed` |
| [VX-NemoChonk-Flash-422B-VTQ-mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-VTQ-mixed-160g) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `140.69 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [AX-NemoChonk-Flash-422B-Uncensored-Pruned-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Uncensored-Pruned-FITQ) | Uncensored | `FITQ 1.0 (.fitq)` | `160.36 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [BX-NemoChonk-Flash-422B-Uncensored-Pruned-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Uncensored-Pruned-MXFP4) | Uncensored | `MXFP4 MoE + Q8_0 Dense (GGUF)` | `193.24 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed` · ✅ `AdaXceed`, `AmpereXceed`, `TuringXceed`, `VoltaXceed` |
| [VX-NemoChonk-Flash-422B-Uncensored-VTQ-mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-Uncensored-VTQ-mixed-160g) | Uncensored | `VTQ 1.0 (GGUF)` | `154.26 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |

---

<a id="2-hy41-flash-220b"></a>
## 2. Hy4.1-flash (220B)

混合门控 MLA + LatentMoE + 零显存 RAM Engram（`hy4`，220B —— Standard 与 Abliterated `Shared` + `VTQ`） — **8** (`8` 已上线).

| Hugging Face 仓库（`karwin7664`） | 变体 | 格式 | 大小 (GiB) | 主力与兼容 Xceed 引擎 |
| :--- | :--- | :--- | ---: | :--- |
| [VX-Hy4.1-flash-Abliterated-Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-Shared) | 共享旁路 | `Shared Sidecars (GGUF)` | `64.52 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Shared) | 共享旁路 | `Shared Sidecars (GGUF)` | `64.52 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-VTQ-3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-3.1bpw) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `61.84 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-4.2bpw) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `79.14 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-5.1bpw) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `96.44 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-Abliterated-VTQ-3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-3.1bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `61.84 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-Abliterated-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-4.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `79.14 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-Abliterated-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-5.1bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `96.44 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |

---

<a id="3-deepseek-v41-flash-1214"></a>
## 3. DeepSeek-V4.1-Flash-1214

CED MoE + Engram + DSpark（`ds41` —— `Shared`、`VTQ`、`FITQ 1.0` 与 `Engram-FITQ` 旁路表） — **8** (`8` 已上线).

| Hugging Face 仓库（`karwin7664`） | 变体 | 格式 | 大小 (GiB) | 主力与兼容 Xceed 引擎 |
| :--- | :--- | :--- | ---: | :--- |
| [DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw) | 共享旁路 | `FITQ 1.0 Engram Sidecar (.fitq)` | `92.99 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [VX-DeepSeek-V4.1-Flash-1214-Shared](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Shared) | 共享旁路 | `Shared Sidecars (GGUF)` | `189.74 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `AmpereXceed`, `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `185.02 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-2.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.5bpw-tp4) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `216.45 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `248.62 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-3.25bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.25bpw-tp4) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `264.70 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `284.48 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3) | Uncensored | `VTQ 1.0 (GGUF)` | `212.97 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `AmpereXceed`, `AdaXceed`, `BlackwellXceed`, `TuringXceed` |

---

<a id="4-nemochonk-nano-95b"></a>
## 4. NemoChonk-Nano-95B

Mistral 5 Latent MoE（`mistral5`，95B / 7B 激活 —— Preview 与 Uncensored，覆盖 `VTQ`、`FITQ`、`MXFP4`） — **18** (`18` 已上线).

| Hugging Face 仓库（`karwin7664`） | 变体 | 格式 | 大小 (GiB) | 主力与兼容 Xceed 引擎 |
| :--- | :--- | :--- | ---: | :--- |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-2.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-2.0bpw) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `25.27 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-2.25bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-2.25bpw) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `27.87 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.0bpw) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `36.02 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-3.25bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.25bpw) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `38.74 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-3.5bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.5bpw) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `41.46 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `47.02 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-2.2bpw) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `31.45 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-3.4bpw) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `45.04 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-4.2bpw) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `53.20 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-5.1bpw) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `64.07 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Uncensored-FITQ-2.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-2.0bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `25.27 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Uncensored-FITQ-3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-3.0bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `36.02 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Uncensored-FITQ-4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-4.0bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `47.02 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [BX-NemoChonk-Nano-95B-Uncensored-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Nano-95B-Uncensored-MXFP4) | Uncensored | `MXFP4 MoE + Q8_0 Dense (GGUF)` | `54.56 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed` · ✅ `AdaXceed`, `AmpereXceed`, `TuringXceed`, `VoltaXceed` |
| [VX-NemoChonk-Nano-95B-Uncensored-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-2.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `31.45 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-Uncensored-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-3.4bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `45.04 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-Uncensored-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-4.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `53.20 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-Uncensored-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-5.1bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `64.07 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |

---

<a id="5-qwen38-flash-next-1257b--vx-p6"></a>
## 5. Qwen3.8-Flash-Next (125.7B / VX-P6)

混合 GDN+QSA MoE（`qwen4exp`，125.7B —— `VTQ`、`FITQ-128`、`FITQ 1.0`、`NL3/NL4`、`Q8_0`、标准 GGML 与 `DFlash2`/`DMTP` 草稿模型） — **29** (`29` 已上线).

| Hugging Face 仓库（`karwin7664`） | 变体 | 格式 | 大小 (GiB) | 主力与兼容 Xceed 引擎 |
| :--- | :--- | :--- | ---: | :--- |
| [Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `99.45 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-NL3-CNY256) | 标准版 (Standard) | `NL3 Custom (GGUF)` | `80.29 GiB` | ⭐ `CUDAXceed` + 全部 5 个 MoE 分支 |
| [VX-P6-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-NL3-XXS) | 标准版 (Standard) | `NL3 Custom (GGUF)` | `71.90 GiB` | ⭐ `CUDAXceed` + 全部 5 个 MoE 分支 |
| [Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-3.25bpw](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-3.25bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `99.45 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-80G-256k-bf16kv](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-80G-256k-bf16kv) | Uncensored | `FITQ 1.0 (.fitq)` | `116.98 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.2bpw) | Uncensored | `FITQ-128 (GGUF)` | `63.45 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-2.8bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.8bpw) | Uncensored | `FITQ-128 (GGUF)` | `72.83 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) | Uncensored | `FITQ-128 (GGUF)` | `79.86 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-3.7bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.7bpw) | Uncensored | `FITQ-128 (GGUF)` | `84.54 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.2bpw) | Uncensored | `FITQ-128 (GGUF)` | `91.58 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.5bpw) | Uncensored | `FITQ-128 (GGUF)` | `96.26 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-5.1bpw) | Uncensored | `FITQ-128 (GGUF)` | `105.64 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-T4-IQ4XS-IQ4NL](https://huggingface.co/karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL) | Uncensored | `Mixed K/IQ Tier (GGUF)` | `94.37 GiB` | ⭐ `CUDAXceed` + 全部 5 个 MoE 分支 |
| [VX-P6-Uncensored-T5-Q5K-Q51](https://huggingface.co/karwin7664/VX-P6-Uncensored-T5-Q5K-Q51) | Uncensored | `Mixed K/IQ Tier (GGUF)` | `113.12 GiB` | ⭐ `CUDAXceed` + 全部 5 个 MoE 分支 |
| [VX-P6-Uncensored-T6-Q6K-Q80](https://huggingface.co/karwin7664/VX-P6-Uncensored-T6-Q6K-Q80) | Uncensored | `Mixed K/IQ Tier (GGUF)` | `134.94 GiB` | ⭐ `CUDAXceed` + 全部 5 个 MoE 分支 |
| [VX-P6-Uncensored-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256) | Uncensored | `NL3 Custom (GGUF)` | `80.29 GiB` | ⭐ `CUDAXceed` + 全部 5 个 MoE 分支 |
| [VX-P6-Uncensored-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS) | Uncensored | `NL3 Custom (GGUF)` | `71.90 GiB` | ⭐ `CUDAXceed` + 全部 5 个 MoE 分支 |
| [VX-P6-Uncensored-NL4](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL4) | Uncensored | `NL4 Custom (GGUF)` | `94.96 GiB` | ⭐ `CUDAXceed` + 全部 5 个 MoE 分支 |
| [VX-P6-Uncensored-Q8_0](https://huggingface.co/karwin7664/VX-P6-Uncensored-Q8_0) | Uncensored | `Q8_0 (GGUF)` | `153.10 GiB` | ⭐ `CUDAXceed` + 全部 5 个 MoE 分支 |
| [VX-P6-Uncensored-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `63.45 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-2.8bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.8bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `72.83 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `79.86 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-3.7bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.7bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `84.54 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `91.58 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-4.5bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.5bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `96.26 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-5.1bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `105.64 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [vx-p6-ko-dflash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3) | 草稿模型 | `Speculative Drafter (DFlash2)` | `1.12 GiB` | ⭐ `CUDAXceed` + 全部 5 个 MoE 分支 |
| [vx-p6-ko-dmtp](https://huggingface.co/karwin7664/vx-p6-ko-dmtp) | 草稿模型 | `Speculative Drafter (DMTP)` | `1.15 GiB` | ⭐ `CUDAXceed` + 全部 5 个 MoE 分支 |
| [vx-p6-ko-dmtp-b16](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16) | 草稿模型 | `Speculative Drafter (DMTP)` | `1.15 GiB` | ⭐ `CUDAXceed` + 全部 5 个 MoE 分支 |

---

<a id="6-qwen4-35b-a3b"></a>
## 6. Qwen4-35B-A3B

MoE（`qwen4exp`，35B / 3B 激活 —— KO 与 Uncensored，覆盖 `VTQ`、`FITQ-128`、`FITQ 1.0`、`Q8_0` 及 `DFlash2`/`DMTP` 草稿模型） — **25** (`25` 已上线).

| Hugging Face 仓库（`karwin7664`） | 变体 | 格式 | 大小 (GiB) | 主力与兼容 Xceed 引擎 |
| :--- | :--- | :--- | ---: | :--- |
| [VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw) | 标准版 (Standard) | `FITQ-128 (GGUF)` | `22.34 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.8bpw) | 标准版 (Standard) | `FITQ-128 (GGUF)` | `24.84 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw) | 标准版 (Standard) | `FITQ-128 (GGUF)` | `26.71 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.7bpw) | 标准版 (Standard) | `FITQ-128 (GGUF)` | `27.96 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw) | 标准版 (Standard) | `FITQ-128 (GGUF)` | `29.84 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw) | 标准版 (Standard) | `FITQ-128 (GGUF)` | `31.09 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw) | 标准版 (Standard) | `FITQ-128 (GGUF)` | `33.59 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-Q8_0](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0) | 标准版 (Standard) | `Q8_0 (GGUF)` | `46.24 GiB` | ⭐ `CUDAXceed` + 全部 5 个 MoE 分支 |
| [VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `22.34 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.8bpw) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `24.84 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.4bpw) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `26.71 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.7bpw) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `27.96 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `29.85 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `31.10 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `33.60 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [Qwen4-35B-A3B-Uncensored-FITQ-3.0bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ-3.0bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `33.31 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [Qwen4-35B-A3B-Uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ-4.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `39.25 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-Uncensored-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-2.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `22.79 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-Uncensored-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-3.4bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `27.16 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-Uncensored-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-4.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `30.30 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-Uncensored-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-5.1bpw) | Uncensored | `VTQ 1.0 (GGUF)` | `34.05 GiB` | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `BlackwellXceed` |
| [Qwen4-35B-A3B-KO-DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) | 草稿模型 | `Speculative Drafter (DFlash2)` | `0.74 GiB` | ⭐ `CUDAXceed` + 全部 5 个 MoE 分支 |
| [Qwen4-35B-A3B-KO-DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16) | 草稿模型 | `Speculative Drafter (DMTP)` | `0.75 GiB` | ⭐ `CUDAXceed` + 全部 5 个 MoE 分支 |
| [Qwen4-35B-A3B-KO-DMTP-v3](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v3) | 草稿模型 | `Speculative Drafter (DMTP)` | `0.75 GiB` | ⭐ `CUDAXceed` + 全部 5 个 MoE 分支 |
| [Qwen4-35B-A3B-KO-DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4) | 草稿模型 | `Speculative Drafter (DMTP)` | `0.75 GiB` | ⭐ `CUDAXceed` + 全部 5 个 MoE 分支 |

---

<a id="7-gemma-4-26b-a4b-moe"></a>
## 7. Gemma-4-26B-A4B (MoE)

SWA+Global MoE（`gemma4`，26B / 4B 激活 —— Standard、Uncensored 与 Heretic `FITQ 1.0`） — **5** (`5` 已上线).

| Hugging Face 仓库（`karwin7664`） | 变体 | 格式 | 大小 (GiB) | 主力与兼容 Xceed 引擎 |
| :--- | :--- | :--- | ---: | :--- |
| [gemma-4-26B-A4B-FITQ-3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-FITQ-3.25bpw) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `11.29 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |
| [gemma-4-26B-A4B-it-FITQ-4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-FITQ-4.5bpw) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `14.85 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |
| [gemma-4-26B-A4B-it-uncensored-FITQ-3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-3.25bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `11.29 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |
| [gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw](https://huggingface.co/karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `14.84 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |
| [gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `14.85 GiB` | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |

---

<a id="8-universal-dense--vlm"></a>
## 8. 通用 Dense 与 VLM

`Muse-Glimmer-1.5-30B`、`Gemma-4-31B-it` / `G4-MeroMero-31B`、`Gemma-4-12B-it`、`Llama-3.3-70B-Instruct`、`Qwen3-32B` —— 覆盖 `VX-* VTQ`、`AX-* FITQ`、`AX-* NVFP4`、`BX-* NVFP4/Win12G/Win16G`（Standard 与 Uncensored） — **48** (`48` 已上线).

### 8.1 Muse-Glimmer-1.5-30B (18)

| Hugging Face 仓库（`karwin7664`） | 变体 | 格式 | 大小 (GiB) | 主力与兼容 Xceed 引擎 |
| :--- | :--- | :--- | ---: | :--- |
| [Muse-Glimmer-1.5-30B-FITQ-3.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-3.5bpw) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `15.97 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [Muse-Glimmer-1.5-30B-FITQ-4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `18.90 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [Muse-Glimmer-1.5-30B-FITQ-5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-5.5bpw) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `21.83 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [Muse-Glimmer-1.5-30B-FITQ-16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-16G-32k) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `14.29 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [AX-Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4) | 标准版 (Standard) | `NVFP4 (Pure QAT GGUF)` | `14.61 GiB` | ⭐ `CUDAXceed`, `AdaXceed-Dense` · ✅ `BlackwellXceed-Dense`, `AdaXceed`, `BlackwellXceed` |
| [BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ) | 标准版 (Standard) | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `21.23 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) | 标准版 (Standard) | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `17.01 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `15.24 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `16.86 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `20.11 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ-3.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-3.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `15.97 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `18.90 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ-5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-5.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | `21.83 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ-16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-16G-32k) | Uncensored | `FITQ 1.0 (.fitq)` | `14.29 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4) | Uncensored | `NVFP4 (Pure QAT GGUF)` | `14.61 GiB` | ⭐ `CUDAXceed`, `AdaXceed-Dense` · ✅ `BlackwellXceed-Dense`, `AdaXceed`, `BlackwellXceed` |
| [BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `21.23 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `17.01 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | `45.27 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |

### 8.2 Gemma-4-31B-it & G4-MeroMero-31B (11)

| Hugging Face 仓库（`karwin7664`） | 变体 | 格式 | 大小 (GiB) | 主力与兼容 Xceed 引擎 |
| :--- | :--- | :--- | ---: | :--- |
| [AX-Gemma-4-31B-it-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) | 标准版 (Standard) | `FITQ (GGUF)` | `26.53 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [BX-Gemma-4-31B-it-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) | 标准版 (Standard) | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `31.62 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Gemma-4-31B-it-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `27.54 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [BX-Gemma-4-31B-Win12G-DFlash-VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ) | 标准版 (Standard) | `VTQ 1.0 + DFlash (GGUF)` | `12.70 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [BX-Gemma-4-31B-Win16G-DFlash-VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ) | 标准版 (Standard) | `VTQ 1.0 + DFlash (GGUF)` | `14.40 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [G4-MeroMero-31B-FITQ-3.25bpw](https://huggingface.co/karwin7664/G4-MeroMero-31B-FITQ-3.25bpw) | 微调版 | `FITQ 1.0 (.fitq)` | `14.31 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [G4-MeroMero-v2-31B-FITQ-3.25bpw](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-3.25bpw) | 微调版 | `FITQ 1.0 (.fitq)` | `14.31 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [G4-MeroMero-v2-31B-FITQ-4.5bpw-tp2](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-4.5bpw-tp2) | 微调版 | `FITQ 1.0 (.fitq)` | `18.57 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [AX-Gemma-4-31B-it-Uncensored-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ) | Uncensored | `FITQ (GGUF)` | `26.53 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `31.62 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Gemma-4-31B-it-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | `27.54 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |

### 8.3 Gemma-4-12B-it (7)

| Hugging Face 仓库（`karwin7664`） | 变体 | 格式 | 大小 (GiB) | 主力与兼容 Xceed 引擎 |
| :--- | :--- | :--- | ---: | :--- |
| [AX-Gemma-4-12B-it-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ) | 标准版 (Standard) | `FITQ (GGUF)` | `13.20 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [gemma-4-12B-it-FITQ-sm70-16G-32k](https://huggingface.co/karwin7664/gemma-4-12B-it-FITQ-sm70-16G-32k) | 标准版 (Standard) | `FITQ 1.0 (.fitq)` | `10.13 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense`, `AmpereXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [BX-Gemma-4-12B-it-NVFP4](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) | 标准版 (Standard) | `NVFP4 (GGUF)` | `6.64 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Gemma-4-12B-it-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `13.20 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [AX-Gemma-4-12B-it-Uncensored-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ) | Uncensored | `FITQ (GGUF)` | `13.20 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [BX-Gemma-4-12B-it-Uncensored-NVFP4](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4) | Uncensored | `NVFP4 (GGUF)` | `6.64 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Gemma-4-12B-it-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | `13.20 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |

### 8.4 Llama-3.3-70B-Instruct (6)

| Hugging Face 仓库（`karwin7664`） | 变体 | 格式 | 大小 (GiB) | 主力与兼容 Xceed 引擎 |
| :--- | :--- | :--- | ---: | :--- |
| [AX-Llama-3.3-70B-Instruct-FITQ](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ) | 标准版 (Standard) | `FITQ (GGUF)` | `57.84 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [BX-Llama-3.3-70B-Instruct-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ) | 标准版 (Standard) | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `65.58 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Llama-3.3-70B-Instruct-VTQ](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `61.12 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [AX-Llama-3.3-70B-Instruct-Uncensored-FITQ](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ) | Uncensored | `FITQ (GGUF)` | `57.84 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `65.58 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Llama-3.3-70B-Instruct-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | `61.12 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |

### 8.5 Qwen3-32B (6)

| Hugging Face 仓库（`karwin7664`） | 变体 | 格式 | 大小 (GiB) | 主力与兼容 Xceed 引擎 |
| :--- | :--- | :--- | ---: | :--- |
| [AX-Qwen3-32B-FITQ](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ) | 标准版 (Standard) | `FITQ (GGUF)` | `28.26 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [BX-Qwen3-32B-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ) | 标准版 (Standard) | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `31.98 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Qwen3-32B-VTQ](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ) | 标准版 (Standard) | `VTQ 1.0 (GGUF)` | `29.73 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [AX-Qwen3-32B-Uncensored-FITQ](https://huggingface.co/karwin7664/AX-Qwen3-32B-Uncensored-FITQ) | Uncensored | `FITQ (GGUF)` | `28.26 GiB` | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |
| [BX-Qwen3-32B-Uncensored-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | `31.98 GiB` | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `BlackwellXceed`, `AdaXceed` |
| [VX-Qwen3-32B-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | `29.73 GiB` | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 全部 5 个 Dense + 5 个 MoE 分支 |

---

## 刷新与校验本目录

本四语模型目录及全部 44 份 GitHub README（`CUDAXceed` + 10 个分支）均由 `scripts/sync_hf_catalog.py` 确定性生成，并与 Hugging Face 模型卡保持双向互链：

```bash
# Refresh directly from Hugging Face API and update CUDAXceed + 10 forks
python scripts/sync_hf_catalog.py --fetch-live --sync-github --cudaxceed-root . --fanout-root ../fanout

# Verify all 44 GitHub READMEs + 4-language docs/MODELS*.md + live Hugging Face model cards
python scripts/sync_hf_catalog.py --fetch-live --verify-github --cudaxceed-root . --fanout-root ../fanout
python scripts/sync_hf_catalog.py --verify-hf
```
