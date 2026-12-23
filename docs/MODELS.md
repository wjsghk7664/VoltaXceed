# Companion Models, Drafters & 3-Tier Memory Regimes

VoltaXceed natively runs **`qwen4exp`-family MoE** and **`mistral5` hybrid MoE** GGUF v2/v3 models (other GGUF architectures are rejected with an explicit error).

- **`qwen4exp` Formats**: Supports all 44 weight formats (`1.5–16 bpw`), including **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** (`VTQ_T2..VTQ_T5`) and calibration-free GGUF-native **FITQ-128** (`FITQ_T2..T5`).
  - Also supports custom non-linear **NL3 / NL4** and standard `llama.cpp` GGUF formats (`IQ3_*`, `IQ4_XS`/`IQ4_NL`, `Q4_K..Q8_0`, `BF16`/`F16`).
- **`mistral5` Formats**: Requires **VTQ 1.0** (`VTQ_T2..VTQ_T5`, GGUF types `64..69`) for routed MoE experts.
  - Dense, attention, embedding, and LM-head weights support `Q8_0` (repacked to Volta `Q8S` when `K % 128 == 0`), `F16`, `BF16`, and `F32`.

### Supported Model Families

- **Qwen3.8-Flash-Next (120B MoE)**:
  - `48` layers, `H = 2560`, `512` routed / `10` active + `1` shared expert, `d.ff = 640`, `248,320` vocab.
  - Supports external `mtp.vxd` (`1.89 GB`) and optional `4+1` `DFlash2` / `DMTP` drafters.
- **Qwen4-35B-A3B (35B MoE)**:
  - `40` layers, `H = 2048`, `256` routed / `8` active + `1` shared expert, `d.ff = 512`, `248,320` vocab, plus prompt-aware `--lang-guard off|auto|force`.
  - Supports `@embedded` or external `mtp.vxd` / `.gguf` drafters, and optional `DMTP-B16` / `DMTP-v4` (`L20/24/28/32/36` `attn_mix` taps).
  - Recommended Block-16 drafter: **[Qwen4-35B-A3B-KO-DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16)** (`vx pull qwen4-dflash2-b16`, co-resident, `4+1`, or `4+2` Dual-GPU lookahead).
- **NemoChonk-Nano-95B-A7B-Preview (`mistral5`, 95B / 7B active)**:
  - `40` layers (`32×` Gated Delta Product + `8×` Sparse MQA/DSA), `3`-stream Wide Residual, `28` Latent MoE (`512` routed / `10` active + `1` shared) + `4` Dense + `8` None FFN layers.
  - `262,144` Tekken v15 (`tekken-num3`) vocabulary, Mistral v15 `[THINK]` reasoning, and parallel `[TOOL_CALLS]` chat template.
  - `mistral5_mtp` sidecar (`depth=3` lossless speculative decoding): auto-discovered via GGUF key `mistral5.mtp.file` relative to the model directory.
    - Override explicitly via `--drafter <path>` or disable with `--no-drafter`.

> **One-Command Model Pull (`vx pull`)**: Download any curated model or drafter below (or any Hugging Face `owner/repo`) with resumable downloads and SHA-256 verification.
>
> `./build-volta/vx pull --list` · `./build-volta/vx pull qwen4-4.5bpw --dir ./models/qwen4`

---

## 1. Qwen3.8-Flash-Next Catalog (`Hugging Face: karwin7664`)

> **Upstream License**: All `Qwen3.8-Flash-Next` companion target models and auxiliary drafters below are derived from `Qwen/Qwen3.8-Flash-Next`.
>
> Distributed under the **Qwen Community License 1.0** (full `LICENSE` text included in every repository).

### A. Calibration-Free GGUF-Native FITQ-128 Ladder (`2.2 → 5.1 bpw`, Zero Imatrix)

- **Shared Recipe**: All 7 tiers retain the 7 dense projections (`2.8B`) in near-lossless `Q8_0`, routers in `BF16`, and MoE routed experts in `FITQ_T2..FITQ_T5` (`58..63`).
- **Bundled Assets**: Bundles universal `mtp.vxd` (`1.89 GB`) and pairs with the shared `28.80 GB` RAM-resident `IQ4_NL` PLE shard.
- **Bitrate Naming**: Repository names reflect routed-expert MoE bitrate, while `Core Size (bpw)` reports total effective bpw including dense `Q8_0` projections and `BF16` routers.
- **KL Methodology**: Teacher-forced `KL_mean` across `N = 12` `#120` prompts (`n_pos = 2,017` tokens) **vs `Q8_0` reference (not `BF16`)**, with `10,000`-resample 95% cluster CIs.

| Hugging Face Repository (`karwin7664`) | Core Size (`bpw`) | MoE Recipe (`SQNR`) | `KL_mean` vs `Q8_0` (`95%` Cluster CI) | Recommended VRAM Tier |
|---|---:|---|---:|---|
| [VX-P6-Uncensored-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.2bpw) | `37.43 GB` (`2.38`) | `FITQ_T2` (`10.48 dB`) | `0.06735` `[0.0505, 0.0881]` | `48 GB` (`3×16 GB` w/ >10 GB KV headroom) |
| [VX-P6-Uncensored-FITQ-2.8bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.8bpw) | `47.50 GB` (`3.02`) | `FITQ_T2P5 / T3` (`13.1/15.9 dB`) | `0.03017` `[0.0239, 0.0370]` | `64 GB` (`4×16 GB`, `2×32 GB`) |
| **[VX-P6-Uncensored-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw)** | `55.04 GB` (`3.50`) | `FITQ_T3 / T3P5` (`15.9/19.2 dB`) | **`0.01506` `[0.0112, 0.0196]`** | **`64 GB` Quality Flagship (`128K f16 KV` on `4×16 GB`)** |
| [VX-P6-Uncensored-FITQ-3.7bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.7bpw) | `60.08 GB` (`3.82`) | `FITQ_T3P5` (`19.18 dB`) | `0.00962` `[0.0074, 0.0121]` | `64–80 GB` |
| [VX-P6-Uncensored-FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.2bpw) | `67.63 GB` (`4.30`) | `FITQ_T4` (`22.24 dB`) | `0.00742` `[0.0054, 0.0097]` | `80 GB` (`5×16 GB`, `3×32 GB`) |
| [VX-P6-Uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.5bpw) | `72.66 GB` (`4.62`) | `FITQ_T4 / T5` (`22.2/28.0 dB`) | `0.00558` `[0.0040, 0.0073]` | `80–96 GB` |
| [VX-P6-Uncensored-FITQ-5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-5.1bpw) | `82.73 GB` (`5.26`) | `FITQ_T5` (`27.95 dB`) | `0.00290` `[0.0021, 0.0038]` | `96 GB` (`6×16 GB`, `3×32 GB`) |

### A2. Calibration-Free 7-Tier `VX-P6-Uncensored-VTQ-*` Ladder (`2.2 → 5.1 bpw`, [VTQ 1.0](https://github.com/wjsghk7664/VTQ))

- **Volta Direct-HMMA Target**: Built for Volta `sm_70` Direct-HMMA (`mma.sync.aligned.m8n8k4`) All-VRAM execution (`0-ULP` FP16 decode & prefill, `0 B` SMEM staging).
- **Precision Recipe**: Keeps all 7 dense projections (`2.8B`) in `Q8_0`, routers in `BF16`, and MoE routed experts in `VTQ_T2..VTQ_T5` (`GGUF types 64..69`).
- **Bundled Assets**: Includes universal `mtp.vxd` (`1.89 GB`), `qwen38fn_vocab64k_ids.txt`, and `qwen38fn_popularity.txt`.
  - Pairs with the shared `28.80 GB` RAM-resident `IQ4_NL` PLE shard (`VX-P6-Uncensored-PLE-IQ4NL.gguf`).

| Hugging Face Repository (`karwin7664`) | `vx pull` Preset | Core Size (`bpw`, `+ 28.80 GB` RAM PLE) | VTQ Recipe (`SQNR gu / dn`) | Recommended VRAM Topology |
|---|---|---:|---|---|
| [VX-P6-Uncensored-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.2bpw) | `flash-vtq-2.2bpw` | `37.43 GB` (`2.38`) | `VTQ_T2` (`10.22 / 10.21 dB`) | `48 GB` All-VRAM (`3×16 GB` / `16+32 GB`) or `2×16 GB` + RAM offload |
| [VX-P6-Uncensored-VTQ-2.8bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.8bpw) | `flash-vtq-2.8bpw` | `47.49 GB` (`3.02`) | `VTQ_T2P5 / VTQ_T3` (`12.81 / 16.17 dB`) | `64 GB` All-VRAM (`4×16 GB` / `2×32 GB`) or `3×16 GB` + light offload |
| **[VX-P6-Uncensored-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw)** | `flash-vtq-3.4bpw` | `55.05 GB` (`3.50`) | `VTQ_T3 / VTQ_T3P5` (`16.17 / 18.93 dB`) | **`64 GB` Flagship (`4×16 GB` / `16+16+32 GB` / `2×32 GB`, `128K f16 KV`)** |
| [VX-P6-Uncensored-VTQ-3.7bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.7bpw) | `flash-vtq-3.7bpw` | `60.08 GB` (`3.82`) | `VTQ_T3P5` (`18.93 / 18.93 dB`) | `64–80 GB` (`5×16 GB` / `3×32 GB` All-VRAM, or `4×16 GB` short-ctx) |
| **[VX-P6-Uncensored-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.2bpw)** | `flash-vtq-4.2bpw` | `67.63 GB` (`4.30`) | `VTQ_T4` (`22.31 / 22.31 dB`) | **`80 GB` Hybrid Flagship (`5×16 GB` `1+4` NVLink / `3×32 GB`)** |
| [VX-P6-Uncensored-VTQ-4.5bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.5bpw) | `flash-vtq-4.5bpw` | `72.66 GB` (`4.62`) | `VTQ_T4 / VTQ_T5` (`22.31 / 28.37 dB`) | `80–96 GB` (`6×16 GB` / `3×32 GB` All-VRAM, or `5×16 GB` short-ctx) |
| **[VX-P6-Uncensored-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-5.1bpw)** | `flash-vtq-5.1bpw` | `82.73 GB` (`5.26`) | `VTQ_T5` (`28.37 / 28.37 dB`) | **`96 GB` Near-Lossless Flagship (`6×16 GB` / `3×32 GB`)** |

### B. 300K-Calibrated `NL3` / `NL4` & Standard `llama.cpp`-Compatible GGUF Catalog

| Hugging Face Repository (`karwin7664`) | Bit-Width & Recipe (`+ 28.8 GB` RAM PLE) | Target VRAM Tier | Engine Compatibility |
|---|---|---|---|
| [VX-P6-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-NL3-XXS) *(Base)* · [VX-P6-Uncensored-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS) | `2.96 bpw` (`46.5 GB`) — `NL3_32` compact 3-bit | `48 GB` (`3×16 GB`, `16+32 GB`) | VoltaXceed (`NL3_32`) |
| [VX-P6-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-NL3-CNY256) *(Base)* · [VX-P6-Uncensored-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256) | `3.55 bpw` (`55.5 GB`) — `NL3_32`/`NL3_8` Hessian 3-bit | `64 GB` (`4×16 GB`, `16+16+32 GB`, `2×32 GB`) | VoltaXceed (`NL3_*`) |
| [VX-P6-Uncensored-T4-IQ4XS-IQ4NL](https://huggingface.co/karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL) | `4.36 bpw` (`70.6 GB`) — `IQ4_XS` gate/up + `IQ4_NL` down | `80 GB+` (`5×16 GB`, `3×32 GB`) | **VoltaXceed + standard `llama.cpp`** |
| [VX-P6-Uncensored-NL4](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL4) | `4.36 bpw` (`71.3 GB`) — `NL4_16` gate/up + `IQ4_NL` down | `80 GB+` (`5×16 GB`, `3×32 GB`) | VoltaXceed (`NL4_16`) |
| [VX-P6-Uncensored-T5-Q5K-Q51](https://huggingface.co/karwin7664/VX-P6-Uncensored-T5-Q5K-Q51) | `5.72 bpw` (`90.8 GB`) — `Q5_K` gate/up + `Q5_1` down | `96–128 GB` (`6×16 GB`, `4×32 GB`) or offload | **VoltaXceed + standard `llama.cpp`** |
| [VX-P6-Uncensored-T6-Q6K-Q80](https://huggingface.co/karwin7664/VX-P6-Uncensored-T6-Q6K-Q80) | `7.21 bpw` (`114.2 GB`) — `Q6_K` gate/up + `Q8_0` down | `128 GB+` (`4×32 GB`) or offload | **VoltaXceed + standard `llama.cpp`** |
| [VX-P6-Uncensored-Q8_0](https://huggingface.co/karwin7664/VX-P6-Uncensored-Q8_0) | `8.50 bpw` (`133.7 GB`) — `Q8_0` sharded `<20 GB/shard` | `160 GB+` or `64–96 GB` RAM offload | **VoltaXceed + standard `llama.cpp`** |
| Native `BF16` / `F16` *(Engine-Supported)* | `16.0 bpw` (`251.5 GB`) — full 16-bit weights | `256 GB+` or `64 GB` VRAM + `>= 320 GB` RAM | **VoltaXceed + standard `llama.cpp`** |

> **Why `ffn_down_exps` Uses 32-Element Blocks (`IQ4_NL` / `Q5_1` / `Q8_0` / `BF16`)**:
>
> In Flash-Next (`d.ff = 640`), `640` is not divisible by `256` (`640 % 256 = 128`). Standard 256-element K-quants apply to `gate`/`up` (`K = 2560`).
>
> `down` (`K = 640`) uses 32-element block formats (or 128-element `FITQ-128`, since `640 = 5 × 128`). In Qwen4-35B-A3B (`d.ff = 512`), `512` is divisible by both `128` and `256`.

### C. Qwen3.8-Flash-Next Speculative Drafters

- **Universal 1-Layer MTP (`mtp.vxd`, `1.89 GB`)**: Bundled in every `karwin7664` repo above (`~0.48 GB/GPU` under `TP-4`, zero extra GPUs, auto-detected in the model directory).
- **[karwin7664/vx-p6-ko-dflash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3)** (`vx pull flash-dflash2`, `1.20 GB`): Recommended 5-layer Block-16 `DFlash2` drafter (`IQ4_XS` or `Q8_0` `token_embd`).
- **Optional 5-Layer `T1`-Conditioned `DMTP` Drafters**:
  - **[karwin7664/vx-p6-ko-dmtp-b16](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16)** (`vx pull flash-dmtp-b16`, `1.23 GB`, Block-16) and **[karwin7664/vx-p6-ko-dmtp](https://huggingface.co/karwin7664/vx-p6-ko-dmtp)** (`vx pull flash-dmtp`, `1.23 GB`, Block-8).
  - Targets a `4+1` auxiliary V100 (`N=1..8`, S4 `L5/15/25/35/45` tap capture, auto-detected via `VX_DFLASH2_MODEL`).

---

## 2. Qwen4-35B-A3B Catalog (`Hugging Face: karwin7664`), Shared PLE & Drafters

> **Upstream License**: All `Qwen4-35B-A3B` companion target models and auxiliary drafters below are derived from `Qwen/Qwen4-35B-A3B`.
>
> Distributed under the **Apache License 2.0** (full `LICENSE` text included in every repository).

### A. Calibration-Free 7-Tier `VX-Qwen4-35B-A3B-KO-FITQ-*` Ladder (`2.2 → 5.1 bpw`) & `KO-Q8_0` Reference

- **Shared Zero-Imatrix Recipe**: Same FITQ-128 recipe as Flash-Next (`BF16` routers, `FITQ_T2..FITQ_T5` routed MoE experts).
  - Dense projections use `Q8_0` with KO-LoRA (`m=0.15`) merged for `87.7×` lower unguarded foreign-token leakage.
- **Bundled Drafter & Shared PLE**: Includes embedded official Dec 7 `Qwen/Qwen4-35B-A3B@e45bb95` `blk.40` MTP drafter (`Q8_0` dense + `IQ4_NL` experts) and `qwen4_ko_vocab64k_ids.txt`.
  - Pairs with a single shared `11.52 GB` RAM-resident `VX-Qwen4-35B-A3B-PLE-IQ4NL.gguf` shard.
- **KL Methodology**: Teacher-forced `KL_mean` across `N = 27` prompts (`bench12` + `komix15`, `n_pos = 4,946` tokens) **vs `KO-Q8_0` (not `BF16`)**, with `10,000`-resample 95% CIs.

| Hugging Face Repository (`karwin7664`) | Core Size (`+ 11.52 GB` RAM PLE) | MoE Recipe | `KL_mean` vs `KO-Q8_0` (`95%` Cluster CI) | `KL_med` / `argmax` | Recommended VRAM Tier |
|---|---:|---|---:|---:|---|
| [VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw) | `12.46 GB` | `FITQ_T2` (`10.49/10.48 dB`) | `0.51530` `[0.4609, 0.5677]` | `0.20507` / `74.20%` | **`1× 16 GB` Core-in-VRAM (`0` routed misses) + `>= 16 GB` host RAM for `11.52 GB` PLE (`23.98 GB` total)** |
| [VX-Qwen4-35B-A3B-KO-FITQ-2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.8bpw) | `15.15 GB` | `FITQ_T2P5 / T3` (`13.05/15.88 dB`) | `0.28141` `[0.2438, 0.3269]` | `0.08513` / `81.58%` | `1× 32 GB` / `2× 16 GB` |
| [VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw) | `17.16 GB` | `FITQ_T3 / T3P5` (`15.88/19.19 dB`) | `0.17944` `[0.1566, 0.2062]` | `0.04414` / `85.83%` | `1× 32 GB` / `2× 16 GB` / `4× 16 GB` |
| [VX-Qwen4-35B-A3B-KO-FITQ-3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.7bpw) | `18.50 GB` | `FITQ_T3P5` (`19.19 dB`) | `0.12514` `[0.1105, 0.1400]` | `0.02938` / `88.52%` | `1× 32 GB` / `2× 16 GB` / `4× 16 GB` |
| [VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw) | `20.52 GB` | `FITQ_T4` (`22.25 dB`) | `0.08303` `[0.0680, 0.0997]` | `0.01742` / `90.50%` | `1× 32 GB` / `2× 16 GB` / `4× 16 GB` |
| **[VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw)** | `21.86 GB` | `FITQ_T4 / T5` (`22.25/27.95 dB`) | **`0.07574` `[0.0626, 0.0899]`** | `0.01422` / `90.17%` | **`4× 16 GB` / `1× 32 GB` Flagship (`128K f16 KV`)** |
| [VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw) | `24.54 GB` | `FITQ_T5` (`27.95 dB`) | `0.04593` `[0.0365, 0.0568]` | `0.00822` / `92.82%` | `1× 32 GB` / `2× 16 GB` / `4× 16 GB` |
| [VX-Qwen4-35B-A3B-KO-Q8_0](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0) *(Ref · Std GGUF)* | `38.13 GB` | `Q8_0` (100% standard GGUF) | `0.00000` *(reference)* | `0.00000` / `100%` | `4× 16 GB` / `2× 32 GB` / RAM offload (**VoltaXceed + `llama.cpp`**) |

### A2. 7-Tier `VX-Qwen4-35B-A3B-KO-VTQ-*` Ladder (`2.2 → 5.1 bpw`, [VTQ 1.0](https://github.com/wjsghk7664/VTQ))

- **Encoder Tooling**: Offline VTQ quantization and encoder tooling live in the standalone **[wjsghk7664/VTQ](https://github.com/wjsghk7664/VTQ)** repository.
- **Runtime Kernels**:
  - GGUF format descriptors: `VTQ_T2`, `VTQ_T2P5`, `VTQ_T3`, `VTQ_T3P5`, `VTQ_T4`, `VTQ_T5` (GGUF types `64..69`).
  - Volta `sm_70` Direct-HMMA (`mma.sync.aligned.m8n8k4`) decode/prefill kernels: `src/quant/vtq.h`, `src/kern/vtq_kernels.cuh`, `src/kern/vtq_direct.cuh`.
- **Shared PLE**: All 7 tiers pair with the shared `11.52 GB` RAM-resident `VX-Qwen4-35B-A3B-PLE-IQ4NL.gguf` shard.

| Hugging Face Repository (`karwin7664`) | `vx pull` Preset | VTQ Tensor Formats | Recommended VRAM Tier |
|---|---|---|---|
| [VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw) | `qwen4-vtq-2.2bpw` | `VTQ_T2` | `1× 16 GB` Core-in-VRAM (`0` routed misses) + `>= 16 GB` host RAM |
| [VX-Qwen4-35B-A3B-KO-VTQ-2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.8bpw) | `qwen4-vtq-2.8bpw` | `VTQ_T2P5 / VTQ_T3` | `1× 32 GB` / `2× 16 GB` |
| [VX-Qwen4-35B-A3B-KO-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.4bpw) | `qwen4-vtq-3.4bpw` | `VTQ_T3 / VTQ_T3P5` | `1× 32 GB` / `2× 16 GB` / `4× 16 GB` |
| [VX-Qwen4-35B-A3B-KO-VTQ-3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.7bpw) | `qwen4-vtq-3.7bpw` | `VTQ_T3P5` | `1× 32 GB` / `2× 16 GB` / `4× 16 GB` |
| [VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw) | `qwen4-vtq-4.2bpw` | `VTQ_T4` | `1× 32 GB` / `2× 16 GB` / `4× 16 GB` |
| [VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw) | `qwen4-vtq-4.5bpw` | `VTQ_T4 / VTQ_T5` | `4× 16 GB` / `1× 32 GB` (`128K f16 KV`) |
| **[VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw)** | `qwen4-vtq-5.1bpw` | `VTQ_T5` | **`4× 16 GB` / `1× 32 GB` High-Precision Flagship** |

### B. Standard Third-Party Qwen4 GGUFs & Speculative Drafters

- **Third-Party GGUF Drop-In Support**:
  - Runs community `Qwen4-35B-A3B` GGUFs (verified with `bartowski/Qwen4-35B-A3B-IQ4_XS.gguf` + `ggml-org/mtp-Qwen4-35B-A3B-Q8_0.gguf`).
  - Verified on both `1× 16 GB` RAM-offload and `4× 16 GB` NVLink `TP-4+EP-4`.
- **Embedded Native MTP (`--drafter @embedded`)**:
  - Zero extra GPUs (`0.184 GB` experts + `Q8_0` head, updated to official Dec 7 `Qwen/Qwen4-35B-A3B@e45bb95` across all 8 `karwin7664` Qwen4 repos).
  - Auto-detected in the GGUF shards, with `64K` draft vocabulary acceleration via `qwen4_ko_vocab64k_ids.txt` (`assets/qwen4_ko_vocab64k_ids.txt`).
- **Recommended Block-16 `DFlash2` Drafter**: [karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) (`vx pull qwen4-dflash2-b16`, `790 MB`):
  - Distilled 5-layer Block-16 (`rows = 16` default) KO+EN `DFlash2` drafter supporting single-GPU offload, co-resident `TP-EP-2` / `TP-EP-4`, and `4+1` dedicated auxiliary V100.
  - Also supports `4+2` Dual-GPU asynchronous bonus-token lookahead (`VX_DFLASH2_DEVICE=4 VX_DFLASH2_DEVICE2=5`), reaching `E[τ] = 11.59` and `1,002.26 tok/s` on `VTQ-5.1bpw`.
- **Optional `T1`-Conditioned `DMTP` Drafters**:
  - Block-16 [karwin7664/Qwen4-35B-A3B-KO-DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16) (`vx pull qwen4-dmtp-b16`, `807 MB`) and Block-8 [karwin7664/Qwen4-35B-A3B-KO-DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4) (`vx pull qwen4-dmtp-v4`, `770 MiB`).
  - 5-layer `T1`-conditioned drafters consuming `attn_mix` taps from `L20/24/28/32/36` (`tap=attn_mix`, Qwen4 CUDA-graph bucket cost model `6.65 / 7.55 / 10.20 / 13.90 ms`).
  - Uses `dmtp_min_t1_p = 0.45` and `dmtp_batch_min_cap = 3`, enabling batched `N = 4` entry at `R = 16`.
  - Re-distilled on `3,500` strict on-policy sequences from `VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw` (`KO-LoRA m=0.15` + official Dec 7 `e45bb95` `blk.40` MTP `h_MTP`).
  - Lowers held-out KL `3.3048 → 3.0838` and lifts `E[τ_dmtp]` `1.158 → 1.261` (`+8.9%`).
  - Legacy pre-Dec-7 checkpoint [karwin7664/Qwen4-35B-A3B-KO-DMTP-v3](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v3) (`770 MiB`) remains archived for historical baseline comparison.

---

## 3. Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`) VTQ 1.0 Ladder & Sidecar MTP

- **Backend Weight Requirements (`src/mistral5/`)**:
  - Routed MoE experts require **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** (`VTQ_T2..VTQ_T5`, GGUF types `64..69`, all `7` tiers `2.2bpw`–`5.1bpw`).
  - Dense, attention, embedding, and LM-head weights support `Q8_0` (repacked to Volta `Q8S` when `K % 128 == 0`), `F16`, `BF16`, and `F32`.
- **Sidecar `mistral5_mtp` Discovery**: Auto-resolves the filename from GGUF metadata key `mistral5.mtp.file` relative to the model directory.
  - Override explicitly with `--drafter <path-to-mtp.gguf>` or disable via `--no-drafter`.

| VTQ 1.0 Tier | Shards | Approximate Core Footprint (`+ MTP`) | Recommended V100 Topology |
|---|---:|---:|---|
| **`VTQ-2.2bpw`** (`VTQ_T2`) | `2` | `23.96 GB` (`24.81 GB` w/ MTP) | `2× V100-16GB` Pure PCIe (`100%` VRAM speed tier) or `1× V100-16GB` (`S3` offload) |
| **`VTQ-2.8bpw`** (`VTQ_T2P5/T3`) | `2` | `~31 GB` | `2× V100-32GB` or `3× V100-16GB` All-VRAM |
| **`VTQ-3.4bpw`** (`VTQ_T3/T3P5`) | `3` | `~38 GB` | `3×` / `4× V100-16GB` All-VRAM (long-context `128K` KV headroom) |
| **`VTQ-3.7bpw`** (`VTQ_T3P5`) | `3` | `~42 GB` | `4× V100-16GB` NVLink 2.0 All-VRAM |
| **`VTQ-4.2bpw`** (`VTQ_T4`) | `3` | `46.51 GB` (`48.17 GB` w/ MTP) | **`4× V100-16GB` NVLink 2.0 Flagship** (`100%` VRAM) & `1×`/`2×` S3 quality tier |
| **`VTQ-4.5bpw`** (`VTQ_T4/T5`) | `3` | `~51 GB` | `4×` / `6× V100-16GB` All-VRAM |
| **`VTQ-5.1bpw`** (`VTQ_T5`) | `4` | `57.78 GB` (`59.84 GB` w/ MTP) | **`5× / 6× V100-16GB` Hybrid & `2× V100-32GB` Near-Lossless Flagship** (`100%` VRAM) |

- **`VTQ-2.2bpw` Note**: Fits `2× V100-16GB` Pure PCIe All-VRAM (`--slots 1 --ctx 4096`) or `1×` `S3` RAM offload; for higher quality on `1×`/`2× 16 GB`, prefer `VTQ-4.2bpw` S3.
- **`VTQ-4.2bpw` Flagship (`4× V100-16GB` NVLink 2.0)**:
  - Runs `LL128_BF16` NVLink + 1-Graph Fused MTP: `263.95 tok/s` Lossless / `305.79 tok/s` Default, `5,069.0 tok/s` `4K` pure-stock prefill.
- **`VTQ-5.1bpw` Flagship (`5× / 6×` Hybrid `TP4-NVLink + EP5/EP6-Asym`)**:
  - Runs `LL128_BF16` + Direct-PUSH PCIe Aux: `312.96` (`5×`) / `302.80` (`6×`) Default, `267.79 tok/s` Lossless, and `5,200.1 tok/s` `4K` pure-stock prefill on `6×`.
- **Tokenizer & Chat Template**:
  - Automatically detects Tekken v15 (`tekken-num3`, `262,144` vocab) and Mistral v15 chat templates.
  - Supports `[THINK]...[/THINK]` reasoning extraction and parallel `[TOOL_CALLS]` JSON argument parsing across `vx serve` (`/v1/chat/completions`, `/v1/messages`, `/api/chat`) and `vx chat`.

---

## 4. Building `mtp.vxd` for Third-Party `qwen4exp` GGUFs

If your GGUF directory does not already include an embedded MTP drafter (`@embedded`) or `mtp.vxd`, choose one of the two paths below:

1. **Flash-Next**: Download the 31 BF16 MTP tensors (`~5.21 GB`, pinned `de4b8e4d` SHA-256 verified) into a manifest directory and convert it to `mtp.vxd`:

```bash
./build-volta/vx fetch-mtp ./mtp_raw [--yes] [--conns 4]
./build-volta/vx-spec convert --mtp ./mtp_raw --model /path/to/model-00001.gguf --out mtp.vxd
```

2. **Standalone Raw GGUF MTP (e.g., `mtp-Qwen4-35B-A3B-Q8_0.gguf`)**:
   - Pass the raw `.gguf` file directly at runtime with `--drafter /path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf`.
   - No `vx-spec convert` step is needed (`vx-spec convert` reads a `fetch-mtp` manifest directory).

**Drafter Lookup Order**:

1. Explicit `--drafter <file.vxd|file.gguf|@embedded>`
2. Explicit `VX_DRAFTER` (including `@embedded`)
3. Embedded MTP tensors in the GGUF (`@embedded`)
4. Adjacent `mtp.vxd`, `qwen38fn_mtp.vxd`, or `qwen38fn-mtp-q8dense-iq4nl-q4khead.vxd` in the model directory

---

## 5. 3-Tier Memory Regimes & Bundled Assets

- **`V` (All-VRAM)**: Aggregate V100 VRAM fits all routed experts + dense layers + KV cache (`0` misses).
- **`VR` (VRAM + Pinned Host RAM)**: Single or multi-V100 paired with pinned NUMA host RAM.
  - Pinned via `cudaHostRegister`, with automatic 256 MB chunked `cudaHostAlloc` fallback and fragmentation-safe `grow_after_capture()` backoff.
- **`VRS` (VRAM + RAM + NVMe/SATA SSD)**: Low-RAM setups streaming cold experts via Linux `io_uring` (with automatic `pread` fallback under `seccomp`).
  - Live SSD offloading rejects rotational HDDs unless `--allow-hdd` is explicitly passed.
- **Default Serving Slots × Context**: Automatically sized by VRAM tier (`< 7 GB -> 1×4096`, `7..13 GB -> 2×4096`, `>= 13 GB -> up to 8×8192`; override with `--slots` and `--ctx`).
- **Bundled Assets**:
  - **Flash-Next**: `assets/qwen38fn_popularity.txt`, `assets/qwen38fn_vocab64k_ids.txt`, `assets/qwen38fn_en_vocab64k_ids.txt`, `assets/qwen38fn_enko_vocab128k_ids.txt`.
  - **Qwen4-35B-A3B**: `assets/qwen4_popularity.txt`, `assets/qwen4_ko_vocab64k_ids.txt`, `assets/qwen4_en_vocab64k_ids.txt`, `assets/qwen4_enko_vocab128k_ids.txt`.
  - **Discovery**: Auto-detected relative to CWD, executable directory, or `cmake --install` prefix (`share/voltaxceed/assets/`); set `VX_ASSETS_DIR` if relocating standalone binaries.
