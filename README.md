# VoltaXceed

[English](#english) · [한국어](#한국어)

---

<a id="english"></a>

## English

**VoltaXceed** is a standalone 3-tier (`VRAM <-> RAM <-> SSD`) offloading LLM inference engine written from scratch in C++20 and CUDA specifically for **NVIDIA Volta (`sm_70`: Tesla V100-SXM2 16/32 GB, Tesla V100-PCIe 16/32 GB, and Titan V)** on **Linux `x86_64` (`AVX2`) with CUDA 12.8 / 12.9**. It runs **Qwen3.8-Flash-Next** (`general.architecture == "qwen4exp"`) across the **full precision spectrum (`1.5–16 bpw`: 30+ GGUF formats from `IQ1_S`/`NL3` through `IQ4_XS`/`NL4`/`Q5_K`/`Q6_K`/`Q8_0` up to 16-bit `BF16`/`F16`)** over single or multiple Volta GPUs, pinned NUMA host RAM, and NVMe/SATA SSD storage.

Built with hand-tuned Volta `mma.sync.aligned.m8n8k4` FP16 Tensor Core SASS, Volta `T64` shared-unpack MoE prefill kernels (`IQ2..IQ4`, `Q2_0`/`Q5_0`/`Q6_K`/`Q8_0`, `MXFP4`/`NVFP4`, `BF16`/`F16`, `NL3`/`NL4`), `DN4` v4 down-projection (`IQ4_NL..BF16`), and inline AVX2 host offload kernels (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`BF16`), VoltaXceed probes installed V100 GPUs, PCIe/NVLink 2.0/PLX topology, NUMA RAM bandwidth, and storage media at startup to plan memory budgets and multi-GPU splits automatically with zero topology flags (`--stages auto`).

📖 **[Architecture Guide](docs/ARCHITECTURE.md)** · ⚡ **[Volta Optimization Pack](docs/ARCH_FORK_GUIDE.md)** · 📊 **[Verified Volta Profiles](profiles/volta/README.md)** · 📋 **[Changelog](CHANGELOG.md)** · 🤝 **[Contributing & Hardware Tuning Guide](CONTRIBUTING.md)** · 🛡️ **[Security](SECURITY.md)** · 📜 **[Third-Party Notices](THIRD_PARTY_NOTICES.md)**

---

### Target Hardware & Verified Volta (`sm_70`) Support Matrix

| Dimension | Supported Target & Verified Scope |
| :--- | :--- |
| **GPU Architecture** | **NVIDIA Volta (`sm_70`) ONLY** — Tesla V100-SXM2 (16 GB / 32 GB), Tesla V100-PCIe (16 GB / 32 GB), Titan V (12 GB). Default CMake builds compile pure `sm_70` SASS (`70-real`). |
| **OS, CPU & Toolchain** | **Linux `x86_64` (`AVX2` default, opt-in `AVX-VNNI`/`AVX-512` via `VX_CPU_ISA`)**, **CUDA 12.8 / 12.9** *(CUDA 13.x dropped `sm_70`)*, **NVIDIA proprietary kernel driver `< R590`** *(`nvidia-open` does not support Volta)*, GCC 13–14 or Clang 17–19. |
| **Precision Spectrum (`1.5–16 bpw`)** | **30+ GGUF formats verified (`vx gpu-kcheck`: `0 failure(s)`)**: custom `NL3_32`/`NL3_8` (3-bit) & `NL4_32`/`NL4_16` (4-bit), `IQ1_S`/`IQ1_M`, `IQ2_XXS`/`IQ2_XS`/`IQ2_S`, `IQ3_XXS`/`IQ3_S`, `IQ4_XS`/`IQ4_NL`/`Q4_0`/`Q4_1`/`Q4_K`/`MXFP4`/`NVFP4`, `Q5_0`/`Q5_1`/`Q5_K`, `Q6_K`, `Q8_0`, and native 16-bit **`BF16`/`F16`** + `F32`. |
| **Verified Physical V100 Topologies** | **`1×16 GB` & `1×32 GB`** (`VR`/`VRS` offload) · **`2×16 GB` & `16+32 GB`** Pure-PCIe (`PP-2` 2-lane) · **`3×` non-NVLink `16+16+32 GB`** (strict `AMD-Vi` IOMMU, `0 IO_PAGE_FAULT`, `PP-3` 2-lane) · **`3×16 GB`** NVLink (`PP-3` all-VRAM) · **`4×16 GB`** Pure-PCIe single-switch & Cross-NUMA `SYS` (`TP-4+EP-4` Host-L3 Zero-Bounce AllReduce) · **`4×16 GB`** NVLink 2.0 (`TP-4+EP-4` + optional `4+1` auxiliary DFlash2 GPU) · **`5×16 GB`** (`1 PIX/PCIe + 4 NVLink`, `80 GB`, `Auto-Hybrid 1+4` & `PP-5`) · **`6×16 GB`** (`2 PIX x8 + 4 NVLink`, `96 GB` single-NUMA PEX8796, `0` GPU AER). |
| **Quality & Determinism Gates** | Reference teacher-forced KL & task quality gates on `sm_70` (`--mode exact` $\text{KL} \le 0.001$, `--mode default`, `--mode reproducible --check-invariance` `0 mismatches`), `4K..64K` S4 chunked prefill, True-NUMA pinned allocator, OpenAI/Ollama HTTP serving (`SSE`, `json_object`, `N=1..8`, mid-stream abort), `CTest 9/9`, `vx sim` (`0` violations), and `-DVX_WERROR=ON` (`0` warnings). |

---

### Companion Quantized Models (`Hugging Face: karwin7664`) & Verified Volta (`sm_70`) Benchmarks

VoltaXceed pairs with custom 300K-calibrated **Qwen3.8-Flash-Next** (`qwen4exp`) quantizations spanning **3-bit through full 8-bit (`Q3 → Q4 → Q5 → Q6 → Q8_0`)**, plus pre-converted speculative drafters (`mtp.vxd`, `vx-p6-ko-dflash2-gen3`, and `vx-p6-ko-dmtp`):

#### 1. Complete Model & Drafter Catalog (`3b → 4b → 5b → 6/7b → 8b` + `BF16` Engine Support)

| Hugging Face Repository (`karwin7664`) | Quantization Equivalent & Recipe | Target VRAM Tier | Speculative Drafter | Engine Compatibility | Verified V100 Throughput (`@ 1,053 MHz`) |
|---|---|---|---|---|---|
| **[karwin7664/VX-P6-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-NL3-XXS)** *(Base)* | **~`IQ3_XXS` (`2.96 bpw`)** — `NL3_32` non-linear 3-bit compact (`46.5 GB` GPU + `28.8 GB` RAM PLE) | **48 GB VRAM** (`3×16 GB`, `16+32 GB`) | **Universal `mtp.vxd` (`1.89 GB`) included** | VoltaXceed (`NL3_32`) | `3×16 GB` 32K PP **`3,052 tok/s`** · `4×16 GB` `5,611 tok/s` *(stock `877.5 MHz`)* |
| **[karwin7664/VX-P6-Uncensored-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS)** *(Uncensored)* | **~`IQ3_XXS` (`2.96 bpw`)** — 100% freshly quantized `NL3_32` (`46.5 GB` GPU + `28.8 GB` RAM PLE) | **48 GB VRAM** (`3×16 GB`, `16+32 GB`) | **Universal `mtp.vxd` (`1.89 GB`) included** | VoltaXceed (`NL3_32`) | **`187.24 tok/s`** (`3×`, 32K PP **`3,528`**) · **`272.70`** (`4×` c7, 32K PP **`5,842`**) |
| **[karwin7664/VX-P6-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-NL3-CNY256)** *(Base)* | **~Q3 / `IQ3_S` (`3.55 bpw`)** — `NL3_32`/`NL3_8` column-Nyström-256 Hessian (`55.5 GB` GPU + `28.8 GB` PLE) | **64 GB VRAM** (`4×16 GB`, `16+16+32 GB`, `2×32 GB`) | **Universal `mtp.vxd` (`1.89 GB`) included** | VoltaXceed (`NL3_*`) | **`295.50 tok/s`** (MTP) · **`318.64 tok/s`** (+ Gen3 DFlash2; `PIX`: `301.56`) |
| **[karwin7664/VX-P6-Uncensored-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256)** *(Uncensored)* | **~Q3 / `IQ3_S` (`3.55 bpw`)** — 100% freshly quantized `NL3_32`/`NL3_8` (`55.5 GB` GPU + `28.8 GB` PLE) | **64 GB VRAM** (`4×16 GB`, `16+16+32 GB`, `2×32 GB`) | **Universal `mtp.vxd` (`1.89 GB`) included** | VoltaXceed (`NL3_*`) | **`297.48 tok/s`** (MTP) · **`315.47`** (+ DF2) · 32K PP **`5,850`** · `N=8` **`559.13`** |
| **[karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL](https://huggingface.co/karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL)** *(Uncensored)* | **~Q4 (`4.36 bpw`)** — `IQ4_XS` gate/up + `IQ4_NL` down (`70.6 GB` GPU + `28.8 GB` PLE) | **80 GB+ VRAM** (`5×16 GB`, `3×32 GB`; runs on 64 GB offload) | **Universal `mtp.vxd` (`1.89 GB`) included** | **VoltaXceed + standard `llama.cpp`** | **`183.22`** (`5× Hyb 1+4`; `PIX`: `174.15`) · `165.92` (`PP-5`) · 32K PP **`4,140`** · `143.82` (`64 GB`) |
| **[karwin7664/VX-P6-Uncensored-NL4](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL4)** *(Uncensored)* | **~Q4 (`4.36 bpw`)** — `NL4_16` non-linear 4-bit gate/up + `IQ4_NL` down (`71.3 GB` GPU + `28.8 GB` PLE) | **80 GB+ VRAM** (`5×16 GB`, `3×32 GB`) | **Universal `mtp.vxd` (`1.89 GB`) included** | VoltaXceed (`NL4_16`) | **`173.58 tok/s`** (`5× PIX PP-5`; `Hyb 1+4`: `164.59`, `0` misses) · 32K PP **`3,680.2 tok/s`** |
| **[karwin7664/VX-P6-Uncensored-T5-Q5K-Q51](https://huggingface.co/karwin7664/VX-P6-Uncensored-T5-Q5K-Q51)** *(Uncensored)* | **~Q5 (`5.72 bpw`)** — `Q5_K` gate/up + `Q5_1` down + 2D `F32→BF16` (`90.8 GB` GPU + `28.8 GB` PLE) | **96–128 GB VRAM** (`6×16 GB`, `4×32 GB`) or `64 GB` offload | **Universal `mtp.vxd` (`1.89 GB`) included** | **VoltaXceed + standard `llama.cpp`** | **`151.89 tok/s`** (`6×16 GB`, 32K PP **`1,185.5`**) · `65.50` (`4×` offload, 32K `829.6`) |
| **[karwin7664/VX-P6-Uncensored-T6-Q6K-Q80](https://huggingface.co/karwin7664/VX-P6-Uncensored-T6-Q6K-Q80)** *(Uncensored)* | **~Q6/Q7 (`7.21 bpw`)** — `Q6_K` gate/up + `Q8_0` down + 2D `F32→BF16` (`114.2 GB` GPU + `28.8 GB` PLE) | **128 GB+ VRAM** (`4×32 GB`) or `64–96 GB` RAM offload | **Universal `mtp.vxd` (`1.89 GB`) included** | **VoltaXceed + standard `llama.cpp`** | **`95.02 tok/s`** (`4× NV2`) · **`87.28`** (`6×16 GB`, 32K PP **`659.9 tok/s`**) |
| **[karwin7664/VX-P6-Uncensored-Q8_0](https://huggingface.co/karwin7664/VX-P6-Uncensored-Q8_0)** *(Uncensored)* | **Full Q8 (`8.50 bpw`)** — `Q8_0` experts + 2D `F32→BF16`, sharded `<20 GB/shard` (`133.7 GB` + `28.8 GB` PLE) | **160 GB+ VRAM** or `64–96 GB` RAM offload (`1×..6× V100`) | **Universal `mtp.vxd` (`1.89 GB`) included** | **VoltaXceed + standard `llama.cpp`** | **`88.14`** (`4×` multi-root) · **`78.69`** (`4×` single-PLX `@1053`) · `49.93` (`1×32G`) · `30.60` (`1×16G`) |
| **Native 16-bit `BF16` / `F16`** *(Engine-Supported)* | **Full 16-bit (`16.0 bpw`)** — `BF16`/`F16` routed & dense (`251.5 GB` + `28.8 GB` PLE; `DN4<T_BF16>` + `T64` prefill + AVX2 `8.58 GB/s/core`) | **256 GB+ VRAM** or `64 GB` VRAM + `>= 320 GB` RAM offload | Compatible with `mtp.vxd` | **VoltaXceed + standard `llama.cpp`** | **`32.29 tok/s`** (`4× NV2` offload) · 32K PP **`333.6 tok/s`** (`vx gpu-kcheck` 0 fail) |
| **[karwin7664/vx-p6-ko-dflash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3)** *(Drafter)* | **5-Layer DFlash2 Block-16 Drafter** (`BF16` safetensors → runtime `Q8_0`, `1.20 GB` + `vocab64k_ko_en.txt`) | **+1 Auxiliary V100** (`4+1` hybrid, ~1.2 GB VRAM) | Optional `MTP + DFlash2` accelerator (KO/EN/Code/Struct) | VoltaXceed (`IQ4_XS` or `Q8_0` `token_embd`, e.g. `NL3-CNY256`, `FITQ-*`) | **`318.64 tok/s`** (Base; `PIX`: `301.56`) · **`315.47 tok/s`** (Uncensored, KO **`288.0`**) |
| **[karwin7664/vx-p6-ko-dmtp](https://huggingface.co/karwin7664/vx-p6-ko-dmtp)** *(Drafter · Experimental)* | **5-Layer `T1`-Conditioned DMTP Block-8 Drafter** (`BF16` safetensors → runtime `Q8_0`, `1.20 GB` + `vocab64k_ko_en.txt`) | **+1 Auxiliary V100** (`4+1` hybrid, ~1.2 GB VRAM) | Optional `T1`-conditioned `MTP + DMTP` all-rounder (`N=1..8` + S4 tap) | VoltaXceed `v0.1.7+` (`IQ4_XS` or `Q8_0` `token_embd`, auto-detected via `VX_DFLASH2_MODEL`) | **`299.32 tok/s`** (`τ=4.294`) · `512..12K` S4 **`222.07`** · `N=2` Strict **`398.57`** · `N=4` **`500.40`** |

> **Calibration-Free GGUF-Native FITQ-128 Ladder (`VX-P6-Uncensored-FITQ-2.2bpw` through `5.1bpw`, `FITQ_T2..T5` types `58..63`, `Q8_0` dense + `BF16` router, zero imatrix)**:
> Measured against `Q8_0` (`307` KO/EN/Code/Struct positions) on physical Tesla V100 GPUs (decode clocks noted explicitly: GPU 2 `877 MHz`, GPUs 1/3/4/5 `1,053 MHz`; Strict `--no-relax` and Relax `--relax 0.30` reported side-by-side):
> - **`FITQ-2.2bpw`** (`37.4 GB` core, `2.38 bpw`): `KL_mean = 0.03682` (`1.55×` lower than 300K-imatrix `NL3-XXS` `0.05716` at 9 GB smaller), `argmax 95.4%`; `3× V100` (`48 GB`, `PP-3`, `0` misses): No-MTP `68.39` · **Strict `126.30`** · Relax `139.71 tok/s`.
> - **`FITQ-2.8bpw`** (`47.5 GB` core, `3.02 bpw`): `KL_mean = 0.03070`, `KL_med = 0.00053`, `argmax 96.4%`, `4× R=8 163.06 tok/s`.
> - **`FITQ-3.4bpw`** (`55.0 GB` core, `3.50 bpw`, **64 GB quality flagship**): `KL_mean = 0.01124` (`2.48×` lower than 300K-imatrix `NL3-CNY256` `0.02789`), `KL_med = 0.00029`, `argmax 303/307 (98.7%)`; `4× V100 NVLink` (`0` misses): S4 `4K/32K` lossless `hilo` **`2,440 / 2,180 tok/s`** (`pf_hi` `3,342 / 3,557 tok/s`), No-MTP `103.5` · MTP **Strict `156.97`** / Relax `168.99` · `4+1` Aux GPU 1 `vx-p6-ko-dmtp` **Strict `156.51`** / Relax **`180.11 tok/s`**; `128K f16 KV` verified on `4× 16 GB`.
> - **`FITQ-3.7bpw`** (`60.1 GB` core, `3.82 bpw`): `KL_mean = 0.01176`, `KL_med = 0.00021`, `argmax 96.7%`; `4× V100 NVLink`: No-MTP `71.24` · MTP **Strict `116.92`** / Relax `127.02` · `4+1` `vx-p6-ko-dmtp` **Strict `123.46`** / Relax `137.21 tok/s`.
> - **`FITQ-4.2 / 4.5 / 5.1bpw`** (`67.6 / 72.7 / 82.7 GB`, `4.30 / 4.62 / 5.26 bpw`): `KL_mean = 0.00731 / 0.00569 / 0.00623` (`KL_med` `0.00011 → 0.00006`, `argmax 97.7–98.4%`, outperforming standard `T4-IQ4XS` `0.00743`), `5× PP-5 R=8` `95.3 / 93.9 / 81.1 tok/s`.

> **Why `ffn_down_exps` Uses 32-Element Blocks (`IQ4_NL` / `Q5_1` / `Q8_0` / `BF16`)**: In `qwen4exp`, `d.ff = 640`, which is not divisible by `256` (`640 % 256 = 128`). Standard 256-element K-quants (`IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`) apply to `gate`/`up` (`K = 2560`), while `down` (`K = 640`) pairs with 32-element block formats (`IQ4_NL`, `Q5_1`, `Q8_0`, `BF16`) for 100% GGUF specification compliance.

#### 2. Purpose of Speculative Drafters (`mtp.vxd`, `DFlash2` & `DMTP`)
- **Universal 1-Layer MTP (`mtp.vxd`, `1.89 GB`, zero extra GPUs, bundled in every model repo above)**:
  Autoregressive MoE decode is strictly HBM-bandwidth bound (`~115 tok/s` without speculation on 4× V100 NVLink). `mtp.vxd` (`TP-4` sharded at `~0.48 GB/GPU`, auto-detected in the model directory) drafts 1–7 tokens sequentially in `~1.7–1.9 ms`, and the target model verifies all candidates in a **single parallel pass**. In **strict lossless mode** (`--no-relax`, `--mode exact`, `--mode reproducible`, `temperature > 0`, or grammar-constrained output), only target-exact tokens are accepted (`0` mismatches vs S1; e.g. `~269 tok/s` on `NL3-CNY256`). In unshaped greedy `default` mode, quality-gated relaxed greedy acceptance (`--relax 0.30`, `prose=0.10` — *not* strictly lossless; opt out with `--no-relax`) reaches **`295.5–297.5 tok/s`** (`2.58×` speedup, `0` verifier mismatches vs S1 for the committed policy). Pairing the official Base-trained MTP body with the aligned Base `Q4_K` head (`fingerprint 5a393b88a1ee86be`) proved fastest on **both** Base and Uncensored (`+5.01 tok/s` pure MTP and `+10.50 tok/s` with DFlash2 over the legacy Uncensored-head `.vxd`).
- **Optional 5-Layer DFlash2 Hybrid (`vx-p6-ko-dflash2-gen3`, `1.20 GB`, `4+1` auxiliary V100)**:
  Reads hidden-state taps from 5 target layers (`L5, 15, 25, 35, 45`) via Layer-45 Early-Tap Streaming (`~0.99 ms` lead time) and S4 Tensor-Core Prefill tap capture (`VX_DFLASH2_S4_PREFILL=1`, cutting `12K` TTFT `4.46×`) to predict up to **16 tokens in parallel**. Short bursts (`d = 1..2`) are handled by MTP and longer continuations (`d ≥ 2`) seamlessly hand off to DFlash2 (`0` verifier mismatches vs S1 under the active acceptance policy), reaching **`318.64 tok/s`** (Base) and **`315.47 tok/s`** (Uncensored, Korean avg **`288.0 tok/s`**, `#120` `relax 0.30`, beating public `incoai-dflash2` by `+10.70 tok/s` overall and `+16.6 tok/s` on Korean).
- **Optional `T1`-Conditioned DMTP Drafter ([karwin7664/vx-p6-ko-dmtp](https://huggingface.co/karwin7664/vx-p6-ko-dmtp), `1.20 GB`, `4+1` auxiliary V100, auto-detected via `VX_DFLASH2_MODEL`)**:
  Conditions parallel `T2..T7` (`B=8`) continuation drafting directly on Native MTP Pass 0's `T1` token and post-norm hidden state (`cudaMemcpyPeerAsync` + `Worker 0` early kick + discrete `R ∈ {2,4,8,16}` bucket-aware cutoff), supports **S4 Tensor-Core Prefill 5-layer tap capture** (`12K` TTFT `26.25 s → 5.89 s`, `512..12K` 6-range Relax avg **`222.07 tok/s`**), **multi-slot GPU-batched drafting** (`N=2` Strict lossless **`398.57 tok/s`**), and **zero-overhead automatic Native MTP fallback** at high concurrency (`VX_DMTP_BATCH_MIN_CAP=4`: `N=4` **`498.37 tok/s`**, `N=8` **`551.89 tok/s`**; `#120` Strict lossless **`268.95 tok/s`** / Relax `0.30` **`299.32 tok/s`**, `τ = 4.294`). Per-slot KV contiguity tracking preserves exact state/policy parity on Radix Prefix Cache / snapshot restores (`vx bench --mode reproducible --check-invariance` `0 mismatches`).

```bash
# Optional 4+1 MTP + DFlash2 hybrid (ranks 0..3 = 4x V100 NVLink target, dev 4 = auxiliary V100)
VX_DFLASH2_MODEL=/path/to/vx-p6-ko-dflash2-gen3 \
VX_DFLASH2_VOCAB=/path/to/vx-p6-ko-dflash2-gen3/vocab64k_ko_en.txt \
VX_DFLASH2_DEVICE=4 \
  ./build-volta/vx-spec bench /path/to/VX-P6-Uncensored-NL3-CNY256-00001-of-00004.gguf \
  --prompts /path/to/prompt.tok --stages 0,1,2,3 --policies chain7c0.5 --engine-rows 16 --gen 512 --relax 0.30
```

#### 3. Verified Throughput Across All Bit-Widths (`2.96 → 16.00 bpw`, `#120` 12-Prompt `512t`, `KV f16`, `relax 0.30`)
*(Measured with quality-gated relaxed greedy acceptance `--relax 0.30` — not strict lossless greedy; pass `--no-relax` or `--mode exact` for strict target-argmax lossless verification. Flagship `NL3-CNY256` & `T4 Hybrid 1+4` runs are S1 verifier-checked `0 mismatches` for the committed sequence; full-spectrum sweep runs use `--no-s1` with `vx gpu-kcheck` `0 failure(s)` across all supported formats.)*

| Target Model & Bit-Width | Hardware / Drafter / Topology | Decode (`tok/s`) | 4K / 16K / 32K S4 Prefill (`pf_hi`, `tok/s`) | Notes / Speedup |
|---|---|---:|---|---|
| **Uncensored `NL3-XXS`** (`2.96 bpw`, `46.5 GB`) | `3× V100 NVLink @ 1,053 MHz` (`48 GB`, `PP-3`, `97.9%` VRAM) + `mtp.vxd` | **`187.24`** | `1,422` / `2,965` / **`3,528.2`** (`9.29 s`) | 48 GB tier (`h = 99.5%` w/ MTP) |
| **Uncensored `NL3-XXS`** (`2.96 bpw`, `46.5 GB`) | `4× V100 NVLink @ 1,053 MHz` (`64 GB`, `TP-4+EP-4`) + `mtp.vxd` | **`272.70`** *(c7)* | `4,512` / **`5,863.5`** / **`5,841.5`** (`5.61 s`) | `0` misses (`chain7c0.5`; `c3`: `257.67`) |
| **Base `NL3-CNY256`** (`3.55 bpw`, `55.5 GB`) | `4× V100 NVLink @ 1,053 MHz` · No-MTP / + `mtp.vxd` | `114.50` / **`295.50`** | — | **`2.58×`** (KO `264.0` / EN `335.5`) |
| **Base `NL3-CNY256`** (`3.55 bpw`, `55.5 GB`) | `4× V100 NVLink @ 1,053 MHz` · + `mtp.vxd` + **`vx-p6-ko-dflash2-gen3`** (`4+1`) | **`318.64`** | — | **`2.78×`** (KO **`290.7`** / EN `352.5`; `PIX 4+1`: `301.56`) |
| **Uncensored `NL3-CNY256`** (`3.55 bpw`, `55.5 GB`) | `4× V100 NVLink @ 1,053 MHz` · No-MTP / + `mtp.vxd` | `115.22` / **`297.48`** | `4,529` / **`5,884.3`** / **`5,850.1`** (`5.61 s`) | **`2.58×`** (KO `276.5`, `N=8` **`559.13`**) |
| **Uncensored `NL3-CNY256`** (`3.55 bpw`, `55.5 GB`) | `4× V100 NVLink @ 1,053 MHz` · + `mtp.vxd` + **`vx-p6-ko-dflash2-gen3`** (`4+1`) | **`315.47`** | — | **`2.74×`** (KO **`288.0`** / EN `348.7`; `PIX 4+1`: `276.16`) |
| **Uncensored Q4 `T4-IQ4XS-IQ4NL`** (`4.36 bpw`, `70.6 GB`) | `5× V100 @ 1,053 MHz` (`80 GB`, `Hybrid 1+4` / `PP-5`, `0` misses) + `mtp.vxd` | **`183.22`** / `165.92` | `2,532` / `4,094` / **`4,140.4`** (`7.92 s`) | **`2.08×`** vs `88.11` No-MTP (`PIX`: `174.15` Hyb, `4,127.2` 32K) |
| **Uncensored Q4 `NL4`** (`4.36 bpw`, `71.3 GB`) | `5× V100 @ 1,053 MHz` (`1 PIX x8 + 4 NV2`, `80 GB`, `PP-5` / `Hyb`, `0` misses) + `mtp.vxd` | **`173.58`** / `164.59` | `2,162` / `3,526` / **`3,680.2`** (`8.91 s`) | **`+7.7 tok/s`** faster than `T4` in `PP-5` |
| **Uncensored Q5 `T5-Q5K-Q51`** (`5.72 bpw`, `90.8 GB`) | `4× V100 NVLink @ 1,053 MHz` (`64 GB` RAM offload) + `mtp.vxd` | **`65.50`** | `380` / `720` / **`829.6`** (`39.5 s`) | AVX2 `Q5_K` `5.48×` offload |
| **Uncensored Q5 `T5-Q5K-Q51`** (`5.72 bpw`, `90.8 GB`) | **`6× V100 @ 1,053 MHz`** (`2 PIX x8 + 4 NV2`, **`96 GB`**, 99.1% VRAM) + `mtp.vxd` | **`151.89`** | `481` / `986` / **`1,185.5`** (`27.7 s`) | **`2.32×`** speedup vs `4×` (`64 GB`) |
| **Uncensored Q6 `T6-Q6K-Q80`** (`7.21 bpw`, `114.2 GB`) | `4× V100 NVLink @ 1,053 MHz` (`64 GB` RAM offload) + `mtp.vxd` | **`95.02`** | — | Lower pipeline hops than `6×` (`192 MB` grow margin) |
| **Uncensored Q6 `T6-Q6K-Q80`** (`7.21 bpw`, `114.2 GB`) | **`6× V100 @ 1,053 MHz`** (`2 PIX x8 + 4 NV2`, **`96 GB`** RAM offload) + `mtp.vxd` | **`87.28`** | `274` / `560` / **`659.9`** (`49.7 s`) | AVX2 `Q6_K` `11.96×` offload |
| **Uncensored `Q8_0`** (`8.50 bpw`, `133.7 GB`) | `4× V100 NVLink @ 1,053 MHz` (`64 GB` single-PLX uplink RAM offload) + `mtp.vxd` | **`78.69`** | `206` / `377` / — | Sharded `<20 GB/shard` + 2D `BF16` |
| **Uncensored `Q8_0`** (`8.50 bpw`, `176 GiB`) | `4× V100-16GB` (`PP-4`, multi-root `PCIe x8`, `877.5 MHz`) / `1×32G` / `1×16G` | **`88.14`** / `49.93` / `30.60` | 32K: **`742.3`** / `494.3` / `392.3` | Dedicated per-card PCIe root ports |
| **Uncensored `BF16`** (`16.00 bpw`, `251.5 GB`) | `4× V100 NVLink @ 1,053 MHz` (`64 GB` VRAM + RAM offload) + `mtp.vxd` | **`32.29`** | `171.9` / `271.9` / **`333.6`** (`98.3 s`) | Full 16-bit (`DN4<T_BF16>` + `T64` + AVX2 `8.58 GB/s`) |

> **v0.1.3 High-Bit AVX2 Offload Microbenchmark (Single EPYC Core, Bit-Exact `max_abs = 0.000e+00`)**: `Q4_K` `365.3 → 49.0 μs` (**`7.46×`**), `Q5_K` `387.3 → 70.7 μs` (**`5.48×`**), `Q6_K` `704.5 → 58.9 μs` (**`11.96×`**); `Q8_0` `85.8 μs` (`4.06 GB/s/core`); `BF16` `76.4 μs` (`8.58 GB/s/core`).

#### 4. Verified Multi-Topology Volta (`sm_70`) Roofline Matrix (`1×` through `6× V100`, Zero-Flag `--stages auto`)

| Topology | Parallelism / Mode | Single-User MTP (`tok/s`) | 32K S4 Prefill (`pf_hi`, `tok/s`) | Concurrent `N=8` Serving (`tok/s`) |
|---|---|---:|---:|---:|
| **`1× V100-16GB`** (`NL3-CNY256`, `877.5 MHz`) | `VR` RAM offload | `96.1` | `1,449` | — |
| **`1× V100-32GB`** (`NL3-CNY256`, `877.5 MHz`) | `VR` RAM offload | `102.4` | `1,436` | `135.3` |
| **`2× V100-16GB` Pure-PCIe** (`877.5 MHz`) | `PP-2` (2-lane offload) | `130.7` | `2,249` | `160.1` (`N=4` `172.4`) |
| **`16+32 GB` Asymmetric Pure-PCIe** (`877.5 MHz`) | `PP-2` (2-lane offload) | `131.5` | — | `211.1` (`N=4` `216.4`) |
| **`16+16+32 GB` Non-NVLink** *(strict `AMD-Vi`, `877.5 MHz`)* | `PP-3` (2-lane, `H2D 0 B`, `0` IOMMU faults) | `156.5` (`163.59` 1L) | `2,667` | **`329.7`** (forced 2L `334.7`, TTFT `704 ms`) |
| **`3× V100-16GB` NVLink** (`NL3-XXS`, `48 GB`) | `PP-3` (`~98%` VRAM w/ MTP) | **`187.24`** (`@1053`) | **`3,528.2`** (`@1053`; `877.5`: `3,052`) | `187.5` (`N=4` `209.9`, forced 2L `200.0`) |
| **`4× V100-16GB` Pure-PCIe** *(single switch, `877.5 MHz`)* | `TP-4+EP-4` Host-L3 AllReduce | `226.96` (`FP16` `243.13`) | `1,757.2` (4K `2,055.5`) | `405.60` (`FP16` **`466.56`**) |
| **`4× V100-16GB` Cross-NUMA `SYS`** (`877.5 MHz`) | `TP-4+EP-4` Host-L3 AllReduce | `187.18` (`FP16` `232.52`) | — | `411.99` |
| **`4× V100-16GB` NVLink 2.0** (`NL3-CNY256`) | `TP-4+EP-4` direct P2P (`64K`: `2,904.6`) | `281.71` (`@1053`: **`297.48`**) | `5,437` (`@1053`: **`5,850.1`**) | `527.8` (`@1053`: **`559.13`**, Radix `4.94×` warm) |
| **`4× V100-16GB` Dual Island** (`NL3-CNY256 @ 1,053 MHz`) | `Dual TP-2 -> TP-2` (`27@2+2`, `0` misses) | **`231.85`** *(greedy `S1==S2`)* | 4K hilo **`2,516.4`** (`1.63 s`) | Multi-group Hybrid S4 + L1 wavefront |
| **`5× V100-16GB`** (`1 PIX + 4 NVLink`, `Q4 T4/NL4 @ 1,053 MHz`) | `Hybrid 1+4` / `PP-5` (`0` misses) | **`183.22`** (`NL4 PP-5`: `173.58`) | **`4,140.4`** (Hyb hilo **`2,281.0`**) | `vx serve` `N=4` SSE + Radix **`5.99×`** warm |
| **`6× V100-16GB`** (`2 PIX x8 + 4 NVLink`, `96 GB`, `@ 1,053 MHz`) | `PP-6` (`T5` 99.1% VRAM / `T6` offload) | **`151.89`** (`T5`) · **`87.28`** (`T6`) | **`1,185.5`** (`T5`) · **`659.9`** (`T6`) | — |

---

### Quickstart, Requirements & Limitations

#### 1. Model & 3-Tier Memory Regimes
- **Supported Model Architecture**: **Qwen3.8-Flash-Next** GGUF v2/v3 shards (`general.architecture == "qwen4exp"` only; other GGUF architectures are rejected with an explicit error). Supports all 30+ GGUF formats across **`1.5–16 bpw`**: from compact `46.5–55.5 GB` 3-bit (`NL3-XXS`, `NL3-CNY256`, `IQ3_*`) through `70.6 GB` 4-bit (`T4-IQ4XS-IQ4NL`, `NL4`), `90.8–114.2 GB` 5–7-bit (`T5-Q5K-Q51`, `T6-Q6K-Q80`), `133.7 GB` 8-bit (`Q8_0`), up to `~251 GB` 16-bit (`BF16`/`F16`), plus `28.8 GB` RAM-resident PLE.
- **3-Tier Memory Regimes**:
  - **`V` (All-VRAM)**: Aggregate V100 VRAM fits all routed experts + dense layers + KV cache (e.g., `3×16 GB = 48 GB` for `NL3-XXS`, `4×16 GB` or `16+16+32 GB = 64 GB` for `NL3-CNY256`, `5×16 GB = 80 GB` for 4-bit `T4`/`NL4`, or `4×32 GB = 128 GB` for `T5`/`T6`).
  - **`VR` (VRAM + Pinned Host RAM)**: Single or multi-V100 paired with pinned NUMA host RAM (e.g., `1×16/32 GB` running `NL3`/`T4`/`Q8_0`, or `4×16 GB` running `T5`/`T6`/`Q8_0`/`BF16` with zero GPU OOM; pinned via `cudaHostRegister`, falling back automatically to 256 MB chunked `cudaHostAlloc` where page locking is restricted).
  - **`VRS` (VRAM + RAM + NVMe/SATA SSD)**: Low-RAM setups streaming cold experts directly from NVMe/SATA SSD via per-thread Linux `io_uring` (with automatic `pread` pool fallback under strict `seccomp`). Live SSD offloading rejects rotational HDDs by default unless `--allow-hdd` is explicitly passed.
- **Default Serving Slots × Context Length**: Automatically sized by VRAM tier (`< 7 GB -> 1 × 4096`, `7..13 GB -> 2 × 4096`, `>= 13 GB -> up to 8 × 8192` via the KV/offload slope solver; override with `--slots` and `--ctx`).
- **Bundled Assets & Drafter Discovery**:
  - `assets/qwen38fn_popularity.txt` (`24,560` non-zero routed expert counts across `48 × 512 = 24,576` experts) and `assets/qwen38fn_vocab64k_ids.txt` (top `65,536` token IDs for compact `.vxd` head projection) are bundled and auto-detected from the build or `cmake --install` prefix (`share/voltaxceed/assets/`). Set `VX_ASSETS_DIR` if relocating standalone binaries.
  - `.vxd` drafter lookup order: `--drafter <file.vxd>`, `VX_DRAFTER`, then `mtp.vxd`, `qwen38fn_mtp.vxd`, and `qwen38fn-mtp-q8dense-iq4nl-q4khead.vxd` inside the model directory.

#### 2. Optional 2-Step Speculative MTP Drafter Setup (When Not Using Pre-Bundled `mtp.vxd`)
Every `karwin7664` model repository above already includes the optimal universal `mtp.vxd` (`1.89 GB`). If you use a third-party `qwen4exp` GGUF without `mtp.vxd`, you can build one directly (`~5.21 GB` raw BF16 download $\rightarrow$ compact `.vxd`; requires Python 3.8+, verifies all 31 files against pinned `de4b8e4d` SHA-256 digests):

```bash
# 1. Download the 31 BF16 MTP drafter tensors from Hugging Face (SHA-256 verified, resumable)
./build-volta/vx fetch-mtp ./mtp_raw [--yes] [--conns 4]

# 2. Convert & bind against your local Qwen3.8-Flash-Next GGUF shard
./build-volta/vx-spec convert --mtp ./mtp_raw --model /path/to/Qwen3.8-Flash-Next.gguf --out mtp.vxd
```

#### 3. Run Interactive Chat or the HTTP Server
```bash
# Inspect V100 hardware probe & planned 3-tier memory budget
./build-volta/vx probe
./build-volta/vx plan /path/to/VX-P6-Uncensored-NL3-CNY256-00001-of-00004.gguf --notice

# Interactive terminal chat (auto-detects mtp.vxd in the model folder)
./build-volta/vx chat /path/to/VX-P6-Uncensored-NL3-CNY256-00001-of-00004.gguf --stages auto

# OpenAI & Ollama-compatible HTTP server on 127.0.0.1:8080
./build-volta/vx serve /path/to/VX-P6-Uncensored-NL3-CNY256-00001-of-00004.gguf --stages auto --host 127.0.0.1 --port 8080
```

#### 4. Platform Scope & Security Notes
- **Volta `sm_70` Linux-Only Scope**: Requires Linux `x86_64` (`AVX2`), **CUDA 12.8 / 12.9**, and the **NVIDIA proprietary kernel driver (`< R590`)** (`nvidia-open` does not support Volta, and NVIDIA removed `sm_70` in CUDA 13.x).
- **Multi-GPU Verification**: Physical hardware verified across `1×` (`16/32 GB`), `2×` (`PP-2`/`TP-2`), `3×` non-NVLink `16+16+32 GB` (strict `AMD-Vi` IOMMU), `3×` NVLink, `4×` NVLink 2.0 & Pure-PCIe (single-switch and Cross-NUMA `SYS`) `TP-4+EP-4`, `5×` (`Auto-Hybrid 1+4` & `PP-5`), and `6×` (`2 PIX x8 + 4 NVLink`, `96 GB` single-NUMA PEX8796). Multi-island NVLink + mixed-PCIe topologies (`Dual TP-4 -> TP-4`, `Dual TP-4 -> TP-2`, `1PP + Dual TP-2 -> TP-2`, `32G+16G+NV4`), `K = 8` (`DGX-1` `8× V100` `NV8`), and `K > 48` `DP × PP` are verified in `vx sim` / `ctest` (`PASS 33`) and 60-case topology simulation.
- **HTTP Loopback Security (`403` / `415`)**: When bound to `127.0.0.1` without `--api-key`, `vx serve` rejects non-loopback `Host` headers (`403`), cross-origin browser `Origin` headers (`403`), and non-JSON `POST` `Content-Type` headers (`415`) to block DNS rebinding and CSRF. Behind Docker UIs (e.g., Open WebUI) or reverse proxies, pass `--api-key <secret>` (or `VX_API_KEY`); for browser apps, also set `--cors-allow-origin <origin>`.

---

### Precision Modes & Default-On Lossy Optimizations

VoltaXceed separates numerical precision into three explicit modes (`--mode default|reproducible|exact`) and prints all active lossy optimizations in the startup banner (`vx plan --notice`, `vx serve`, `vx chat`):

- **`--mode default` *(Default — Speed Mode with Quality-Gated Lossy Optimizations)***:
  - Enables lossy approximations verified against the CPU FP32 reference on Volta `sm_70` (~6,400 positions, compared against the `--mode exact` threshold of $\text{KL} \le 0.001$):
    - `FP16` KV cache (`KL = 0.00678`), `pf_gdn_gch` chunked FP16-state GDN prefill recurrence with FP32 overflow fallback (`KL = 0.01233`), `hc_q8` INT8 Hyper-Connection state mixing (`KL = 0.0266`), `h6_combine_u` fused MoE combine + Hyper-Connection decoder (`KL = 0.00043..0.00067` across $R = 1..8$), and `hc3` INT8-activation grouped MoE experts on `IQ2_*`/`IQ3_*`/`NL3` (`KL = 0.0436`; `Q8_0` via `VX_HC3_Q8=1` and `IQ4_XS`/`Q4_K` via `VX_HC3_IQ4_Q4K=1` are OFF by default).
    - Non-resident cold-expert window tail-skip `q2_r7` when offloading (`fv < 0.98`, `KL = 0.0556`; automatically disabled when all experts fit in VRAM).
    - `cpu-act-q8` host AVX2 INT8 activations for `IQ`-family routed experts on `<= 20 GiB`, SSD-tier, or narrow-link (`<= 4.5 GB/s`) offloading (`KL = 0.0164`; `Q8_0`/`IQ4_NL` gate-up stays FP32 unless `VX_CPU_Q8_B32=1` with `--opt-in cpu-act-q8` in non-reproducible `--mode default`).
    - `s3_tail_depth_r6` tree-depth cold-miss pruning strictly on non-tier `13..20 GiB` cards with `0.15 <= fv < 0.38` (`KL = 0.0740`) and `q2_live_r7` SSD demand-miss tail-skip (`KL = 0.0459`).
  - **Short-Prefill `CertainChain` Routing**: Active only in non-reproducible `--mode default` (bypassed in `--mode reproducible` / `--mode exact` in favor of S4 whenever S4 is available). Non-SSD RAM offloading auto-calibrates in `32..256` from the S4 vs. decode-window miss crossover (override via `VX_PF_SHORT_MAX=<N>`); SSD-tier (`ssd_only > 0.01`) defaults to `32`; all-VRAM `TP+EP`/`Hybrid` uses `VX_PF_TPEP_SHORT_MAX` (default `256`); all-VRAM single-GPU/`PP` uses S4 at `pos == 0` without `ws_lend` (or up to `256` when `ws_lend` is active or `pos > 0`). Scheduler short-first preemption stays capped at `<= 64` tokens.
  - **Speculative Verification & Multi-Request Depth Rules**:
    - In `Mode::Default` unshaped greedy decoding (`temperature = 0`, no output grammar enforced), quality-gated relaxed greedy acceptance (`relax`, `R=0.30, prose=0.10`) is **Default-ON** across `vx serve`, `vx chat`, `vx bench`, and `vx-spec` (`vx-spec bench --arms|--arm|--verify` disables `relax` unless `--relax` is passed). Automatically disabled when `temperature > 0`, when output grammar is enforced (`json_schema`, `json_object`, GBNF, or forced `tool_choice`), or in `--mode exact` / `--mode reproducible`. Opt out via `--no-relax`, `--relax 0`, `--disable relax`, `VX_DEFAULT_RELAX=0`, or per-request `"vx_relax": 0`.
    - Under concurrent decoding: `TP+EP` full-VRAM caps `2..4` active decoders to `<= 3` draft nodes and `>= 5` to `<= 1` draft node; non-`TP+EP` single-lane (`residency >= 0.45`) caps `3..4` decoders to `<= 1` and `>= 5` to `0` by default (or `<= 1` for `5..8` with `VX_SERVE_MULTI_SPEC=1` when non-tier `residency >= 0.80`); 2-lane `PP` offloading (`residency < 0.999`) caps `>= 3` decoders per lane (`>= 5` total across 2 lanes) to `0` by default (`VX_SERVE_MULTI_SPEC=1` unlocks `<= 1` for `3..4` per lane / `5..8` total when `residency >= 0.80` and `rows >= 8`); low-residency offloading (`residency < 0.45`) caps `>= 3` decoders to `0` even with `VX_SERVE_MULTI_SPEC=1`. (`VX_SCHED_MULTI_MODE=0` disables only scheduler-side fair-share capping, not `SpecEngine`'s runtime depth cap.)
    - Opt-in lossy features (`OFF` by default, rejected in `exact`/`reproducible`): `--opt-in kv_int8` (with `--kv i8`), `--opt-in kv_k32`, `--opt-in gdn-fp16` (enables FP16 GDN state compression in non-reproducible `default` mode; `VX_GDN_STATE_FP16=1` requires `--opt-in gdn-fp16` and is rejected standalone, while `VX_GDN_STATE_FP16=0` forces it off), `--opt-in tail-vram`, and `--opt-in pf_hi`; `--opt-in relax` additionally lifts the `0.30` floor for aggressive per-request `"vx_relax"` / `--relax` thresholds.
- **`--mode reproducible` *(Bitwise Reproducible Mode)***:
  - Disables runtime autotuning, online drift replanning, and dynamic CPU/GPU work-stealing races; defaults speculative draft depth to `0` and enforces fixed R-bucket batch-invariant reduction order.
- **`--mode exact` *(Reference-Verified Lossless Mode on Volta `sm_70`)***:
  - Forces full **FP32 KV cache** (rejecting lossy `--kv` / `VX_KV_DTYPE` overrides), disables all lossy features, and selects **only** `(op, format)` kernel entries certified `Precision::Exact` ($\text{KL} \le 0.001$ on `sm_70`: `gemv` 10 formats [`Q6_K`, `BF16`, `F32`, `Q2_0`, `IQ3_S`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q8_0`, `IQ4_NL`], `pf_gemm_hilo` 14 GGUF formats [`F32`, `BF16`, `Q8_0`, `IQ4_NL`, `Q2_0`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`] + `NL3_32`/`NL3_8` and 3 `_L4` packed formats, `expert_gate_up` 9 formats [`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q8_0`, `NL3_32`, `NL3_8`], `expert_down` 3 [`IQ4_NL`, `Q2_0`, `Q8_0`], and `AVX2` host CPU `s3_cpu_gu` 9 / `s3_cpu_down` 3). Remaining `Precision::Unverified` formats require `--verify` in `--mode exact`.

---

### Key Architectural Features

- **Volta `sm_70` Tensor Core & High-Bit Kernel Suite (`src/arch/volta/`, `src/kern/`)**:
  - Hand-tuned `mma.sync.aligned.m8n8k4` FP16 Tensor Core kernels (`hc_tc_volta.cuh`, `l1x_tc2_volta.cuh`, `arch_tc2_table.cuh`) tailored to V100's 80 SMs and 48/96 KB shared-memory banks.
  - `T64` shared-unpack dynamic-`NB` MoE prefill (`arch_pf_gemm_hook.cuh`) spanning `NL3`/`NL4`, `IQ2_*`/`IQ3_*`, `IQ4_XS`/`IQ4_NL`, `Q2_0`, `Q5_0`, `Q6_K`, `Q8_0`, `MXFP4`, `NVFP4`, `BF16`, and `F16`, plus v4 `DN4` down-projection (`IQ4_NL`..`Q8_0`, `BF16`, `F16`).
- **3-Tier Moving Market (`VRAM <-> RAM <-> SSD`, `src/offload/`, `src/tier/`)**:
  - Unified value-based memory market pricing every VRAM, pinned RAM, and SSD slot by critical-path time saved per window, with zero-writeback clean eviction (`VX_S3_ZERO_WRITEBACK=1`) and popularity-sorted static exclusive placement.
  - **NUMA-Local AVX2 Host Offload (`src/offload/cpu_kernels.cpp`)**: Splits MoE misses between NUMA-local AVX2 CPU worker queues (including v0.1.3 bit-exact inline `Q4_K`/`Q5_K`/`Q6_K` plus `Q8_0`/`BF16` & `IQ`-family INT8 lanes) and asynchronous PCIe H2D pulls.
  - **Linux Storage Tier (`src/tier/`)**: Parallel slab unpacking, adjacent read coalescing, per-thread Linux `io_uring` (with `pread` fallback under `seccomp`), optional runtime `dlopen("libcufile.so")` GDS, and multi-NVMe striping.
- **Speculative Decoding (`src/spec/`) & Chunked Prefill (`src/prefill/`)**:
  - Dynamic MTP candidate tree construction + optional Linux `4+1` DFlash2 block-16 early-tap streaming and `T1`-conditioned DMTP parallel continuation drafters (with S4 5-layer tap capture `VX_DFLASH2_S4_PREFILL=1` and `VX_DMTP_BATCH_MIN_CAP=4` auto-fallback), token recycling, prose N-gram matching, zero-copy frontier commit, GPU device sampling (greedy, temperature, top-p, top-k, min-p, penalties, DRY, `logit_bias`, GBNF/JSON schema masks).
  - Layer-ordered S4 chunked prefill across all 30+ GGUF formats (single-GPU, `PP`, `TP+EP`, and arbitrary multi-group `Hybrid` `StageGroup` chains with zero deferred reservation on tight cards), chunked Tensor Core GDN recurrent prefill (`pf_gdn_gch6` with lossless FP32 overflow fallback), 128K split-select QSA indexing, idle workspace lending (`ws_lend`), and decode-interleaved prefill (`VX_PREFILL_INTERLEAVE=1`).
- **Zero-Flag Multi-GPU Parallelism (`src/multi/`, `--stages auto`)**:
  - Startup link/NUMA probing (NVML remote-PCI NVLink island disambiguation + measured P2P bandwidth, cached per hardware and CPU-affinity mask fingerprint) extracts maximal NVLink cliques across the full GPU pool and automatically selects: full-VRAM **`TP+EP`** on `K ∈ {2, 4, 8}` NVLink 2.0 (`>= 50 GB/s`, direct P2P) and `K ∈ {2, 4}` Pure-PCIe (`>= 6 GB/s`, Multi-SM Zero-Bounce Host-L3 AllReduce + True-NUMA `mmap + mbind + cudaHostRegister` + zero PCIe P2P DMA for strict `AMD-Vi`/`VT-d` IOMMU); multi-island **`Dual TP+EP`** and **`Auto-Hybrid`** chains (`StageGroup` sequences such as `TP-4 -> TP-4`, `TP-4 -> TP-2`, `PP + TP-4`, and `PP + Dual TP-2 -> TP-2` with group-level L1 wavefront overlap, full Hybrid S4 chunked prefill, and explicit `--parallel hybrid --split CUTS@G0+G1+...` control); headroom-aware **`PP`** with async 2-lane concurrent serving (`VX_PP_LANES`) and automatic largest-VRAM terminal placement (`16+16+32 GB`); plus NVLink-island-preserving **`--replicas N`** DP partitioning.
- **OpenAI & Ollama HTTP Server (`src/serve/`)**:
  - Endpoints `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/status`, `/health` (`503` on device fault), `/v1/cancel`, `/v1/sleep`, `/v1/wake`, `/tokenize`, `/detokenize`, Ollama `/api/chat`, `/api/generate`, `/api/tags`, `/api/version`, `/api/ps`, `/api/show`, `<tool_call>` parsing, `<think>...</think>` separation, CoW paged KV admission control, CoW radix prefix caching & multi-rank snapshots across single-GPU, `PP`, `TP+EP`, and `Hybrid` modes, and idle sleep/wake (`vx ctl sleep|wake`).

---

### Build Instructions (Linux `x86_64` · Volta `sm_70` · CUDA 12.8 / 12.9)

#### Prerequisites
- **CMake**: `>= 3.24` (Ninja recommended: `-G Ninja`)
- **CUDA Toolkit**: **CUDA 12.8 or CUDA 12.9** (static `cudart`, zero compile-time cuBLAS/cuDNN/CUTLASS link dependencies; optional runtime `dlopen` of `libcublas.so.12` via `VX_CUBLAS_LIB` for accelerated dense prefill GEMM with automatic fallback to built-in Volta Tensor Core kernels). *NVIDIA dropped `sm_70` in CUDA 13.x.*
- **NVIDIA Driver**: Linux `>= 525.60.13` and `< R590` using the **NVIDIA proprietary kernel module** (`nvidia-open` does not support Volta; pass `--ignore-driver` to bypass version checks if needed).
- **C++20 Host Compiler**: `GCC 13–14` or `Clang 17–19`. On distributions shipping GCC 15+ by default (Ubuntu 25.10+, Fedora 42+, Arch), install `g++-14` (or `clang++-19`) and pass both compiler flags explicitly:
  ```bash
  cmake -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14
  ```

#### 1. Standard Volta `sm_70` Release Build (Default)
`cmake/fork_default.cmake` automatically sets `CX_ARCH_PACK=volta` and `CX_CUDA_ARCH=70-real` (pure `sm_70` SASS for Tesla V100 / Titan V):

```bash
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-volta -j
# Optional install (installs binaries to <prefix>/bin and assets/scripts to <prefix>/share/voltaxceed)
cmake --install build-volta --prefix /opt/voltaxceed
```

Built executables: **`vx`** (unified CLI, chat, planner, simulator, and HTTP server), **`vx-serve`** (standalone HTTP/CLI server), and subsystem drivers **`vx-spec`**, **`vx-tier`**, and **`vx-prefill`**. Pass `-DVX_WERROR=ON` to enforce zero C++ compiler warnings (`-Werror` / `/WX`), or `-DCX_ENABLE_DFLASH2=OFF` to omit the optional DFlash2 plugin.

#### 2. Host-Only Build Without CUDA (`-DVX_CUDA=OFF`)
To run unit tests (`ctest`, `9/9`), the deterministic policy simulator (`vx sim`), GGUF inspection (`vx inspect`), hypothetical memory planning (`vx plan --cards ...`), or mock-backend HTTP server tests (`vx serve --backend mock`) without a GPU:

```bash
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
./build-host/vx sim
```

---

### CLI Command Reference

| Command | Description & Self-Contained Example |
| :--- | :--- |
| **`vx probe`** | Probes V100 GPUs, VRAM, NUMA/CPU topology, host RAM bandwidth curve, PCIe H2D/D2H & GPU HBM bandwidth, and P2P/NVLink 2.0/PLX topology.<br>`./build-volta/vx probe [--remeasure] [--no-mem] [--no-link] [--json probe.json]` |
| **`vx plan`** | Computes the 3-tier memory ledger (`V` / `VR` / `VRS`), expert residency, hit rate $h(f)$, and startup notice for installed hardware (`--notice`) or a hypothetical Volta rig (`--cards`, `--ram`).<br>`./build-volta/vx plan <model.gguf> [--ctx 8192] [--slots 8] [--kv f16\|k32\|f32\|i8] [--notice]`<br>`./build-volta/vx plan <model.gguf> --cards 16,16,32 --ram 128 --ctx 8192` |
| **`vx sim`** | Runs the deterministic planner & budget invariant suite across single/multi-GPU, asymmetric, and narrow-link configurations (`CUDA` and `-DVX_CUDA=OFF`).<br>`./build-volta/vx sim` |
| **`vx chat`** | Interactive terminal chat—directly on the V100 GPU(s) (defaults to 1 slot to maximize expert cache) or attached to a `vx serve` daemon.<br>`./build-volta/vx chat <model.gguf> [--drafter mtp.vxd] [--stages auto] [--max-tokens 1024] [--no-think]`<br>`./build-volta/vx chat --url http://127.0.0.1:8080/v1` |
| **`vx serve`** | Starts the OpenAI & Ollama-compatible HTTP server (`< 7 GB -> 1×4096`, `7..13 GB -> 2×4096`, `>= 13 GB -> up to 8×8192` by default).<br>`./build-volta/vx serve <model.gguf> [--drafter mtp.vxd] [--host 127.0.0.1] [--port 8080] [--api-key SECRET] [--cors-allow-origin http://localhost:3000] [--stages auto] [--ctx 8192]` |
| **`vx bench`** | Runs multi-request serving benchmarks (`relax` `R=0.30, prose=0.10` default-on in unshaped greedy `default` mode; pass `--no-relax` for lossless greedy, or `--backend mock` for GPU-free tests).<br>`./build-volta/vx bench <model.gguf> [--drafter mtp.vxd] --set prompts.json [--n 1,2,4,8] [--max-tokens 128] [--out results.json]` |
| **`vx run`** | Low-level token-ID file runner (`int32` token IDs), CPU FP32 KL verification (`--kl-ref`), and batch-invariance check.<br>`./build-volta/vx run <model.gguf> --prompts p1.tok [--gen 64] [--bench 128] [--timing] [--check-invariance]` |
| **`vx gpu-kcheck`** | Verifies dequantization, 4 runtime KV modes, multi-step GDN, router synchronization, and GEMV accuracy across all 30+ formats against CPU FP32/FP64 references.<br>`./build-volta/vx gpu-kcheck <model.gguf> [--device 0] [--rows 64] [--timing]` |
| **`vx stage-plan`**<br>**`vx stage-trial`** | Inspects or benchmarks multi-GPU pipeline layer-split candidates.<br>`./build-volta/vx stage-plan <model.gguf> (--cards 0,1 \| --what-if 16x8,32x8)`<br>`./build-volta/vx stage-trial <model.gguf> --cards 0,1 --prompts p1.tok --bench 32` |
| **`vx inspect`** | Validates GGUF shard layout, tensor bindings, layer pattern (`GDN` vs. `QSA`), and byte breakdown.<br>`./build-volta/vx inspect <model.gguf> [--json inspect.json]` |
| **`vx ctl`** | Controls a running `vx serve` daemon (`status`, `sleep`, `wake`, `cancel <id>`).<br>`./build-volta/vx ctl status [--url http://127.0.0.1:8080]` |
| **`vx fetch-mtp`** | Downloads the 31 BF16 MTP drafter tensors (`~5.21 GB`) from Hugging Face (pinned `de4b8e4d` SHA-256 verified), ready for `vx-spec convert`.<br>`./build-volta/vx fetch-mtp ./mtp_raw [--yes] [--conns 4]` |

---

### Runtime Tuning Flags & Environment Variables

#### Key CLI Flags
- **`--stages auto`** *(or `--stages 0,1,...`, `--split auto|B1,B2,...|CUTS@G0+G1+...`, `--parallel auto|pp|tp_ep|hybrid`, `--stage-link auto|p2p|host`, `--replicas auto|N`)*:
  Automatically plans single-GPU offloading, full-VRAM `TP+EP` (NVLink 2.0 or Pure-PCIe Host-L3), multi-island `Dual TP+EP` / clique-aware `Auto-Hybrid` chains (or explicit `--parallel hybrid --split 24@4+4` / `10,29@1+2+2`), headroom-aware `PP` (with strict-IOMMU host staging and largest-VRAM terminal placement), and NVLink-island-preserving DP replicas (`--replicas N`).
- **`--kv f16|k32|f32|i8|auto`**:
  Selects runtime KV cache precision (`f16` default; `k32` opt-in FP32 K + FP16 V; `f32` lossless, enforced in `--mode exact`; `i8` requires `--mode default --opt-in kv_int8`).
- **`--api-key <key>`** & **`--cors-allow-origin <origin>`**:
  Configures Bearer/API-key authentication (required for non-loopback `--host` and proxy `Host` headers) and CORS `Access-Control-Allow-Origin`.
- **`--expert-ram-gb <GB>`** & **`--expert-vram-gb <GB>`**:
  Caps the host pinned RAM pool or GPU VRAM cache for routed MoE experts (`-1` = automatic sizing).
- **`--max-context <tokens>`** *(or `--ctx <tokens>`)*:
  Sets per-slot maximum context length (`VX_AUTO_MAX_CONTEXT=1` clamps automatically to fit VRAM).
- **`--track-opt s3:auto_policy=2`** *(and `s3:` options)*:
  Controls offloading policy (`s3:cpus=0-7;policy=waterfill;pf_slots=1;cross_node=0`).
- **`--no-relax`**, **`--disable <name>`**, & **`--opt-in <feature>`**:
  Opts out of default-on greedy `relax`, disables individual kernel/lossy entries (e.g., `--disable tail-depth-r6`, `--disable cpu-act-q8`), or enables opt-in features (`--opt-in kv_int8`, `--opt-in kv_k32`, `--opt-in gdn-fp16`, `--opt-in tail-vram`, `--opt-in pf_hi`, `--opt-in relax`).

#### Key Environment Variables
| Variable | Default | Description |
| :--- | :--- | :--- |
| **`VX_DEFAULT_RELAX`** | `1` | `0` disables default-on greedy `relax` (`--no-relax`); non-zero keeps default-on greedy `relax` (`R=0.30, prose=0.10`) in unshaped greedy `default` mode. |
| **`VX_L1_PW`** | `auto` (`1` on `PP-2+` / multi-group `Hybrid`) | Multi-GPU **L1 Pipeline Wavefront** mode (`0` = serialized stages, `1` = overlapped wavefront across stages). |
| **`VX_PP_LANES`** | `1` *(auto-probed in `default`)* | Async **2-lane `PP` concurrent serving** (`1` = overlap `Stage 0..N-2` and drafter behind `Stage N-1` for `N >= 2` with automatic 1L/2L contention probing; `0` = disable; OFF in `reproducible`/`exact`). |
| **`VX_AUTO_TP_EP`** | `1` | Enables zero-flag automatic `TP+EP`, multi-island `Dual TP+EP`, and clique-aware `Hybrid` selection under `--stages auto --parallel auto` for NVLink (`K ∈ {2,4,8}`) and Pure-PCIe (`K ∈ {2,4}`, `>= 6 GB/s`) topologies (`0` = stay on `PP`). |
| **`VX_TP_HOST_FP16`** | `0` | Pure-PCIe Host-L3 AllReduce wire precision (`0` = lossless FP32 default; `2` = FP16 D2H/FP32 H2D; `1` = Full FP16 wire reaching ~86–90% of NVLink throughput on shared Gen3 x16 switches). |
| **`VX_CUBLAS_LIB`** | *(auto-detect)* | Optional explicit path to `libcublas.so.12` (otherwise resolved via `LD_LIBRARY_PATH` / ELF `RUNPATH` / `ld.so.cache`, `CUDA_HOME`/`CUDA_PATH`/`CUDAToolkit_ROOT`, `/usr/local/cuda/lib64`, and the `dladdr(&cudaGetDevice)` directory — executable directory under static `cudart`, or `libcudart` directory if dynamically linked). |
| **`VX_PIPE_ALLVRAM_CHAIN3`** | `1` | Keeps 3-token chain speculation on high-residency (`fv >= 0.85`) multi-GPU pipelines (`0` = disable). |
| **`VX_PF_SHORT_MAX`** | *(auto: `32..256` RAM offload, `32` SSD tier, `256` all-VRAM `ws_lend`/`pos>0`)* | Maximum prompt token length routed as a `CertainChain` on the decode graph in non-reproducible `--mode default` before switching to S4 chunked prefill (bypassed in `--mode reproducible`/`--mode exact` when S4 is available; all-VRAM `TP+EP`/`Hybrid` uses `VX_PF_TPEP_SHORT_MAX`, default `256`; `VX_AUTO_PF_SHORT_CAP=0` applies only to direct `SpecEngine`/`vx-spec` when `pf_short_max` is unset — use `VX_PF_SHORT_MAX=32` in `vx serve`). |
| **`VX_PF_F32_TC`** | `0` | Opt-in `Unverified` 22-bit Tensor Core prefill/multi-row GEMM for `F32` 2D weights (`1` requires `default` mode with `--verify`; off in `exact`/`reproducible`). |
| **`VX_S3`** | *(empty)* | Environment equivalent of `--track-opt s3:...` (e.g., `VX_S3="auto_policy=2;cpus=0-7"`). |
| **`VX_S3_CROSS_NUMA`** | `0` | Keeps CPU workers on the V100's primary local NUMA node by default (`1` = expand across sibling nodes on the same CPU socket). |
| **`VX_CPU_ISA`** | `auto` (`avx2`) | Host CPU expert kernel ISA for FP32 and INT8 offload lanes (`avx2`, `scalar`, or opt-in `avxvnni`, `avx512vnni`, `avx512` on supported CPUs). |
| **`VX_DRAFTER`** / **`VX_POPULARITY`** / **`VX_ASSETS_DIR`** | *(auto-detect)* | Default paths to `.vxd` MTP drafter, expert popularity profile, or relocated `assets/` directory. |
| **`VX_DFLASH2_MODEL`** / **`VX_DFLASH2_VOCAB`** / **`VX_DFLASH2_DEVICE`** | *(unset)* | Path to DFlash2 or DMTP model directory (DMTP auto-detected via `mtp_prefix_conditioner`), 64K vocab file, and auxiliary V100 device index for `4+1` hybrid decoding. |
| **`VX_DFLASH2_S4_PREFILL`** | `1` | Captures 5-layer (`L5/15/25/35/45`) DFlash2/DMTP context taps directly during Tensor-Core S4 chunked prefill (`0` = fall back to `CertainChain` prefill; `12K` TTFT `4.46×` faster). |
| **`VX_DMTP_BATCH_MIN_CAP`** | `4` | Minimum per-request draft budget for `N > 1` multi-slot batched DMTP; automatically falls back to Native MTP with zero D2H/ingest overhead when `cap < 4` (e.g., `N >= 4`). |
| **`VX_DMTP_MIN_T1_P`** / **`VX_DMTP_MIN_T1_P_RELAX`** | `0.55` / `0.40` | Native MTP `T1` confidence gate below which DMTP defers to sequential MTP passes (`VX_DMTP_FULL=1` emits full `B-2` block; `VX_DMTP_P2P=1`, `VX_DMTP_EARLY_KICK=1`, `VX_DMTP_BUCKET_COST=1` default ON). |
| **`VX_POP_AUTOCACHE`** | `0` | When `1`, saves a 30-day EWMA observed-routing popularity cache under `VX_PROBE_CACHE_DIR` on clean exit. |
| **`VX_KV_DTYPE`** | *(unset)* (`f16`; `exact`=`f32`) | Runtime KV cache precision (`f16`, `k32`, `f32`, `i8`, or `auto`). |
| **`VX_GDN_STATE_FP16`** | `0` | Opt-in IEEE `fp16` compression for scratch, snapshot, and radix-cached GDN recurrent states: enable via `--opt-in gdn-fp16` in non-reproducible `default` mode (`1` requires `--opt-in gdn-fp16` and is rejected standalone; `0` forces off). |
| **`VX_SERVE_MULTI_SPEC`** | `0` | Set `1` to opt into `<= 1` draft node for `5..8` concurrent single-lane decoders when non-tier `residency >= 0.80` (or `3..4` decoders per lane / `5..8` total on 2-lane `PP` offloading when `residency >= 0.80` and `rows >= 8`; `residency < 0.45` stays `0` for `>= 3` decoders; `VX_SCHED_MULTI_MODE=0` disables only scheduler-side fair-share capping). |
| **`VX_AUTO_KV_BUDGET`** | `1` | Sizes default serving slots and context length using the attention HBM + offloading slope solver (`0` = static tier defaults). |
| **`VX_STARTUP_TRIAL`** | `auto` | Loads cached iso-quality startup trial winners; `1` forces a 12-window (4 warmup + 8 measured) live micro-trial at startup (`0` = disable). |
| **`VX_ONLINE_REPLAN`** | `1` | Re-calibrates offloading bandwidth/split estimates when sustained EWMA window drift exceeds **`20%`** (`0` = disable; OFF in `reproducible`/`exact`). |
| **`VX_PAGED_KV`** / **`VX_RADIX_CACHE`** | `1` | Enables 64-token reference-counted physical KV pages and Copy-on-Write radix prefix caching (`0` = disable). |
| **`VX_PREFILL_INTERLEAVE`** | `1` | Interleaves incoming long-prompt prefill chunks with active decode requests (`0` = disable). |
| **`VX_PF_GCH6`** | `1` | Enables Volta Tensor Core chunked GDN recurrent prefill (`pf_gdn_gch6`; `0` = sequential loop). |
| **`VX_FAST_LOAD`** / **`VX_MMAP_PREFETCH`** | `1` | Prefetches GGUF shards (`MADV_SEQUENTIAL` / `POSIX_FADV_WILLNEED`) and copies initial weights in parallel across allowed NUMA CPU threads (`0` = disable). |
| **`VX_PROBE_CACHE_DIR`** | `~/.cache/voltaxceed` | Directory storing hardware/CPU-affinity probe and autotune caches (`$XDG_CACHE_HOME/voltaxceed` or `~/.cache/voltaxceed`). |
| **`VX_SIM_VRAM_GB`** / **`VX_SIM_LINK_GBS`** | *(unset)* | Caps visible per-card VRAM (e.g., `12` or `16,32`) or overrides planner PCIe link speed (GB/s) for testing. |

> **Stability Note on Internal `VX_*` Knobs**: The CLI flags and `VX_*` environment variables documented above form the supported public configuration surface. Undocumented `VX_*` diagnostic or micro-benchmark variables in the source tree are internal development knobs whose behavior may change without notice (internal fault-injection hooks are compiled out unless built with `-DVX_ENABLE_TEST_HOOKS=ON`).

---

### License

MIT License. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full license text and third-party attributions.

---
---

<a id="한국어"></a>

## 한국어

**VoltaXceed**는 다른 추론 프레임워크 위에 올리지 않고 C++20과 CUDA로 처음부터 작성한 **NVIDIA Volta (`sm_70`: Tesla V100-SXM2 16/32 GB, Tesla V100-PCIe 16/32 GB, Titan V) 전용** 독립형 **3계층(`VRAM <-> RAM <-> SSD`) 오프로딩 LLM 추론 엔진**입니다. **Linux `x86_64` (`AVX2`) + CUDA 12.8 / 12.9** 환경에서 **Qwen3.8-Flash-Next** (`general.architecture == "qwen4exp"`)를 **초저비트부터 원본 16비트까지 전 비트폭 스펙트럼(`1.5–16 bpw`: `IQ1_S`/`NL3` → `IQ4_XS`/`NL4` → `Q5_K`/`Q6_K` → `Q8_0` → `BF16`/`F16`, 30종 이상 GGUF 포맷)**으로 구동합니다.

Volta 전용 `mma.sync.aligned.m8n8k4` FP16 텐서 코어 SASS, `T64` 공유 메모리 언팩 MoE 프리필 커널(`IQ2..IQ4`, `Q2_0`/`Q5_0`/`Q6_K`/`Q8_0`, `MXFP4`/`NVFP4`, `BF16`/`F16`, `NL3`/`NL4`), v4 `DN4` 다운 프로젝션(`IQ4_NL..BF16`), 그리고 bit-exact inline AVX2 CPU 오프로딩 커널(`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`BF16`)을 통합하였으며, 기동 시 장착된 V100 GPU·PCIe/NVLink 2.0/PLX 링크·NUMA RAM 대역폭·저장장치를 직접 프로브해 별도 토폴로지 플래그 없이(`--stages auto`) 메모리 예산과 병렬 분할을 자동 최적화합니다.

📖 **[아키텍처 상세 가이드 (docs/ARCHITECTURE.md)](docs/ARCHITECTURE.md)** · ⚡ **[Volta 최적화 팩 가이드 (docs/ARCH_FORK_GUIDE.md)](docs/ARCH_FORK_GUIDE.md)** · 📊 **[Volta 실측 프로필 (profiles/volta/README.md)](profiles/volta/README.md)** · 📋 **[변경 이력 (CHANGELOG.md)](CHANGELOG.md)** · 🤝 **[기여 및 하드웨어 튜닝 가이드 (CONTRIBUTING.md)](CONTRIBUTING.md)** · 🛡️ **[보안 정책 (SECURITY.md)](SECURITY.md)** · 📜 **[오픈소스 고지 (THIRD_PARTY_NOTICES.md)](THIRD_PARTY_NOTICES.md)**

---

### 타깃 하드웨어 및 Volta (`sm_70`) 검증 현황

| 항목 | 지원 대상 및 실기 검증 범위 |
| :--- | :--- |
| **타깃 GPU 아키텍처** | **NVIDIA Volta (`sm_70`) 전용** — Tesla V100-SXM2 (16 GB / 32 GB), Tesla V100-PCIe (16 GB / 32 GB), Titan V (12 GB). 기본 CMake 빌드가 순수 `sm_70` SASS(`70-real`)로 컴파일됩니다. |
| **OS · CPU · 툴체인** | **Linux `x86_64` (`AVX2` 기본, 지원 호스트에서 `VX_CPU_ISA`로 `AVX-VNNI`/`AVX-512` 옵트인)**, **CUDA 12.8 / 12.9** *(CUDA 13.x에서 `sm_70` 제거)*, **NVIDIA 독점 커널 드라이버 `< R590`** *(`nvidia-open`은 Volta 미지원)*, GCC 13–14 또는 Clang 17–19. |
| **지원 비트폭 스펙트럼 (`1.5–16 bpw`)** | **30종 이상 GGUF 포맷 실기 검증(`vx gpu-kcheck`: `0 failure(s)`)**: 자체 비선형 `NL3_32`/`NL3_8`(3비트)·`NL4_32`/`NL4_16`(4비트), `IQ1_S`/`IQ1_M`, `IQ2_XXS`/`IQ2_XS`/`IQ2_S`, `IQ3_XXS`/`IQ3_S`, `IQ4_XS`/`IQ4_NL`/`Q4_0`/`Q4_1`/`Q4_K`/`MXFP4`/`NVFP4`, `Q5_0`/`Q5_1`/`Q5_K`, `Q6_K`, `Q8_0`, 그리고 원본 16비트 **`BF16`/`F16`** + `F32`. |
| **실기 검증 완료 V100 토폴로지** | **`1×16 GB` · `1×32 GB`** (`VR`/`VRS` 오프로드) · **`2×16 GB` · `16+32 GB`** 순수 PCIe (`PP-2` 2-레인) · **`3×` 비-NVLink `16+16+32 GB`** (엄격 `AMD-Vi` IOMMU, `IO_PAGE_FAULT 0건`, `PP-3` 2-레인) · **`3×16 GB`** NVLink (`PP-3` 풀-VRAM) · **`4×16 GB`** 순수 PCIe 단일 스위치 및 Cross-NUMA `SYS` (`TP-4+EP-4` Host-L3 Zero-Bounce AllReduce) · **`4×16 GB`** NVLink 2.0 (`TP-4+EP-4` + 선택 `4+1` 보조 DFlash2 V100) · **`5×16 GB`** (`1 PIX/PCIe + 4 NVLink`, `80 GB`, `Auto-Hybrid 1+4` 및 `PP-5`) · **`6×16 GB`** (`2 PIX x8 + 4 NVLink`, `96 GB` 단일-NUMA PEX8796, GPU AER `0`). |
| **품질 · 결정론 관문** | `sm_70` 참조 KL·과제 품질 관문(`--mode exact` $\text{KL} \le 0.001$, `--mode default`, `--mode reproducible --check-invariance` 불일치 0건), `4K..64K` S4 청크 프리필, True-NUMA 고정 할당기, OpenAI/Ollama HTTP 서빙(`SSE`, `json_object`, `N=1..8`, 중간 중단 복구), `CTest 9/9`, `vx sim` (위반 0건), `-DVX_WERROR=ON` (경고 0건). |

---

### 자체 양자화 모델 (`Hugging Face: karwin7664`) · 드래프터 및 Volta (`sm_70`) 실측 벤치마크

VoltaXceed와 함께 300K 캘리브레이션으로 직접 제작한 **Qwen3.8-Flash-Next** (`qwen4exp`)의 **3비트부터 풀 8비트(`Q3 → Q4 → Q5 → Q6 → Q8_0`)** 전 대역 자체 양자화 및 사전 변환 투기적 드래프터(`mtp.vxd`, `vx-p6-ko-dflash2-gen3`, `vx-p6-ko-dmtp`)를 제공합니다.

#### 1. 모델 · 드래프터 전체 카탈로그 (`3b → 4b → 5b → 6/7b → 8b` + `BF16` 엔진 지원)

| Hugging Face 저장소 (`karwin7664`) | 대응 양자화 급수 및 레시피 | 권장 VRAM 티어 | 드래프터 구성 | 엔진 호환성 | 실측 V100 성능 (`@ 1,053 MHz`) |
|---|---|---|---|---|---|
| **[karwin7664/VX-P6-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-NL3-XXS)** *(Base)* | **~`IQ3_XXS` 급 (`2.96 bpw`)** — `NL3_32` 비선형 3비트 콤팩트 (`46.5 GB` GPU + `28.8 GB` RAM PLE) | **48 GB VRAM** (`3×16 GB`, `16+32 GB`) | **공용 `mtp.vxd` (`1.89 GB`) 동봉** | VoltaXceed 전용 (`NL3_32`) | `3×16 GB` 32K PP **`3,052 tok/s`** · `4×16 GB` `5,611 tok/s` *(기본 `877.5 MHz`)* |
| **[karwin7664/VX-P6-Uncensored-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS)** *(Uncensored)* | **~`IQ3_XXS` 급 (`2.96 bpw`)** — 100% 신규 양자화 `NL3_32` (`46.5 GB` GPU + `28.8 GB` RAM PLE) | **48 GB VRAM** (`3×16 GB`, `16+32 GB`) | **공용 `mtp.vxd` (`1.89 GB`) 동봉** | VoltaXceed 전용 (`NL3_32`) | **`187.24 tok/s`** (`3×`, 32K PP **`3,528`**) · **`272.70`** (`4×` c7, 32K PP **`5,842`**) |
| **[karwin7664/VX-P6-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-NL3-CNY256)** *(Base)* | **~Q3 / `IQ3_S` 급 (`3.55 bpw`)** — `NL3_32`/`NL3_8` Column-Nyström-256 Hessian (`55.5 GB` GPU + `28.8 GB` PLE) | **64 GB VRAM** (`4×16 GB`, `16+16+32 GB`, `2×32 GB`) | **공용 `mtp.vxd` (`1.89 GB`) 동봉** | VoltaXceed 전용 (`NL3_*`) | **`295.50 tok/s`** (MTP) · **`318.64 tok/s`** (+ Gen3 DFlash2; `PIX`: `301.56`) |
| **[karwin7664/VX-P6-Uncensored-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256)** *(Uncensored)* | **~Q3 / `IQ3_S` 급 (`3.55 bpw`)** — 100% 신규 양자화 `NL3_32`/`NL3_8` (`55.5 GB` GPU + `28.8 GB` PLE) | **64 GB VRAM** (`4×16 GB`, `16+16+32 GB`, `2×32 GB`) | **공용 `mtp.vxd` (`1.89 GB`) 동봉** | VoltaXceed 전용 (`NL3_*`) | **`297.48 tok/s`** (MTP) · **`315.47`** (+ DF2) · 32K PP **`5,850`** · `N=8` **`559.13`** |
| **[karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL](https://huggingface.co/karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL)** *(Uncensored)* | **~Q4 급 (`4.36 bpw`)** — `IQ4_XS` gate/up + `IQ4_NL` down (`70.6 GB` GPU + `28.8 GB` PLE) | **80 GB+ VRAM** (`5×16 GB`, `3×32 GB`; 64 GB 오프로드 가능) | **공용 `mtp.vxd` (`1.89 GB`) 동봉** | **VoltaXceed + 표준 `llama.cpp` 호환** | **`183.22`** (`5× Hyb 1+4`; `PIX`: `174.15`) · `165.92` (`PP-5`) · 32K PP **`4,140`** · `143.82` (`64 GB`) |
| **[karwin7664/VX-P6-Uncensored-NL4](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL4)** *(Uncensored)* | **~Q4 급 (`4.36 bpw`)** — `NL4_16` 비선형 4비트 gate/up + `IQ4_NL` down (`71.3 GB` GPU + `28.8 GB` PLE) | **80 GB+ VRAM** (`5×16 GB`, `3×32 GB`) | **공용 `mtp.vxd` (`1.89 GB`) 동봉** | VoltaXceed 전용 (`NL4_16`) | **`173.58 tok/s`** (`5× PIX PP-5`; `Hyb 1+4`: `164.59`, 미스 `0`) · 32K PP **`3,680.2 tok/s`** |
| **[karwin7664/VX-P6-Uncensored-T5-Q5K-Q51](https://huggingface.co/karwin7664/VX-P6-Uncensored-T5-Q5K-Q51)** *(Uncensored)* | **~Q5 급 (`5.72 bpw`)** — `Q5_K` gate/up + `Q5_1` down + 2D `F32→BF16` (`90.8 GB` GPU + `28.8 GB` PLE) | **96–128 GB VRAM** (`6×16 GB`, `4×32 GB`) 또는 `64 GB` 오프로드 | **공용 `mtp.vxd` (`1.89 GB`) 동봉** | **VoltaXceed + 표준 `llama.cpp` 호환** | **`151.89 tok/s`** (`6×16 GB`, 32K PP **`1,185.5`**) · `65.50` (`4×` 오프로드, 32K `829.6`) |
| **[karwin7664/VX-P6-Uncensored-T6-Q6K-Q80](https://huggingface.co/karwin7664/VX-P6-Uncensored-T6-Q6K-Q80)** *(Uncensored)* | **~Q6/Q7 급 (`7.21 bpw`)** — `Q6_K` gate/up + `Q8_0` down + 2D `F32→BF16` (`114.2 GB` GPU + `28.8 GB` PLE) | **128 GB+ VRAM** (`4×32 GB`) 또는 `64–96 GB` RAM 오프로드 | **공용 `mtp.vxd` (`1.89 GB`) 동봉** | **VoltaXceed + 표준 `llama.cpp` 호환** | **`95.02 tok/s`** (`4× NV2`) · **`87.28`** (`6×16 GB`, 32K PP **`659.9 tok/s`**) |
| **[karwin7664/VX-P6-Uncensored-Q8_0](https://huggingface.co/karwin7664/VX-P6-Uncensored-Q8_0)** *(Uncensored)* | **풀 Q8 (`8.50 bpw`)** — `Q8_0` 전문가 + 2D `F32→BF16`, `<20 GB/샤드` 분할 (`133.7 GB` + `28.8 GB` PLE) | **160 GB+ VRAM** 또는 `64–96 GB` RAM 오프로드 (`1×..6× V100`) | **공용 `mtp.vxd` (`1.89 GB`) 동봉** | **VoltaXceed + 표준 `llama.cpp` 호환** | **`88.14`** (`4×` 멀티-루트) · **`78.69`** (`4×` 단일-PLX `@1053`) · `49.93` (`1×32G`) · `30.60` (`1×16G`) |
| **원본 16비트 `BF16` / `F16`** *(엔진 지원)* | **풀 16비트 (`16.0 bpw`)** — `BF16`/`F16` 전문가·밀집층 (`251.5 GB` + `28.8 GB` PLE; `DN4<T_BF16>` + `T64` 프리필 + AVX2 `8.58 GB/s/core`) | **256 GB+ VRAM** 또는 `64 GB` VRAM + `>= 320 GB` RAM 오프로드 | `mtp.vxd` 호환 | **VoltaXceed + 표준 `llama.cpp` 호환** | **`32.29 tok/s`** (`4× NV2` 오프로드) · 32K PP **`333.6 tok/s`** (`vx gpu-kcheck` 0 fail) |
| **[karwin7664/vx-p6-ko-dflash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3)** *(드래프터)* | **5-레이어 DFlash2 Block-16 드래프터** (`BF16` safetensors → 런타임 `Q8_0`, `1.20 GB` + `vocab64k_ko_en.txt`) | **+1 보조 V100** (`4+1` 하이브리드, ~1.2 GB VRAM) | 선택형 `MTP + DFlash2` 가속기 (한/영/코드/구조화) | VoltaXceed (`IQ4_XS` 또는 `Q8_0` `token_embd`, 예: `NL3-CNY256`, `FITQ-*`) | **`318.64 tok/s`** (Base; `PIX`: `301.56`) · **`315.47 tok/s`** (Uncensored, 한국어 **`288.0`**) |
| **[karwin7664/vx-p6-ko-dmtp](https://huggingface.co/karwin7664/vx-p6-ko-dmtp)** *(드래프터 · 실험)* | **5-레이어 `T1` 조건부 DMTP Block-8 드래프터** (`BF16` safetensors → 런타임 `Q8_0`, `1.20 GB` + `vocab64k_ko_en.txt`) | **+1 보조 V100** (`4+1` 하이브리드, ~1.2 GB VRAM) | 선택형 `T1` 조건부 `MTP + DMTP` 올라운더 (`N=1..8` + S4 탭) | VoltaXceed `v0.1.7+` (`IQ4_XS` 또는 `Q8_0` `token_embd`, `VX_DFLASH2_MODEL` 자동 감지) | **`299.32 tok/s`** (`τ=4.294`) · `512..12K` S4 **`222.07`** · `N=2` Strict **`398.57`** · `N=4` **`500.40`** |

> **캘리브레이션(imatrix) 없는 GGUF 네이티브 FITQ-128 7단계 라인업 (`VX-P6-Uncensored-FITQ-2.2bpw ~ 5.1bpw`, `FITQ_T2..T5` 타입 `58..63`, `Q8_0` 밀집 + `BF16` 라우터)**:
> 실기 Tesla V100에서 `Q8_0` 307 포지션(한/영/코드/구조화) 대조 실측(측정 클럭 명시: GPU 2 `877 MHz`, GPU 1·3·4·5 `1,053 MHz`; 엄격 무손실 Strict `--no-relax`와 완화 수락 Relax `0.30` 병기):
> - **`FITQ-2.2bpw`** (`37.4 GB`, `2.38 bpw`): `KL_mean = 0.03682` (300K imatrix `NL3-XXS` `0.05716` 대비 9 GB 작고 KL `1.55×` 낮음), `argmax 95.4%`; `3× V100` (`48 GB`, `PP-3`, 미스 `0`): No-MTP `68.39` · **Strict `126.30`** · Relax `139.71 tok/s`.
> - **`FITQ-2.8bpw`** (`47.5 GB`, `3.02 bpw`): `KL_mean = 0.03070`, `KL_med = 0.00053`, `argmax 96.4%`, `4× R=8 163.06 tok/s`.
> - **`FITQ-3.4bpw`** (`55.0 GB`, `3.50 bpw`, **64 GB 품질 플래그십**): `KL_mean = 0.01124` (300K imatrix `NL3-CNY256` `0.02789` 대비 KL `2.48×` 낮음), `KL_med = 0.00029`, `argmax 303/307 (98.7%)`; `4× V100 NVLink` (미스 `0`): S4 `4K/32K` 무손실 `hilo` **`2,440 / 2,180 tok/s`** (`pf_hi` `3,342 / 3,557 tok/s`), No-MTP `103.5` · MTP **Strict `156.97`** / Relax `168.99` · `4+1` 보조 GPU 1 `vx-p6-ko-dmtp` **Strict `156.51`** / Relax **`180.11 tok/s`**; `128K f16 KV` `4× 16 GB` 기동 검증.
> - **`FITQ-3.7bpw`** (`60.1 GB`, `3.82 bpw`): `KL_mean = 0.01176`, `KL_med = 0.00021`, `argmax 96.7%`; `4× V100 NVLink`: No-MTP `71.24` · MTP **Strict `116.92`** / Relax `127.02` · `4+1` `vx-p6-ko-dmtp` **Strict `123.46`** / Relax `137.21 tok/s`.
> - **`FITQ-4.2 / 4.5 / 5.1bpw`** (`67.6 / 72.7 / 82.7 GB`, `4.30 / 4.62 / 5.26 bpw`): `KL_mean = 0.00731 / 0.00569 / 0.00623` (`KL_med` `0.00011 → 0.00006`, `argmax 97.7–98.4%`, 표준 `T4-IQ4XS` `0.00743` 상회), `5× PP-5 R=8` `95.3 / 93.9 / 81.1 tok/s`.

> **`ffn_down_exps`에 32-원소 블록(`IQ4_NL` / `Q5_1` / `Q8_0` / `BF16`)을 쓰는 이유**: `qwen4exp`의 `d.ff = 640`은 `256`의 배수가 아닙니다(`640 % 256 = 128`). 따라서 256-원소 K-양자화(`IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`)는 `gate`/`up`(`K = 2560`)에 적용하고, `down`(`K = 640`)에는 32-원소 블록 포맷(`IQ4_NL`, `Q5_1`, `Q8_0`, `BF16`)을 조합해 GGUF 규격 100% 호환성을 유지합니다.

#### 2. 투기적 드래프터(`mtp.vxd` · `DFlash2` · `DMTP`)의 목적과 동작 방식
- **공용 1-레이어 MTP (`mtp.vxd`, `1.89 GB`, 추가 GPU 불필요, 위 모든 모델 저장소에 동봉)**:
  MoE 자가회귀 디코드는 HBM 대역폭에 강하게 병목됩니다(4× V100 NVLink 미사용 시 `~115 tok/s`). `mtp.vxd`(`TP-4` 샤딩 시 카드당 `~0.48 GB`, 모델 폴더 자동 탐지)는 1~7개 후보 토큰을 `~1.7–1.9 ms` 안에 빠르게 초안 생성하고, 타깃 모델이 이를 **단 한 번의 병렬 패스**로 검증합니다. **엄격 무손실 모드**(`--no-relax`, `--mode exact`, `--mode reproducible`, `temperature > 0`, 또는 문법 강제 시)에서는 타깃과 정확히 일치하는 토큰만 채택(S1 대조 `0 mismatches`, 예: `NL3-CNY256` `~269 tok/s`)하며, 무제약 그리디 `default` 모드에서는 품질 게이트 완화 수락(`--relax 0.30`, `prose=0.10` — 엄격 무손실이 아님, `--no-relax`로 해제)을 통해 **`295.5–297.5 tok/s`**(`2.58×` 가속, 채택 정책 기준 S1 검증기 불일치 `0`)를 달성합니다. 공식 Base 학습 MTP 바디에 정렬된 Base `Q4_K` 헤드(`fingerprint 5a393b88a1ee86be`)를 결합한 공용 `.vxd`가 Base와 Uncensored 모두에서 최고 속도를 기록했습니다(기존 Uncensored 헤드 대비 순수 MTP **`+5.01 tok/s`**, DFlash2 병용 **`+10.50 tok/s`**).
- **선택형 5-레이어 DFlash2 하이브리드 (`vx-p6-ko-dflash2-gen3`, `1.20 GB`, `4+1` 보조 V100)**:
  타깃 모델의 5개 레이어(`L5, 15, 25, 35, 45`) 히든 스테이트를 Layer-45 Early-Tap Streaming(`~0.99 ms` 선행) 및 S4 텐서 코어 프리필 탭 추출(`VX_DFLASH2_S4_PREFILL=1`, `12K` TTFT `4.46×` 단축)로 받아 **최대 16개 토큰을 병렬 예측**합니다. 짧은 구간(`d = 1..2`)은 MTP가, 긴 연속 구간(`d ≥ 2`)은 DFlash2가 자동 인수인계하며(활성 수락 정책 기준 S1 검증기 불일치 `0`), `#120` `relax 0.30` 기준 **Base `318.64 tok/s`**, **Uncensored `315.47 tok/s`**(한국어 평균 **`288.0 tok/s`**, 공개 `incoai-dflash2` 대비 전체 `+10.70 tok/s` · 한국어 `+16.6 tok/s` 우위)를 달성합니다.
- **선택형 `T1` 조건부 DMTP 드래프터 ([karwin7664/vx-p6-ko-dmtp](https://huggingface.co/karwin7664/vx-p6-ko-dmtp), `1.20 GB`, `4+1` 보조 V100, `VX_DFLASH2_MODEL` 자동 감지)**:
  Native MTP Pass 0의 `T1` 토큰과 post-norm 히든 스테이트를 직접 조건화(`cudaMemcpyPeerAsync` + `Worker 0` 조기 발사 + 이산 버킷 `R ∈ {2,4,8,16}` 비용 컷오프)해 `T2..T7`(`B=8`)을 병렬 생성합니다. **S4 텐서 코어 프리필 5-레이어 탭 추출**(`12K` TTFT `26.25 s → 5.89 s`, `512..12K` 6구간 Relax 평균 **`222.07 tok/s`**), **멀티슬롯 GPU 배치 드래프팅**(`N=2` Strict 무손실 **`398.57 tok/s`**), **고동시접속 구간 무오버헤드 Native MTP 자동 폴백**(`VX_DMTP_BATCH_MIN_CAP=4`: `N=4` **`498.37 tok/s`**, `N=8` **`551.89 tok/s`**; `#120` Strict 무손실 **`268.95 tok/s`** / Relax `0.30` **`299.32 tok/s`**, `τ = 4.294`)을 지원하며, 슬롯별 KV 연속성 추적으로 Radix Prefix Cache·스냅샷 복원 시에도 상태·정책 정합성(`vx bench --mode reproducible --check-invariance` `0 mismatches`)을 유지합니다.

```bash
# 선택형 4+1 MTP + DFlash2 하이브리드 실행 (0..3번 = 4× V100 NVLink 타깃, 4번 = 보조 V100)
VX_DFLASH2_MODEL=/path/to/vx-p6-ko-dflash2-gen3 \
VX_DFLASH2_VOCAB=/path/to/vx-p6-ko-dflash2-gen3/vocab64k_ko_en.txt \
VX_DFLASH2_DEVICE=4 \
  ./build-volta/vx-spec bench /path/to/VX-P6-Uncensored-NL3-CNY256-00001-of-00004.gguf \
  --prompts /path/to/prompt.tok --stages 0,1,2,3 --policies chain7c0.5 --engine-rows 16 --gen 512 --relax 0.30
```

#### 3. 전 비트폭 실측 처리량 (`2.96 → 16.00 bpw`, `#120` 12프롬프트 `512t`, `KV f16`, `relax 0.30`)
*(품질 게이트 완화 그리디 수락 `--relax 0.30` 기준 실측치이며 엄격 무손실 그리디가 아닙니다. 타깃 완전 일치 무손실 검증은 `--no-relax` 또는 `--mode exact`를 사용하세요. 주력 `NL3-CNY256` · `T4 Hybrid 1+4`는 채택 시퀀스 기준 S1 검증기 불일치 `0` 확인 완료, 전 대역 스윕 행은 `--no-s1` 측정 + 전 포맷 `vx gpu-kcheck` `0 failure(s)` 검증 완료.)*

| 타깃 모델 및 비트폭 | 하드웨어 / 드래프터 / 토폴로지 | 디코드 (`tok/s`) | 4K / 16K / 32K S4 프리필 (`pf_hi`, `tok/s`) | 비고 / 가속 배율 |
|---|---|---:|---|---|
| **Uncensored `NL3-XXS`** (`2.96 bpw`, `46.5 GB`) | `3× V100 NVLink @ 1,053 MHz` (`48 GB`, `PP-3`, `97.9%` VRAM) + `mtp.vxd` | **`187.24`** | `1,422` / `2,965` / **`3,528.2`** (`9.29 s`) | 48 GB 티어 (MTP 포함 `h = 99.5%`) |
| **Uncensored `NL3-XXS`** (`2.96 bpw`, `46.5 GB`) | `4× V100 NVLink @ 1,053 MHz` (`64 GB`, `TP-4+EP-4`) + `mtp.vxd` | **`272.70`** *(c7)* | `4,512` / **`5,863.5`** / **`5,841.5`** (`5.61 s`) | 미스 `0` (`chain7c0.5`; `c3`: `257.67`) |
| **Base `NL3-CNY256`** (`3.55 bpw`, `55.5 GB`) | `4× V100 NVLink @ 1,053 MHz` · No-MTP / + `mtp.vxd` | `114.50` / **`295.50`** | — | **`2.58×`** (한 `264.0` / 영 `335.5`) |
| **Base `NL3-CNY256`** (`3.55 bpw`, `55.5 GB`) | `4× V100 NVLink @ 1,053 MHz` · + `mtp.vxd` + **`vx-p6-ko-dflash2-gen3`** (`4+1`) | **`318.64`** | — | **`2.78×`** (한 **`290.7`** / 영 `352.5`; `PIX 4+1`: `301.56`) |
| **Uncensored `NL3-CNY256`** (`3.55 bpw`, `55.5 GB`) | `4× V100 NVLink @ 1,053 MHz` · No-MTP / + `mtp.vxd` | `115.22` / **`297.48`** | `4,529` / **`5,884.3`** / **`5,850.1`** (`5.61 s`) | **`2.58×`** (한 `276.5`, `N=8` **`559.13`**) |
| **Uncensored `NL3-CNY256`** (`3.55 bpw`, `55.5 GB`) | `4× V100 NVLink @ 1,053 MHz` · + `mtp.vxd` + **`vx-p6-ko-dflash2-gen3`** (`4+1`) | **`315.47`** | — | **`2.74×`** (한 **`288.0`** / 영 `348.7`; `PIX 4+1`: `276.16`) |
| **Uncensored Q4 `T4-IQ4XS-IQ4NL`** (`4.36 bpw`, `70.6 GB`) | `5× V100 @ 1,053 MHz` (`80 GB`, `Hybrid 1+4` / `PP-5`, 미스 `0`) + `mtp.vxd` | **`183.22`** / `165.92` | `2,532` / `4,094` / **`4,140.4`** (`7.92 s`) | **`2.08×`** vs `88.11` No-MTP (`PIX`: `174.15` Hyb, `4,127.2` 32K) |
| **Uncensored Q4 `NL4`** (`4.36 bpw`, `71.3 GB`) | `5× V100 @ 1,053 MHz` (`1 PIX x8 + 4 NV2`, `80 GB`, `PP-5` / `Hyb`, 미스 `0`) + `mtp.vxd` | **`173.58`** / `164.59` | `2,162` / `3,526` / **`3,680.2`** (`8.91 s`) | `PP-5`에서 `T4` 대비 **`+7.7 tok/s`** 우위 |
| **Uncensored Q5 `T5-Q5K-Q51`** (`5.72 bpw`, `90.8 GB`) | `4× V100 NVLink @ 1,053 MHz` (`64 GB` RAM 오프로드) + `mtp.vxd` | **`65.50`** | `380` / `720` / **`829.6`** (`39.5 s`) | AVX2 `Q5_K` `5.48×` 오프로드 |
| **Uncensored Q5 `T5-Q5K-Q51`** (`5.72 bpw`, `90.8 GB`) | **`6× V100 @ 1,053 MHz`** (`2 PIX x8 + 4 NV2`, **`96 GB`**, 99.1% VRAM) + `mtp.vxd` | **`151.89`** | `481` / `986` / **`1,185.5`** (`27.7 s`) | `4×`(`64 GB`) 대비 **`2.32×`** 가속 |
| **Uncensored Q6 `T6-Q6K-Q80`** (`7.21 bpw`, `114.2 GB`) | `4× V100 NVLink @ 1,053 MHz` (`64 GB` RAM 오프로드) + `mtp.vxd` | **`95.02`** | — | `6×` 대비 홉 감소 (`192 MB` 성장 마진 패치) |
| **Uncensored Q6 `T6-Q6K-Q80`** (`7.21 bpw`, `114.2 GB`) | **`6× V100 @ 1,053 MHz`** (`2 PIX x8 + 4 NV2`, **`96 GB`** RAM 오프로드) + `mtp.vxd` | **`87.28`** | `274` / `560` / **`659.9`** (`49.7 s`) | AVX2 `Q6_K` `11.96×` 오프로드 |
| **Uncensored `Q8_0`** (`8.50 bpw`, `133.7 GB`) | `4× V100 NVLink @ 1,053 MHz` (`64 GB` 단일-PLX 업링크 오프로드) + `mtp.vxd` | **`78.69`** | `206` / `377` / — | `<20 GB/샤드` 분할 + 2D `BF16` |
| **Uncensored `Q8_0`** (`8.50 bpw`, `176 GiB`) | `4× V100-16GB` (`PP-4`, 멀티-루트 `PCIe x8`, `877.5 MHz`) / `1×32G` / `1×16G` | **`88.14`** / `49.93` / `30.60` | 32K: **`742.3`** / `494.3` / `392.3` | 카드별 독립 PCIe 루트포트 |
| **Uncensored `BF16`** (`16.00 bpw`, `251.5 GB`) | `4× V100 NVLink @ 1,053 MHz` (`64 GB` VRAM + RAM 오프로드) + `mtp.vxd` | **`32.29`** | `171.9` / `271.9` / **`333.6`** (`98.3 s`) | 원본 16비트 (`DN4<T_BF16>` + `T64` + AVX2 `8.58 GB/s`) |

> **v0.1.3 고비트 AVX2 오프로드 단일 코어 마이크로벤치마크 (EPYC, Bit-Exact `max_abs = 0.000e+00`)**: `Q4_K` `365.3 → 49.0 μs` (**`7.46×`**), `Q5_K` `387.3 → 70.7 μs` (**`5.48×`**), `Q6_K` `704.5 → 58.9 μs` (**`11.96×`**); `Q8_0` `85.8 μs` (`4.06 GB/s/core`); `BF16` `76.4 μs` (`8.58 GB/s/core`).

#### 4. 실측 완료 Volta (`sm_70`) 다중 토폴로지 루프라인 매트릭스 (`1×`~`6× V100`, 무플래그 `--stages auto`)

| 토폴로지 | 병렬 방식 / 모드 | 단일 사용자 MTP (`tok/s`) | 32K S4 프리필 (`pf_hi`, `tok/s`) | 동시 `N=8` 서빙 (`tok/s`) |
|---|---|---:|---:|---:|
| **`1× V100-16GB`** (`NL3-CNY256`, `877.5 MHz`) | `VR` RAM 오프로드 | `96.1` | `1,449` | — |
| **`1× V100-32GB`** (`NL3-CNY256`, `877.5 MHz`) | `VR` RAM 오프로드 | `102.4` | `1,436` | `135.3` |
| **`2× V100-16GB` 순수 PCIe** (`877.5 MHz`) | `PP-2` (2-레인 오프로드) | `130.7` | `2,249` | `160.1` (`N=4` `172.4`) |
| **`16+32 GB` 비대칭 순수 PCIe** (`877.5 MHz`) | `PP-2` (2-레인 오프로드) | `131.5` | — | `211.1` (`N=4` `216.4`) |
| **`16+16+32 GB` 비-NVLink** *(엄격 `AMD-Vi`, `877.5 MHz`)* | `PP-3` (2-레인, `H2D 0 B`, IOMMU 오류 `0`) | `156.5` (`163.59` 1L) | `2,667` | **`329.7`** (강제 2L `334.7`, TTFT `704 ms`) |
| **`3× V100-16GB` NVLink** (`NL3-XXS`, `48 GB`) | `PP-3` (MTP 포함 `~98%` VRAM) | **`187.24`** (`@1053`) | **`3,528.2`** (`@1053`; `877.5`: `3,052`) | `187.5` (`N=4` `209.9`, 강제 2L `200.0`) |
| **`4× V100-16GB` 순수 PCIe** *(단일 스위치, `877.5 MHz`)* | `TP-4+EP-4` Host-L3 AllReduce | `226.96` (`FP16` `243.13`) | `1,757.2` (4K `2,055.5`) | `405.60` (`FP16` **`466.56`**) |
| **`4× V100-16GB` Cross-NUMA `SYS`** (`877.5 MHz`) | `TP-4+EP-4` Host-L3 AllReduce | `187.18` (`FP16` `232.52`) | — | `411.99` |
| **`4× V100-16GB` NVLink 2.0** (`NL3-CNY256`) | `TP-4+EP-4` 직접 P2P (`64K`: `2,904.6`) | `281.71` (`@1053`: **`297.48`**) | `5,437` (`@1053`: **`5,850.1`**) | `527.8` (`@1053`: **`559.13`**, Radix `4.94×` 웜 히트) |
| **`4× V100-16GB` 이중 아일랜드** (`NL3-CNY256 @ 1,053 MHz`) | `Dual TP-2 -> TP-2` (`27@2+2`, 미스 `0`) | **`231.85`** *(그리디 `S1==S2`)* | 4K hilo **`2,516.4`** (`1.63 s`) | 멀티-그룹 Hybrid S4 + L1 웨이브프런트 |
| **`5× V100-16GB`** (`1 PIX + 4 NVLink`, `Q4 T4/NL4 @ 1,053 MHz`) | `Hybrid 1+4` / `PP-5` (미스 `0`) | **`183.22`** (`NL4 PP-5`: `173.58`) | **`4,140.4`** (Hyb hilo **`2,281.0`**) | `vx serve` `N=4` SSE + Radix **`5.99×`** 웜 히트 |
| **`6× V100-16GB`** (`2 PIX x8 + 4 NVLink`, `96 GB`, `@ 1,053 MHz`) | `PP-6` (`T5` 99.1% VRAM / `T6` 오프로드) | **`151.89`** (`T5`) · **`87.28`** (`T6`) | **`1,185.5`** (`T5`) · **`659.9`** (`T6`) | — |

---

### 빠른 시작, 요구 사양 및 제한 사항

#### 1. 모델 및 3계층 메모리 체제
- **지원 모델 아키텍처**: **Qwen3.8-Flash-Next** GGUF v2/v3 샤드(`general.architecture == "qwen4exp"` 전용; 타 아키텍처는 명시적 오류로 거부). **`1.5–16 bpw` 전 대역(30종 이상 GGUF 포맷)**을 지원합니다(`46.5–55.5 GB` 3비트 `NL3-XXS`/`NL3-CNY256`/`IQ3_*`, `70.6 GB` 4비트 `T4`/`NL4`, `90.8–114.2 GB` 5~7비트 `T5`/`T6`, `133.7 GB` 8비트 `Q8_0`, `~251 GB` 16비트 `BF16`/`F16`, 각 `+28.8 GB` RAM 상주 PLE).
- **3계층 메모리 체제**:
  - **`V` (풀-VRAM)**: 총 V100 VRAM이 모든 전문가·밀집층·KV 캐시를 수용(`3×16 GB` `NL3-XXS`, `4×16 GB`·`16+16+32 GB` `NL3-CNY256`, `5×16 GB` 4비트 `T4`/`NL4`, `4×32 GB` `T5`/`T6` 등).
  - **`VR` (VRAM + 고정 호스트 RAM)**: 단일·다중 V100과 고정 NUMA 시스템 RAM 결합(`1×16/32 GB`로 `NL3`/`T4`/`Q8_0`, 또는 `4×16 GB`로 `T5`/`T6`/`Q8_0`/`BF16` OOM 없이 실행; `cudaHostRegister` 기본, 페이지 잠금 제한 환경은 256 MB 청크 `cudaHostAlloc` 자동 폴백).
  - **`VRS` (VRAM + RAM + NVMe/SATA SSD)**: 소용량 RAM 환경에서 Linux 스레드별 `io_uring`(`seccomp` 차단 시 `pread` 풀 폴백)으로 콜드 전문가를 SSD에서 직접 스트리밍. 회전식 HDD는 `--allow-hdd` 없이는 거부됩니다.
- **기본 서빙 슬롯 × 문맥 길이**: VRAM 등급에 따라 자동 산정(`< 7 GB -> 1 × 4096`, `7..13 GB -> 2 × 4096`, `>= 13 GB -> 최대 8 × 8192`; `--slots` / `--ctx`로 재정의 가능).
- **번들 자산 및 드래프터 자동 탐색**:
  - `assets/qwen38fn_popularity.txt`(`48 × 512 = 24,576` 중 `24,560`개 비영 라우팅 전문가 카운트)와 `assets/qwen38fn_vocab64k_ids.txt`(상위 `65,536`개 토큰 ID)가 저장소에 포함되어 빌드 트리 및 설치 경로(`share/voltaxceed/assets/`)에서 자동 탐지됩니다(독립 이동 시 `VX_ASSETS_DIR` 지정).
  - `.vxd` 드래프터 탐색 순서: `--drafter`, `VX_DRAFTER`, 모델 디렉터리의 `mtp.vxd` · `qwen38fn_mtp.vxd` · `qwen38fn-mtp-q8dense-iq4nl-q4khead.vxd`.

#### 2. 선택형 2단계 MTP 드래프터 직접 변환 (`mtp.vxd` 미포함 외부 GGUF 사용 시)
위 `karwin7664` 저장소에는 공용 `mtp.vxd`가 이미 동봉되어 있습니다. 외부 GGUF에 직접 생성하려면 아래 2단계로 변환할 수 있습니다(`~5.21 GB` 원본 BF16 다운로드 $\rightarrow$ `.vxd`, Python 3.8+, `de4b8e4d` SHA-256 검증):

```bash
./build-volta/vx fetch-mtp ./mtp_raw [--yes] [--conns 4]
./build-volta/vx-spec convert --mtp ./mtp_raw --model /path/to/Qwen3.8-Flash-Next.gguf --out mtp.vxd
```

#### 3. 대화형 채팅 및 HTTP 서버 실행
```bash
# V100 하드웨어 프로브 및 3계층 메모리 예산 확인
./build-volta/vx probe
./build-volta/vx plan /path/to/VX-P6-Uncensored-NL3-CNY256-00001-of-00004.gguf --notice

# 터미널 대화형 채팅 (모델 폴더의 mtp.vxd 자동 탐지)
./build-volta/vx chat /path/to/VX-P6-Uncensored-NL3-CNY256-00001-of-00004.gguf --stages auto

# OpenAI 및 Ollama 호환 HTTP 서버 실행 (127.0.0.1:8080)
./build-volta/vx serve /path/to/VX-P6-Uncensored-NL3-CNY256-00001-of-00004.gguf --stages auto --host 127.0.0.1 --port 8080
```

#### 4. 플랫폼 범위 및 보안 안내
- **Volta `sm_70` Linux 전용 범위**: Linux `x86_64` (`AVX2`), **CUDA 12.8 / 12.9**, **NVIDIA 독점 커널 드라이버(`< R590`)**가 필요합니다(`nvidia-open`은 Volta 미지원, CUDA 13.x는 `sm_70` 제거).
- **다중 GPU 실기 검증 범위**: `1×`(`16/32 GB`), `2×`(`PP-2`/`TP-2`), `3×` 비-NVLink `16+16+32 GB`(엄격 `AMD-Vi` IOMMU), `3×` NVLink, `4×` NVLink 2.0·순수 PCIe(단일 스위치·Cross-NUMA `SYS`) `TP-4+EP-4`, `5×`(`Auto-Hybrid 1+4`·`PP-5`), `6×`(`2 PIX x8 + 4 NVLink`, `96 GB` 단일-NUMA PEX8796) 실기 검증 완료. 다중 NVLink 아일랜드 + 혼합 PCIe 토폴로지(`Dual TP-4 -> TP-4`, `Dual TP-4 -> TP-2`, `1PP + Dual TP-2 -> TP-2`, `32G+16G+NV4`), `K = 8`(`DGX-1` `8× V100` `NV8`), `K > 48` `DP × PP`는 `vx sim` / `ctest`(`PASS 33`) 및 60종 토폴로지 시뮬레이션 검증 완료.
- **HTTP 루프백 보안 (`403` / `415`)**: `--api-key` 없이 `127.0.0.1`에 바인딩되면 비-루프백 `Host`(`403`), 교차 출처 `Origin`(`403`), 비-JSON `POST Content-Type`(`415`)을 차단해 DNS 리바인딩과 CSRF를 방지합니다. Docker UI(예: Open WebUI)나 리버스 프록시 뒤에서는 `--api-key <secret>`(또는 `VX_API_KEY`)을 지정하고, 브라우저 클라이언트는 `--cors-allow-origin <origin>`을 함께 설정하세요.

---

### 정밀도 모드 및 기본 활성화(Default-ON) 손실 최적화

VoltaXceed는 수치 정밀도를 세 가지 명시적 모드(`--mode default|reproducible|exact`)로 구분하며, 기동 배너(`vx plan --notice`, `vx serve`, `vx chat`)에 활성화된 모든 손실 최적화를 투명하게 출력합니다.

- **`--mode default` *(기본값 — 품질 관문 통과 손실 최적화 속도 모드)***:
  - Volta `sm_70`에서 CPU FP32 참조 대비(~6,400 포지션) 교사 강제 KL 및 과제 품질 관문을 통과한 근사를 활성화합니다(`--mode exact` 기준 $\text{KL} \le 0.001$ 대비):
    - `FP16` KV 캐시(`KL = 0.00678`), `pf_gdn_gch` 청크 FP16-상태 GDN 프리필 순환(FP32 오버플로 폴백 포함, `KL = 0.01233`), `hc_q8` INT8 하이퍼-커넥션 상태 혼합(`KL = 0.0266`), `h6_combine_u` 융합 MoE 결합기(`KL = 0.00043..0.00067`), `IQ2_*`/`IQ3_*`/`NL3` 대상 `hc3` INT8 활성 그룹 전문가(`KL = 0.0436`; `Q8_0`의 `VX_HC3_Q8=1` 및 `IQ4_XS`/`Q4_K`의 `VX_HC3_IQ4_Q4K=1`은 기본 OFF).
    - 오프로딩 시 비상주 콜드 전문가 꼬리 생략 `q2_r7`(`fv < 0.98`, `KL = 0.0556`; 풀-VRAM 시 자동 비활성), `<= 20 GiB` · SSD 티어 · 협대역 링크(`<= 4.5 GB/s`) 오프로딩의 `IQ` 계열 대상 `cpu-act-q8` 호스트 AVX2 INT8 활성(`KL = 0.0164`; `Q8_0`/`IQ4_NL` 게이트-업은 비-재현 `--mode default`에서 `--opt-in cpu-act-q8`과 `VX_CPU_Q8_B32=1`을 함께 지정하지 않으면 FP32 유지), 비-티어 `13..20 GiB` 카드의 `0.15 <= fv < 0.38` 구간 전용 `s3_tail_depth_r6`(`KL = 0.0740`), SSD `q2_live_r7`(`KL = 0.0459`).
  - **짧은 프리필 `CertainChain` 라우팅**: 비-재현 `--mode default`에서만 활성화됩니다(`--mode reproducible`/`--mode exact`에서는 S4 가용 시 S4 직행). 비-SSD RAM 오프로딩은 S4 대 디코드 창 미스 교차점으로부터 `32..256` 자동 보정(`VX_PF_SHORT_MAX=<N>`으로 재정의), SSD 티어(`ssd_only > 0.01`)는 기본 `32`, 풀-VRAM `TP+EP`/`Hybrid`는 `VX_PF_TPEP_SHORT_MAX`(기본 `256`), 풀-VRAM 단일 GPU/`PP`는 `ws_lend` 없는 `pos == 0`에서 S4 직행(`ws_lend` 활성 또는 `pos > 0` 시 최대 `256`)이며, 스케줄러 단문 선점은 `<= 64`토큰으로 제한됩니다.
  - **투기적 검증 및 다중 요청 깊이 규칙**:
    - `default` 모드의 무제약 그리디 디코딩(`temperature = 0`, 출력 문법 미강제)에서는 완화 그리디 채택(`relax`, `R=0.30, prose=0.10`)이 `vx serve`·`vx chat`·`vx bench`·`vx-spec` 전반에 기본 ON입니다(`vx-spec bench --arms|--arm|--verify`는 `--relax` 미지정 시 비활성). `temperature > 0`·문법 강제(`json_schema`/`json_object`/GBNF/강제 `tool_choice`)·`exact`/`reproducible`에서는 자동 해제되며 `--no-relax`, `--relax 0`, `--disable relax`, `VX_DEFAULT_RELAX=0`, 요청별 `"vx_relax": 0`으로 끌 수 있습니다.
    - 동시 디코딩 시: `TP+EP` 풀-VRAM은 동시 `2..4`개를 드래프트 `<= 3`노드, `>= 5`개를 `<= 1`노드로 제한합니다. 비-`TP+EP` 단일 레인(`residency >= 0.45`)은 `3..4`개 `<= 1`노드, `>= 5`개는 기본 `0`(비-티어 `residency >= 0.80`에서 `VX_SERVE_MULTI_SPEC=1` 시 `5..8`개 `<= 1`노드)입니다. 2-레인 `PP` 오프로딩(`residency < 0.999`)은 레인당 `>= 3`개(2레인 합계 `>= 5`개) 기본 `0`(`residency >= 0.80` 및 `rows >= 8`에서 `VX_SERVE_MULTI_SPEC=1` 시 레인당 `3..4`개 / 합계 `5..8`개 `<= 1`노드)이며, 저상주 오프로딩(`residency < 0.45`)은 `VX_SERVE_MULTI_SPEC=1`에서도 `>= 3`개가 `0`으로 유지됩니다(`VX_SCHED_MULTI_MODE=0`은 스케줄러 측 공정 분배 제한만 해제하며 `SpecEngine` 런타임 깊이 상한은 유지됩니다).
    - 옵트인 손실 기능(기본 OFF, `exact`/`reproducible` 거부): `--opt-in kv_int8`(`--kv i8` 병용), `--opt-in kv_k32`, `--opt-in gdn-fp16`(비-재현 `default` 모드에서 FP16 GDN 상태 압축 활성화; `VX_GDN_STATE_FP16=1` 단독 지정은 기동 시 거부되며 `VX_GDN_STATE_FP16=0`으로 강제 해제 가능), `--opt-in tail-vram`, `--opt-in pf_hi`; `--opt-in relax`는 요청별 `"vx_relax"` / `--relax`의 `0.30` 하한을 추가 해제합니다.
- **`--mode reproducible` *(비트 단위 재현 모드)***:
  - 런타임 자동 튜닝·온라인 재계획·동적 작업 훔치기 경합을 끄고 투기 깊이를 `0`으로 고정하며 고정 R-버킷 배치 불변 환원 순서를 강제합니다.
- **`--mode exact` *(Volta `sm_70` 참조 검증 무손실 모드)***:
  - 전 구간 **FP32 KV 캐시**를 강제하고 모든 손실 최적화를 끈 뒤, `sm_70`에서 $\text{KL} \le 0.001$로 인증된 `Precision::Exact` 커널만 선택합니다(`gemv` 10종 [`Q6_K`, `BF16`, `F32`, `Q2_0`, `IQ3_S`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q8_0`, `IQ4_NL`], `pf_gemm_hilo` 14종 GGUF [`F32`, `BF16`, `Q8_0`, `IQ4_NL`, `Q2_0`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`] + `NL3_32`/`NL3_8` 및 `_L4` 3종, `expert_gate_up` 9종 [`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q8_0`, `NL3_32`, `NL3_8`], `expert_down` 3종 [`IQ4_NL`, `Q2_0`, `Q8_0`], `AVX2` 호스트 CPU `s3_cpu_gu` 9 / `s3_cpu_down` 3). 그 외 `Precision::Unverified` 포맷은 `--mode exact`에서 `--verify`가 필요합니다.

---

### 주요 아키텍처 특징

- **Volta `sm_70` 텐서 코어 및 고비트 커널 스위트 (`src/arch/volta/`, `src/kern/`)**:
  - V100의 80 SM과 48/96 KB 공유 메모리 뱅크에 맞춘 수작업 `mma.sync.aligned.m8n8k4` FP16 텐서 코어 커널(`hc_tc_volta.cuh`, `l1x_tc2_volta.cuh`, `arch_tc2_table.cuh`).
  - `NL3`/`NL4`, `IQ2_*`/`IQ3_*`, `IQ4_XS`/`IQ4_NL`, `Q2_0`, `Q5_0`, `Q6_K`, `Q8_0`, `MXFP4`, `NVFP4`, `BF16`, `F16`을 포괄하는 `T64` 공유 메모리 언팩 동적-`NB` MoE 프리필(`arch_pf_gemm_hook.cuh`) 및 v4 `DN4` 다운 프로젝션(`IQ4_NL`..`Q8_0`, `BF16`, `F16`).
- **3계층 이동 시장 (`VRAM <-> RAM <-> SSD`, `src/offload/`, `src/tier/`)**:
  - 모든 VRAM·고정 RAM·SSD 슬롯을 창당 절감 핵심 경로 시간으로 통합 가격 책정하며, 무-라이트백 클린 축출(`VX_S3_ZERO_WRITEBACK=1`)과 인기도 기반 정적 배타 배치를 지원합니다.
  - **NUMA 지역 AVX2 CPU 오프로드 (`src/offload/cpu_kernels.cpp`)**: MoE 미스를 NUMA 지역 AVX2 CPU 워커 큐(v0.1.3 bit-exact inline `Q4_K`/`Q5_K`/`Q6_K` 및 `Q8_0`/`BF16`, `IQ` INT8 레인 포함)와 비동기 PCIe H2D 풀로 자동 분배합니다.
  - **Linux 스토리지 계층 (`src/tier/`)**: 병렬 슬랩 언팩, 인접 읽기 병합, 스레드별 `io_uring`(`seccomp` 시 `pread` 폴백), 선택적 런타임 `dlopen("libcufile.so")` GDS, 다중 NVMe 스트라이핑.
- **투기적 디코딩 (`src/spec/`) 및 청크 프리필 (`src/prefill/`)**:
  - 동적 MTP 후보 트리 + 선택형 Linux `4+1` DFlash2 블록-16 조기 탭 스트리밍 및 `T1` 조건부 DMTP 병렬 연속 드래프터(S4 5-레이어 탭 추출 `VX_DFLASH2_S4_PREFILL=1` 및 `VX_DMTP_BATCH_MIN_CAP=4` 자동 폴백), 토큰 재활용, 산문 N-그램 매칭, 제로카피 프론티어 커밋, GPU 샘플러(그리디·온도·top-p·top-k·min-p·페널티·DRY·`logit_bias`·GBNF/JSON 스키마 마스크).
  - 30종+ 전 GGUF 포맷 계층 순서 S4 청크 프리필(단일 GPU·`PP`·`TP+EP` 및 임의 멀티-그룹 `Hybrid` `StageGroup` 체인, 지연 예약 0바이트), GDN 청크 텐서 코어 프리필(`pf_gdn_gch6`, 무손실 FP32 오버플로 폴백), 128K 분할 선택 QSA 인덱싱, 유휴 작업 공간 대여(`ws_lend`), 디코드 인터리빙 프리필(`VX_PREFILL_INTERLEAVE=1`).
- **무플래그 다중 GPU 병렬화 (`src/multi/`, `--stages auto`)**:
  - 기동 프로브(NVML 원격 PCI NVLink 아일랜드 식별 + 실측 P2P 대역폭 판별, 하드웨어·CPU 친화도 지문 캐시)로 전체 GPU 풀에서 최대 NVLink 클리크를 추출해 다음 구성을 자동 선택합니다: 풀-VRAM **`TP+EP`**(`K ∈ {2, 4, 8}` NVLink 2.0 직접 P2P 및 `K ∈ {2, 4}` 순수 PCIe Multi-SM Zero-Bounce Host-L3 AllReduce + True-NUMA 할당기 + 엄격 `AMD-Vi`/`VT-d` IOMMU 호환 P2P-DMA 제로), 다중 아일랜드 **`Dual TP+EP`** 및 **`Auto-Hybrid`** 체인(`TP-4 -> TP-4`, `TP-4 -> TP-2`, `PP + TP-4`, `PP + Dual TP-2 -> TP-2` 등 `StageGroup` 시퀀스 + 그룹 단위 L1 웨이브프런트 중첩 + 풀 Hybrid S4 청크 프리필 + `--parallel hybrid --split CUTS@G0+G1+...` 명시 제어), 비동기 2-레인 동시 서빙(`VX_PP_LANES`) 및 최대-VRAM 종단 배치를 갖춘 **`PP`**, 그리고 NVLink 아일랜드를 보존하는 **`--replicas N`** DP 분할.
- **OpenAI · Ollama 호환 HTTP 서버 (`src/serve/`)**:
  - `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/status`, `/health`(장치 고장 시 `503`), `/v1/cancel`, `/v1/sleep`, `/v1/wake`, `/tokenize`, `/detokenize`, Ollama `/api/chat`, `/api/generate`, `/api/tags`, `/api/version`, `/api/ps`, `/api/show`, `<tool_call>` 파싱, `<think>...</think>` 분리, CoW 페이지드 KV 수락 제어, 단일·`PP`·`TP+EP`·`Hybrid` 전 모드 CoW 기수 프리픽스 캐싱 및 다중 랭크 스냅샷, 유휴 절전/복귀(`vx ctl sleep|wake`).

---

### 빌드 방법 (Linux `x86_64` · Volta `sm_70` · CUDA 12.8 / 12.9)

#### 사전 요구 사항
- **CMake**: `>= 3.24` (Ninja 권장: `-G Ninja`)
- **CUDA Toolkit**: **CUDA 12.8 또는 CUDA 12.9** (정적 `cudart`, 컴파일 시 cuBLAS/cuDNN/CUTLASS 링크 의존성 없음; 런타임 `libcublas.so.12` 선택적 `dlopen` 지원 및 내장 Volta 텐서 코어 커널 자동 폴백). *CUDA 13.x에서는 `sm_70`이 제거되었습니다.*
- **NVIDIA 드라이버**: Linux `>= 525.60.13` 및 `< R590`, **NVIDIA 독점 커널 모듈** 필수(`nvidia-open`은 Volta 미지원; 필요 시 `--ignore-driver`로 우회 가능).
- **C++20 호스트 컴파일러**: `GCC 13–14` 또는 `Clang 17–19`. 기본 `g++`가 GCC 15+인 배포판(Ubuntu 25.10+, Fedora 42+, Arch)에서는 `g++-14`(또는 `clang++-19`)를 설치해 두 컴파일러 플래그를 함께 지정하세요:
  ```bash
  cmake -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14
  ```

#### 1. 기본 Volta `sm_70` 릴리스 빌드
`cmake/fork_default.cmake`가 자동으로 `CX_ARCH_PACK=volta` 및 `CX_CUDA_ARCH=70-real`(Tesla V100 / Titan V 순수 `sm_70` SASS)을 설정합니다:

```bash
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-volta -j
# 선택 설치 (<prefix>/bin 및 <prefix>/share/voltaxceed)
cmake --install build-volta --prefix /opt/voltaxceed
```

생성 실행 파일: **`vx`** (통합 CLI·채팅·계획기·시뮬레이터·HTTP 서버), **`vx-serve`** (단독 서버), 하위 드라이버 **`vx-spec`**, **`vx-tier`**, **`vx-prefill`**. `-DVX_WERROR=ON`으로 C++ 컴파일러 경고 제로 빌드(`-Werror` / `/WX`)를 강제하거나 `-DCX_ENABLE_DFLASH2=OFF`로 DFlash2 플러그인을 제외할 수 있습니다.

#### 2. CUDA 없는 호스트 전용 빌드 (`-DVX_CUDA=OFF`)
GPU 없이 단위 테스트(`ctest`, `9/9`), 결정론 정책 시뮬레이터(`vx sim`), GGUF 검사(`vx inspect`), 가상 메모리 계획(`vx plan --cards ...`), 모의 백엔드 서버 테스트(`vx serve --backend mock`)를 실행할 때 사용합니다:

```bash
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
./build-host/vx sim
```

---

### CLI 명령어 요약

| 명령어 | 설명 및 실행 예시 |
| :--- | :--- |
| **`vx probe`** | V100 GPU, VRAM, NUMA/CPU 토폴로지, 호스트 RAM 대역폭 곡선, PCIe H2D/D2H·GPU HBM 대역폭, P2P/NVLink 2.0/PLX 토폴로지를 측정합니다.<br>`./build-volta/vx probe [--remeasure] [--no-mem] [--no-link] [--json probe.json]` |
| **`vx plan`** | 장착 하드웨어(`--notice`) 또는 가상 V100 구성(`--cards`, `--ram`)의 3계층 메모리 원장(`V`/`VR`/`VRS`)·상주율·적중률 $h(f)$을 산출합니다.<br>`./build-volta/vx plan <model.gguf> [--ctx 8192] [--slots 8] [--kv f16\|k32\|f32\|i8] [--notice]`<br>`./build-volta/vx plan <model.gguf> --cards 16,16,32 --ram 128 --ctx 8192` |
| **`vx sim`** | 단일·다중 GPU, 비대칭, 협대역 링크 시나리오에서 계획기·예산 불변성 검증 스위트를 실행합니다(`CUDA` 및 `-DVX_CUDA=OFF`).<br>`./build-volta/vx sim` |
| **`vx chat`** | V100 직접 구동(전문가 캐시 최대화를 위해 기본 1슬롯) 또는 실행 중인 `vx serve` 데몬 접속 대화형 터미널 채팅.<br>`./build-volta/vx chat <model.gguf> [--drafter mtp.vxd] [--stages auto] [--max-tokens 1024] [--no-think]`<br>`./build-volta/vx chat --url http://127.0.0.1:8080/v1` |
| **`vx serve`** | OpenAI·Ollama 호환 HTTP 서버를 기동합니다(`< 7 GB -> 1×4096`, `7..13 GB -> 2×4096`, `>= 13 GB -> 최대 8×8192`).<br>`./build-volta/vx serve <model.gguf> [--drafter mtp.vxd] [--host 127.0.0.1] [--port 8080] [--api-key SECRET] [--cors-allow-origin http://localhost:3000] [--stages auto] [--ctx 8192]` |
| **`vx bench`** | 다중 요청 서빙 벤치마크를 실행합니다(`default` 무제약 그리디에서 `relax` `R=0.30, prose=0.10` 기본 ON; 무손실은 `--no-relax`, GPU 미사용은 `--backend mock`).<br>`./build-volta/vx bench <model.gguf> [--drafter mtp.vxd] --set prompts.json [--n 1,2,4,8] [--max-tokens 128] [--out results.json]` |
| **`vx run`** | 저수준 토큰-ID 파일 실행기(`int32`), CPU FP32 KL 대조(`--kl-ref`), 배치 불변성 검사.<br>`./build-volta/vx run <model.gguf> --prompts p1.tok [--gen 64] [--bench 128] [--timing] [--check-invariance]` |
| **`vx gpu-kcheck`** | 30종+ 전 포맷의 역양자화, 4종 런타임 KV 모드, 다단계 GDN, 라우터 동기화, GEMV 정확도를 CPU FP32/FP64 참조와 대조 검증합니다.<br>`./build-volta/vx gpu-kcheck <model.gguf> [--device 0] [--rows 64] [--timing]` |
| **`vx stage-plan`**<br>**`vx stage-trial`** | 다중 GPU 파이프라인 계층 분할 후보를 조회하거나 실측합니다.<br>`./build-volta/vx stage-plan <model.gguf> (--cards 0,1 \| --what-if 16x8,32x8)`<br>`./build-volta/vx stage-trial <model.gguf> --cards 0,1 --prompts p1.tok --bench 32` |
| **`vx inspect`** | GGUF 샤드 레이아웃, 텐서 바인딩, 계층 패턴(`GDN`/`QSA`), 바이트 내역을 검증합니다.<br>`./build-volta/vx inspect <model.gguf> [--json inspect.json]` |
| **`vx ctl`** | 실행 중인 `vx serve` 데몬을 제어합니다(`status`, `sleep`, `wake`, `cancel <id>`).<br>`./build-volta/vx ctl status [--url http://127.0.0.1:8080]` |
| **`vx fetch-mtp`** | Hugging Face에서 31개 BF16 MTP 드래프터 텐서(`~5.21 GB`, `de4b8e4d` SHA-256 검증)를 내려받습니다.<br>`./build-volta/vx fetch-mtp ./mtp_raw [--yes] [--conns 4]` |

---

### 런타임 튜닝 플래그 및 환경 변수

#### 주요 CLI 플래그
- **`--stages auto`** *(또는 `--stages 0,1,...`, `--split auto|B1,B2,...|CUTS@G0+G1+...`, `--parallel auto|pp|tp_ep|hybrid`, `--stage-link auto|p2p|host`, `--replicas auto|N`)*:
  단일 GPU 오프로딩, 풀-VRAM `TP+EP`(NVLink 2.0 또는 순수 PCIe Host-L3), 다중 아일랜드 `Dual TP+EP` · 클리크 인식 `Auto-Hybrid` 체인(또는 `--parallel hybrid --split 24@4+4` / `10,29@1+2+2` 명시 지정), 여유-인식 `PP`(엄격 IOMMU 호스트 스테이징·최대 VRAM 종단 배치), NVLink 아일랜드 보존 DP 복제본(`--replicas N`)을 자동 계획합니다.
- **`--kv f16|k32|f32|i8|auto`**:
  런타임 KV 캐시 정밀도를 선택합니다(`f16` 기본; `k32` 옵트인 FP32 K + FP16 V; `f32` 무손실, `--mode exact` 강제; `i8`은 `--mode default --opt-in kv_int8` 필요).
- **`--api-key <key>`** · **`--cors-allow-origin <origin>`**:
  Bearer/API-Key 인증(비-루프백 `--host` 및 프록시 `Host` 헤더 인가 필수)과 CORS `Access-Control-Allow-Origin` 헤더를 설정합니다.
- **`--expert-ram-gb <GB>`** · **`--expert-vram-gb <GB>`**:
  라우팅 MoE 전문가용 호스트 고정 RAM 풀 또는 GPU VRAM 캐시 상한을 지정합니다(`-1` = 자동).
- **`--max-context <tokens>`** *(또는 `--ctx <tokens>`)*:
  슬롯당 최대 문맥 길이를 지정합니다(`VX_AUTO_MAX_CONTEXT=1` 시 VRAM에 맞춰 자동 클램프).
- **`--track-opt s3:auto_policy=2`** *(및 `s3:` 세부 옵션)*:
  오프로딩 정책을 제어합니다(`s3:cpus=0-7;policy=waterfill;pf_slots=1;cross_node=0`).
- **`--no-relax`**, **`--disable <name>`**, **`--opt-in <feature>`**:
  기본 ON 그리디 `relax` 해제, 개별 커널·손실 항목 비활성화(`--disable tail-depth-r6`, `--disable cpu-act-q8`), 또는 옵트인 기능 활성화(`--opt-in kv_int8`, `--opt-in kv_k32`, `--opt-in gdn-fp16`, `--opt-in tail-vram`, `--opt-in pf_hi`, `--opt-in relax`).

#### 주요 환경 변수
| 환경 변수 | 기본값 | 설명 |
| :--- | :--- | :--- |
| **`VX_DEFAULT_RELAX`** | `1` | `0`은 기본 ON 그리디 `relax` 비활성화(`--no-relax`); 0 이외 값은 무제약 그리디 `default` 모드에서 `relax`(`R=0.30, prose=0.10`)를 유지합니다. |
| **`VX_L1_PW`** | `auto` (`PP-2+` / 다중 그룹 `Hybrid` 시 `1`) | 다중 GPU **L1 파이프라인 웨이브프런트** 모드(`0` = 직렬, `1` = 스테이지 중첩 웨이브프런트). |
| **`VX_PP_LANES`** | `1` *(`default` 자동 프로브)* | 비동기 **2-레인 `PP` 동시 서빙**(`1` = `N >= 2`에서 `Stage 0..N-2`와 드래프터를 `Stage N-1` 뒤에 중첩하고 1L/2L 경합을 자동 판별; `0` = 비활성; `reproducible`/`exact`는 OFF). |
| **`VX_AUTO_TP_EP`** | `1` | `--stages auto --parallel auto`에서 NVLink(`K ∈ {2,4,8}`) 및 순수 PCIe(`K ∈ {2,4}`, `>= 6 GB/s`) 환경의 자동 `TP+EP` · 다중 아일랜드 `Dual TP+EP` · 클리크 인식 `Hybrid` 선택 활성화(`0` = `PP` 유지). |
| **`VX_TP_HOST_FP16`** | `0` | 순수 PCIe Host-L3 AllReduce 전송 정밀도(`0` = 무손실 FP32 기본; `2` = FP16 D2H/FP32 H2D; `1` = 전구간 FP16으로 공유 Gen3 x16에서 NVLink의 ~86–90% 처리량 달성). |
| **`VX_CUBLAS_LIB`** | *(자동 탐색)* | 선택적 `libcublas.so.12` 명시 경로(미지정 시 `LD_LIBRARY_PATH` / ELF `RUNPATH` / `ld.so.cache`, `CUDA_HOME`/`CUDA_PATH`/`CUDAToolkit_ROOT`, `/usr/local/cuda/lib64`, `dladdr(&cudaGetDevice)` 디렉터리(정적 `cudart` 빌드 시 실행 파일 디렉터리, 동적 링크 시 `libcudart` 디렉터리) 순으로 탐색). |
| **`VX_PIPE_ALLVRAM_CHAIN3`** | `1` | 고상주(`fv >= 0.85`) 다중 GPU 파이프라인에서 3토큰 체인 투기 유지(`0` = 비활성). |
| **`VX_PF_SHORT_MAX`** | *(자동: RAM 오프로드 `32..256`, SSD 티어 `32`, 풀-VRAM `ws_lend`/`pos>0` `256`)* | 비-재현 `--mode default`에서 S4 청크 프리필 전환 전 디코드 그래프의 `CertainChain`으로 처리할 최대 프롬프트 길이(`--mode reproducible`/`--mode exact`는 S4 가용 시 우회; 풀-VRAM `TP+EP`/`Hybrid`는 `VX_PF_TPEP_SHORT_MAX` 기본 `256` 사용; `VX_AUTO_PF_SHORT_CAP=0`은 `pf_short_max` 미지정 직접 `SpecEngine`/`vx-spec` 전용이며 `vx serve`에서는 `VX_PF_SHORT_MAX=32` 사용). |
| **`VX_PF_F32_TC`** | `0` | `F32` 2D 가중치용 옵트인 `Unverified` 22비트 텐서 코어 프리필/다중 행 GEMM(`1`은 `default` + `--verify` 필요). |
| **`VX_S3`** | *(비어 있음)* | `--track-opt s3:...`의 환경 변수 대응(예: `VX_S3="auto_policy=2;cpus=0-7"`). |
| **`VX_S3_CROSS_NUMA`** | `0` | 기본값은 CPU 워커를 V100의 주 NUMA 노드에 고정(`1` = 동일 소켓 타 NUMA 노드 확장). |
| **`VX_CPU_ISA`** | `auto` (`avx2`) | FP32·INT8 CPU 오프로드 커널 ISA 선택(`avx2`, `scalar`, 또는 지원 CPU에서 옵트인 `avxvnni`, `avx512vnni`, `avx512`). |
| **`VX_DRAFTER`** / **`VX_POPULARITY`** / **`VX_ASSETS_DIR`** | *(자동 탐색)* | `.vxd` MTP 드래프터, 전문가 인기도 파일, 또는 이동된 `assets/` 디렉터리 기본 경로. |
| **`VX_DFLASH2_MODEL`** / **`VX_DFLASH2_VOCAB`** / **`VX_DFLASH2_DEVICE`** | *(미설정)* | `4+1` 하이브리드용 DFlash2 또는 DMTP(`mtp_prefix_conditioner` 자동 감지) 모델 디렉터리, 64K 어휘 파일, 보조 V100 장치 번호. |
| **`VX_DFLASH2_S4_PREFILL`** | `1` | 텐서 코어 S4 청크 프리필 중 DFlash2/DMTP 5-레이어(`L5/15/25/35/45`) 컨텍스트 탭을 직접 추출(`0` = `CertainChain` 프리필 사용; `12K` TTFT `4.46×` 단축). |
| **`VX_DMTP_BATCH_MIN_CAP`** | `4` | `N > 1` 멀티슬롯 배치 DMTP의 요청당 최소 드래프트 예산(`cap < 4`, 예: `N >= 4` 구간에서는 D2H/주입 오버헤드 없이 Native MTP로 자동 폴백). |
| **`VX_DMTP_MIN_T1_P`** / **`VX_DMTP_MIN_T1_P_RELAX`** | `0.55` / `0.40` | Native MTP `T1` 신뢰도 게이트(임계 미만 저신뢰 산문은 순차 MTP로 폴백; `VX_DMTP_FULL=1`은 전체 `B-2` 블록 방출; `VX_DMTP_P2P=1`, `VX_DMTP_EARLY_KICK=1`, `VX_DMTP_BUCKET_COST=1` 기본 ON). |
| **`VX_POP_AUTOCACHE`** | `0` | `1` 설정 시 정상 종료 시 `VX_PROBE_CACHE_DIR` 아래에 30일 만료 EWMA 관측 라우팅 인기도 캐시를 저장합니다. |
| **`VX_KV_DTYPE`** | *(미설정)* (`f16`; `exact`=`f32`) | 런타임 KV 캐시 정밀도(`f16`, `k32`, `f32`, `i8`, 또는 `auto`). |
| **`VX_GDN_STATE_FP16`** | `0` | 스크래치·스냅샷·기수 캐시 GDN 순환 상태의 옵트인 IEEE `fp16` 압축(비-재현 `default` 모드에서 `--opt-in gdn-fp16`으로 활성화; `1` 단독 지정은 거부되며 `0`은 강제 해제). |
| **`VX_SERVE_MULTI_SPEC`** | `0` | 비-티어 `residency >= 0.80` 단일 레인에서 `5..8`개 동시 요청 `<= 1`노드 옵트인(2-레인 `PP` 오프로딩은 `residency >= 0.80`·`rows >= 8`에서 레인당 `3..4`개 / 합계 `5..8`개 `<= 1`노드 해제; `residency < 0.45`는 `>= 3`개 `0` 유지; `VX_SCHED_MULTI_MODE=0`은 스케줄러 측 공정 분배 제한만 해제). |
| **`VX_AUTO_KV_BUDGET`** | `1` | 어텐션 HBM + 오프로딩 기울기 솔버로 기본 서빙 슬롯 및 문맥 길이를 산정합니다(`0` = 고정 기본값). |
| **`VX_STARTUP_TRIAL`** | `auto` | 캐시된 기동 트라이얼 승자 로드; `1`은 기동 시 12창(워밍업 4창 + 측정 8창) 라이브 마이크로 트라이얼 강제 실행(`0` = 비활성). |
| **`VX_ONLINE_REPLAN`** | `1` | 창 EWMA 잔차가 **`20%`**를 지속 초과하면 오프로딩 대역폭·분할 추정치를 재보정합니다(`0` = 비활성; `reproducible`/`exact` OFF). |
| **`VX_PAGED_KV`** / **`VX_RADIX_CACHE`** | `1` | 64토큰 참조 카운팅 물리 KV 페이지 풀과 Copy-on-Write 기수 프리픽스 캐시 활성화(`0` = 비활성). |
| **`VX_PREFILL_INTERLEAVE`** | `1` | 디코드 중 유입되는 긴 프롬프트 프리필을 청크 단위로 인터리빙(`0` = 비활성). |
| **`VX_PF_GCH6`** | `1` | Volta 텐서 코어 청크 GDN 순환 프리필(`pf_gdn_gch6`) 활성화(`0` = 순차 루프). |
| **`VX_FAST_LOAD`** / **`VX_MMAP_PREFETCH`** | `1` | GGUF 샤드 순차 선취(`MADV_SEQUENTIAL` / `POSIX_FADV_WILLNEED`) 및 허용 NUMA CPU 스레드 병렬 초기 적재(`0` = 비활성). |
| **`VX_PROBE_CACHE_DIR`** | `~/.cache/voltaxceed` | 하드웨어·CPU 친화도 프로브 및 자동 튜닝 캐시 디렉터리(`$XDG_CACHE_HOME/voltaxceed` 또는 `~/.cache/voltaxceed`). |
| **`VX_SIM_VRAM_GB`** / **`VX_SIM_LINK_GBS`** | *(미설정)* | 시험용 카드별 가용 VRAM 상한(예: `12`, `16,32`) 또는 계획기 PCIe 대역폭(GB/s) 재정의. |

> **내부 `VX_*` 환경 변수 안내**: 위 표에 문서화된 CLI 플래그와 `VX_*` 환경 변수만 공식 지원되는 공개 설정 인터페이스입니다. 소스 트리 내부의 미문서화 `VX_*` 진단·실험용 변수는 예고 없이 변경되거나 제거될 수 있습니다(내부 결함 주입 훅은 `-DVX_ENABLE_TEST_HOOKS=ON` 미지정 시 컴파일에서 제외됩니다).

---

### 라이선스

MIT License. 라이선스 전문과 차용 구성 요소의 출처 고지는 [LICENSE](LICENSE) 및 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 파일을 참고하세요.
