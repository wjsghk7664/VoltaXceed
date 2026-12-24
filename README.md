# VoltaXceed

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#scope--requirements"><img src="https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg" alt="Target: NVIDIA Volta sm_70" /></a>
  <a href="docs/CLI_AND_ENV.md#1-build-instructions-linux-x86_64--volta-sm_70--cuda-128--129"><img src="https://img.shields.io/badge/CUDA-12.8%20%7C%2012.9-blue.svg" alt="CUDA 12.8 | 12.9" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>

**VoltaXceed** is a standalone C++20/CUDA inference engine engineered specifically for **NVIDIA Volta (`sm_70`: Tesla V100 16/32 GB, Titan V)** GPUs.

- **Models**: Runs **Qwen4-35B-A3B**, **Qwen3.8-Flash-Next (120B)**, **Mistral 5 (`95B` & `Flash-422B`)**, and **DeepSeek-V4.1-Flash** at maximum throughput.
- **Kernels & Offload**: Native **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** Direct-`HMMA.884` Tensor Core kernels and automatic 3-tier `VRAM ↔ Pinned RAM ↔ SSD` offloading.
- **Speculation & Serving**: Speculative decoding (`DFlash2-B16` / `DMTP` / Native `MTP`), prompt-aware `--lang-guard`, and an OpenAI/Anthropic/Ollama-compatible HTTP server.

**Jump to:** [Quick Start](#quick-start) · [1,000+ tok/s Showcase](#volta-sm_70-showcase-100226-toks-on-tesla-v100) · [Benchmarks](#standard-pure-factory-stock-benchmarks) · [Setup Cheat-Sheet](#optimal-setup-cheat-sheet-sm_70-v100) · [What's New](#whats-new-in-v045) · [Docs](#documentation-map)

---

## Volta `sm_70` Showcase: `1,002.26 tok/s` on Tesla V100

<p align="center">
  <img src="assets/voltaxceed_qwen4_1000tok_live.gif" alt="VoltaXceed Live 1,000+ tok/s Decode on NVIDIA Tesla V100" width="92%" />
</p>

Running **`Qwen4-35B-A3B-KO`** ([VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) · [VTQ 1.0](https://github.com/wjsghk7664/VTQ)) on **`6× Tesla V100-SXM2-16GB`** (`4× TP-EP-4` Target + `2×` Dual-GPU `DFlash2-B16` Lookahead, `100% ALL-VRAM`, `ECC DBE = 0`):

- **Clock-Tuned (`volta-doctor`, within factory `300 W` TDP & stock VFE voltage)**:
  - Single-stream Relaxed (`C=1`, `T=0.0`, `--relax 0.30 --relax-prose 0.10`, pre-`v0.4.2` relaxed profile): **`1,002.26 tok/s`** (`E[τ]=11.59`, `3/3` reps `> 1,001 tok/s`, `TTFT = 62.0 ms`)
  - **100% Strict Lossless (`v0.4.2` default / `--no-relax`)**: **`886.28 tok/s`** (EN Code) / **`872.72 tok/s`** (KO Struct) — exact `256/256` match vs target
  - **`T=0.7` Lossless Sampling**: **`804.50 tok/s`** (KO Struct)
  - **Pure Prefill (`vx-prefill --opt-in pf_hi`)**: **`10,148.6 tok/s`** (`4K`, `0.404 s`) · **`8,699.7`** (`16K`) · **`8,537.0`** (`32K`)
- **100% Pure Factory Stock (`300 W` TDP, `877.5 MHz` HBM2, `<= 1,530 MHz` SM, zero OC)**:
  - Relaxed (`4+2`, `--relax 0.30 --relax-prose 0.10`): **`797.67 tok/s`** (`E[τ]=10.52`) · **Strict Lossless (`v0.4.2` default / `--no-relax`)**: **`748.34 tok/s`** (`4+1`) / **`745.71 tok/s`** (`4+2`)
  - **Pure Prefill (`4K`)**: **`9,297.7 tok/s`** (`0.441 s`)
- Full 10-domain tables, hardware disclosure, and reproduction steps: **[docs/SHOWCASE_QWEN4_1000TOK_V100.md](docs/SHOWCASE_QWEN4_1000TOK_V100.md)** ([volta-doctor](https://github.com/wjsghk7664/volta-doctor))

---

## Quick Start

### 1. Build (Linux `x86_64`, CUDA 12.8 / 12.9, GCC 13–14)

```bash
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-volta -j
```

> [!NOTE]
> No Volta GPU on the build machine? Pass `-DVX_CUDA=OFF` to build host-only tools (`ctest`, `vx sim`, `vx inspect`, `vx plan --cards ...`).

### 2. Pull a Pre-Quantized Model & Speculative Drafter

```bash
# List curated Hugging Face presets (resumable + SHA-256 verified)
./build-volta/vx pull --list

# Qwen4-35B-A3B VTQ 5.1bpw + recommended Block-16 DFlash2 drafter
./build-volta/vx pull qwen4-vtq-5.1bpw --dir ./models/qwen4-vtq51 --yes
./build-volta/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16 --yes
```

<details>
<summary><b>Curated Companion Model &amp; Drafter Catalog (Hugging Face: <code>karwin7664</code>)</b></summary>

- **Qwen4-35B-A3B** *(embedded official Dec 7 MTP `e45bb95` + `DFlash2-B16` + community GGUFs)*:
  - **VTQ 1.0 (`2.2 → 5.1 bpw`, encoder: [wjsghk7664/VTQ](https://github.com/wjsghk7664/VTQ))**: [5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw), [4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw), [4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw), [3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.7bpw), [3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.4bpw), [2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.8bpw), [2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw)
  - **Block-16 Drafters**: [DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) (`790 MB`, `vx pull qwen4-dflash2-b16`, recommended), [DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16) (`vx pull qwen4-dmtp-b16`), [DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4) (`vx pull qwen4-dmtp-v4`)
  - **FITQ-128 & `Q8_0`**: [FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw) (`vx pull qwen4-4.2bpw`), [FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw), [FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw), [Q8_0](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0) (`38.13 GB` core)
- **Qwen3.8-Flash-Next (`120B MoE`, bundled `mtp.vxd`)**:
  - **VTQ 1.0**: [3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw) (`55.05 GB`, `vx pull flash-vtq-3.4bpw`, canonical `64 GB` / `1×` / `2×` baseline), [5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-5.1bpw) (`96 GB`), [4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.2bpw) (`80 GB` `1+4` Hybrid), [2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.2bpw) (`48 GB`)
  - **FITQ-128 & `NL3`**: [FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) (`vx pull flash-3.4bpw`), [NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256) (`55.5 GB`), [NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS) (`46.5 GB`)
- **Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`, `mistral5` + `mistral5_mtp`)**:
  - Routed MoE experts in `VTQ 1.0` (`VTQ_T2..T5`), dense/attention/head in `Q8_0`/`F16`/`BF16`/`F32`; sidecar `mistral5_mtp` auto-discovered via `mistral5.mtp.file`
- Complete catalog: **[docs/MODELS.md](docs/MODELS.md)**

</details>

### 3. Inspect Hardware, Chat, or Start the HTTP Server

```bash
# 1. Inspect detected V100 GPUs, public VX_* env vars, and 3-tier memory plan
./build-volta/vx probe
./build-volta/vx env
./build-volta/vx plan ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf --notice

# 2. Interactive terminal chat (strict lossless greedy)
./build-volta/vx chat /path/to/model-00001.gguf \
  --stages auto --lang-guard auto --temperature 0 --no-relax

# 3. OpenAI / Anthropic / Ollama HTTP server on 127.0.0.1:8080 (with /metrics & streaming tool calls)
./build-volta/vx serve /path/to/model-00001.gguf \
  --stages auto --lang-guard auto \
  --temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05 \
  --host 127.0.0.1 --port 8080
```

> [!TIP]
> **Output Quality & Language Guard:**
>
> - **Pure-Korean chat** *(zero unwanted English/foreign leaks; auto-disarms on code/EN)*: `--lang-guard auto-ko-only`
>
> - **Global English-only** *(blocks Hangul/CJK + auto-selects pure-EN 64K draft vocab)*: `--lang-guard auto-en`
>
> - Recommended sampler settings (`repetition_penalty=1.0`, optional `--dry-multiplier 0.6`) and client tips: **[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)**

---

## Scope & Requirements

VoltaXceed is intentionally specialized for Volta (`sm_70`) rather than a general-purpose framework:

- **GPU**: NVIDIA Volta `sm_70` (`Tesla V100-SXM2 / PCIe 16/32 GB`, `Titan V 12 GB`).
- **Platform**: Linux `x86_64` (`AVX2`), **CUDA 12.8 / 12.9** *(CUDA 13.x dropped `sm_70`)*, and NVIDIA proprietary driver **`< R590`** *(`nvidia-open` does not support Volta)*.
- **Supported Architectures**:
  - **`qwen4exp`**: `Qwen4-35B-A3B` (`40L / 256E`) and `Qwen3.8-Flash-Next` (`48L / 512E`) across **44 weight formats** (`1.5–16 bpw`: `VTQ_T2..T5`, `FITQ-128`, `NL3`/`NL4`, standard GGUF `IQ3_*..Q8_0/BF16`).
  - **`mistral5`**: `NemoChonk-Nano-95B-A7B-Preview` (`40L`) and `NemoChonk-Flash-422B-A24B-Preview` (`52L`: `40× GDP + 12× Sparse MQA/DSA`, `512E` ragged `pad128` `VTQ` / Neuron-Major `VTQ_NM`, Tekken v15, `mistral5_mtp`, 2-server RoCEv2 RDMA `vx m5-aux-worker` & `vx m5-pp-worker`).
  - **`deepseek_v41`**: `DeepSeek-V4.1-Flash` (`40L / 384E`, CSA2, `Engram` RAM sidecar, Multi-Tier `VTQ` `Opt265`, `DSpark-3L` + `TreeSpark`, 2-server RoCEv2 RDMA `vx ds41-aux-worker` & `vx ds41-pp-worker`).
- **CI & Reproducibility**:
  - GitHub Actions verifies host builds (`-DVX_CUDA=OFF`, `CTest 12/12`), ASan+UBSan, and `sm_70` CUDA 12.9 compile checks (`-DVX_WERROR=ON`).
  - Physical benchmarks use committed prompts in [`benchmarks/prompts/`](benchmarks/prompts/README.md) (`SHA256SUMS.txt`); see [docs/BENCHMARKS.md](docs/BENCHMARKS.md#6-reproducing-benchmarks--verification-gates).

---

## What's New in `v0.4.5`

- **Mistral 5 General Topology-Adaptive Multi-Stage Hybrid `TP × PP` & 2-Node `40GbE RoCEv2 PP` + Native `mistral5_mtp` (`--pp-peer`, `vx m5-pp-worker`)**:
  - Auto-groups NVLink cliques, PCIe P2P / strict-IOMMU boundaries, and heterogeneous VRAM tiers across 1-node pure `PP-N`, 1-node hybrid `TP × PP`, and 2-node `40GbE/RoCEv2` clusters with an exact DP layer-cut planner, per-stage CUDA Graphs (`graph=pp-stage+mtp`), `q4h=1` private Q4S drafter `lm_head`, and zero-RTT piggybacked commits.
  - **Topology-Adaptive Pipeline Direction (`Remote-Head → Local-NV4-Tail`, `VX_M5_PP_REMOTE_HEAD=auto`)**: Places `lm_head` (`V/4`) + 1-Graph fused `mistral5_mtp` (`d=3..6`) locally on the higher-bandwidth `4× NVLink4` node. On `9× V100` `NemoChonk-Flash-422B` (`100.0%` All-VRAM, zero env overrides, strict lossless): **`88.79 tok/s`** `T=0.0` / **`88.45 tok/s`** `T=0.7` 10-domain avg (peak **`137.90 tok/s`**, `256/256` bit-exact vs `RAW 54.21`), **`C=8` `196.26 / 214.09` overlap-dec**, and **`3,315.8 tok/s`** `32K` pure prefill (**`3,892.7 tok/s`** with `VX_M5_PP_REMOTE_HEAD=0`).
- **Mistral 5 Silicon-Floor Campaign (Waves 1A–3B)**:
  - Sorted-bucket & ragged banded `StridedBatched` cuBLAS MoE, Sequence-Parallel MoE, Volta `HMMA.884` LM-head (`N_TILES ∈ {1,2,4}`), multi-tile `Q8S HMMA` (`R <= 32`), and flat-row 32-slot verify pools (`-176 MB/GPU`).
  - **`Nano-95B 4.2bpw`** (`4× V100` NVLink2): **`7,313.7 / 6,615.8 / 6,837.0 tok/s`** `4K/16K/32K` prefill (`chunk=4096`), **`417.94 tok/s`** `C=1` (`6×` **`428.74`**), and **`1,162.05 / 1,353.09 tok/s`** `C=16` 1-Graph lossless.
  - **`Flash-422B VTQ_NM`** (`9× V100` `4+2+3R` `100%` All-VRAM): **`2,615.5 / 2,590.1 / 2,525.3 tok/s`** prefill, **`147.69 avg / 220.39 peak tok/s`** `T=0.0`, **`138.29 tok/s`** `T=0.7`, and **`298.28 / 318.97 tok/s`** `C=8`.
- **DeepSeek-V4.1-Flash 2-Node RoCEv2 PP (`3,894.7 tok/s` `32K` Prefill) & Volta `sm_70` Hyper-Absorption**:
  - `9× V100` `DeepSeek-V4.1-Flash` 2-Node PP reaches `100%` All-VRAM (`0%` CPU offload), **`2,204.8 / 3,465.7 / 3,894.7 tok/s`** `4K/16K/32K` prefill, and **`123.83 tok/s`** `T=0.0` lossless (`DSpark` + `TreeSpark`).
  - Added symmetric `LL16`, topology-adaptive `VX_DECODE_DCP`, `2D` KV block tables, OOM fault isolation + `DFlash2` eager fallback, `148` public `VX_*` env vars, and `vx plan` topology advisor ([CHANGELOG.md](CHANGELOG.md)).

<details>
<summary><b>Previous Release Highlights (<code>v0.4.4</code> · <code>v0.4.3</code> · <code>v0.4.2</code> · <code>v0.4.1</code> · <code>v0.4.0</code> · <code>v0.3.9</code> · <code>v0.3.8</code> · <code>v0.3.7</code> · <code>v0.3.6</code> · <code>v0.3.5</code>)</b></summary>

### `v0.4.4` — Default-ON `pf_hi` Prefill & Standard `llama.cpp` GGUF cuBLAS MoE

- Enabled 1-pass FP16 Tensor-Core S4 prefill (`pf_hi`, `KL_mean = 9.87e-3`) by default in `--mode default` while preserving 2-pass `HiLo` in strict modes (`exact`/`lossless`/`reproducible`).
- Extended 4-stream LPT `cublasGemmBatchedEx` MoE prefill to all standard row-major GGUF formats (`Q4_K`..`Q8_0`/`IQ4_XS`/`F16`/`BF16`) and raised `120B` `w_cache` row cap (`8192 → 16384`).

### `v0.4.3` — `4× V100-32GB NVLink` `VX_PF_TPEP_CUBLAS=1` Prefill Hotfix

- Fixed `cublasSetStream_v2` workspace-reset bug across TP+EP prefill, Mistral 5, and `DFlash2Engine`.
- Added pre-barrier `pf_tpep_cublas_prewarm()`, mid-barrier `no_alloc` guard, and fast-abort mapped-host `abort_flag` on NVLink GPU barriers.
- Added `x_hi_ext`/`can_hc_f16_io` corruption guards and model-aware 64K cuBLAS VRAM headroom budgeting.

### `v0.4.2` — 100% Lossless Serve Defaults, Tool/Think Hardening & Fault Isolation

- Switched `vx serve --mode default` to 100% lossless speculative acceptance (`relax_r=0.0, relax_r_prose=0.0`; opt into `--mode fast` or `--relax`).
- Enforced FP32 KV in `--mode lossless`/`--mode exact` across Qwen4 and Mistral 5.
- Unified thinking/reasoning sync with tool-block `<think>` guards and multi-token speculative budget clamping.
- Isolated recoverable per-request faults and fixed `KvTier::Ram` overflow, WDDM NVML clamping, and CUDA 13.x `fitq.h`.

### `v0.4.1` — Community Patch Release (`#49/#50/#52/#54/#55/#57/#61/#62`)

- `auto-ko-only` Qwen reasoning-effort preamble & `<think>` control-tag fixes (`#50`) and `4096` All-VRAM PP V-regime prefill chunking (`+20–53%`, `#52`).
- Majority-NUMA shared host mailboxes & `HostL3Reducer` locality (`#54`) and `PfHyperI8sBlk128` wire format (`#55`).
- Multi-GPU `vx-prefill --logits-out`/`--kl-ref` (`#57`), public `--mode exact` certification criteria (`#61`), and release-indexed [Community Benchmarks](docs/COMMUNITY_BENCHMARKS.md) (`#49`, `#62`).

### `v0.4.0` — Native Volta `Mistral 5` (`NemoChonk-Nano-95B-A7B-Preview`) & Asymmetric Hybrid `TP(N)+EP(N+K)`

- **Dedicated 6-TU Modular `src/mistral5/` Engine**:
  - `40L` hybrid (`32× GDP + 8× Sparse MQA/DSA`, `3`-stream Wide Residual, `512E` Latent MoE on `VTQ 1.0`).
  - `R_BLK=8` register-diet GEMV/LM-head, zero-stack `HMMA.884` VTQ/DSA/GDP prefill, **Tekken v15 (`tekken-num3`)**, and `[THINK]` / parallel `[TOOL_CALLS]` serving.
- **Multi-Slot (`wb=1..4`) 1-Graph GPU-Fused `MtpChain + Verify`**:
  - Mapped pinned-host `token_embd` (`0 B` VRAM), coalesced `MtpWarmupVerIdx` CUDA Graph warmup, and batched 24 B `LL8` argmax bridge.
  - `DFlash2` `SlotSnapshot` and `/v1/status` (`engine_detail`).
- **Generalized Asymmetric `TP(N)-NVLink + EP(N+K)-Asym` + `LL128_BF16`**:
  - Keeps all 40 Mixer+Dense layers on the pure `N× NVLink` clique (`LL128_BF16` on `4× NVLink`).
  - Runs parallel Routed-MoE on `K` PCIe GPUs via Direct-PUSH rings & 2-slice async P2P prefill.
  - `6× V100` `4+2` `5.1bpw` prefill: **`5,200.1 / 4,794.9 / 4,567.1 tok/s`** (`1.97×` vs `TP-EP-6`), `+2.34 GB`/card KV headroom.
  - `6× V100` `4+2` `5.1bpw` decode: **`267.79 tok/s`** lossless, **`449.78 tok/s`** `C=4` adaptive relax.
- **True `S3` CPU+GPU Hybrid Offload**:
  - `60`-thread NUMA-interleaved AVX2+FMA `int8` VTQ CPU MoE (`T=5..32` multi-cell tiles) overlapped with GPU VRAM hits.
  - Async LFU/LRU dynamic cache + VRAM-resident MTP CUDA Graph.
  - `1× PCIe`: **`101.85 tok/s`** lossless (`11.6×`↑), **`1,639.4 tok/s`** `4K` prefill; `2× PCIe`: **`163.86 tok/s`** lossless (`7.4×`↑).
  - Passed `gpu-kcheck` (`bit_diffs=0`) and `C=4` `--check-invariance` (`0` mismatches).

### `v0.3.9` — Wave 1–4 Backport, Adaptive Relax, 7-Mode KV, HiCache & Runtime LoRA

- **Adaptive Variable Relaxed Acceptance (`VX_ADAPTIVE_RELAX=1`)**:
  - Eliminates high-acceptance static-relax overhead (`4× V100` `EN Struct` **`732.1 tok/s`**, `KO Struct` **`765.6 tok/s`**, `EN Prose` `0` false backoffs).
  - `2× V100 120B` `EN Prose`: **`131.6 tok/s (+13.1%)`**.
- **Lossless Grammar Jump-Forward (`VX_GRAMMAR_JUMP=1`) & Suffix 2.0**:
  - `4× V100` lossless `EN Guided JSON` **`467.7 tok/s (+21.9%)`**, `KO Guided` **`487.2 tok/s (+19.4%)`**.
  - `SharedSuffixPool` with `--no-reuse` privacy (`KO Struct` **`744.4 tok/s`**).
- **Low-VRAM Diet, 7-Mode KV & HiCache**:
  - `DFlash2` Volta `m8n8k4` Q4 (`1× V100` VRAM experts `+11.1%`, misses `-25.6%`) and Volta `m8n8k4` fused `lm_head+argmax`.
  - `Q4`+1-bit QJL / `K16V8` / `K8V4` + `KvTier::Ram` and HiCache L2 RAM + L3 NVMe (`.vxp`).
- **APIs, Samplers & Build Speed**:
  - Anthropic `/v1/messages`, live `/v1/models/swap`, runtime GGUF LoRA (`/v1/lora`), `--ko-en-penalty`, Top-N-Sigma / XTC, and 12-TU No-RDC builds.

### `v0.3.8` — All-Topology Volta Prefill Wave 1–3 (Up to `+61.6%` Pure-Stock)

- **Volta Prefill Kernels**: `128×128` XOR-swizzled `HMMA.884` QSA indexer, 2-stage zero-spill WY GDN, and 2D zero-division `Q8_0` dequant + `EPI_SILU_DIV4`.
- **MoE & Staging**: 4-stream LPT concurrent `cuBLAS` MoE + ping-pong double-buffered MoE, persistent `TpEpHostStaging`, and default-on `VX_PF_LASTDEAD=1` (off in strict modes).
- **Canonical Stock Gains (18/18 cells improved, `100%` identical `next token`)**:
  - `Qwen4-35B` `4× NVLink2`: **`14,531 / 13,756 / 13,525 tok/s`** `pf_hi` (**`15,082 / 15,986 tok/s`** `--mode fast`).
  - `2× PCIe`: **`+61.6%`** at `4K`; `120B`: **`7,818 / 7,639 tok/s`** `--mode fast`.

### `v0.3.7` / `v0.3.6` / `v0.3.5` — Language Profiles, Precision Presets & VTQ Direct-HMMA Roofline

- **`v0.3.7`**:
  - Opt-in `--lang-profile ko` (`auto-ko-only` / `force-ko-only`).
  - Pure-stock A/B benchmarks for EN-specialized `DFlash2-B16` (`Qwen4-35B` **`806.46 tok/s`** EN Code; `120B` `4+1` **`570.29 tok/s`**).
- **`v0.3.6`**:
  - Unified `--mode lossless` / `--mode fast` and per-lever flags (`--route-tau`, `--pf-far-topk`, `--dry-multiplier`).
  - Global `--lang-profile ko-en|en|latin` and pure-EN 64K draft vocabs (`99.86%` EN coverage, `14.4×` fewer OOVs).
- **`v0.3.5`**:
  - Volta `HMMA.884` causal FlashAttention-2, zero-spill 4-way fused `Gate+Up+SiLU` Direct-`VTQ` MoE prefill, and SMEM-staged 128B VTQ dequantizer (`631 GB/s`).
  - Sequence-Parallel `TP-EP` prefill, `chain7`/`chain6` VR MTP (`1× 16GB` `120B` `E[τ]` `3.98 → 7.97`), and GPU/AVX2 `int64` grammar bitmasks.

</details>

---

## Standard Pure Factory-Stock Benchmarks

All results below are **directly measured at 100% factory stock clocks** on the `sparkDash` (EN) + `sparkDash-KO` suites:

- **Stock Conditions**: `877.5 MHz` HBM2, `<= 1,530 MHz` SM, `300 W` SXM2 / `250 W` PCIe TDP, `ECC DBE = 0`, Best-of-3 excluding warmup, zero env overrides.
- **Mode Disclosure**:
  - Starting in `v0.4.2`, `vx serve` and `vx bench` default to **100% lossless** speculative acceptance (`relax_r=0.0`).
  - The historical `Fast T=0.0` / `Relaxed T=0.0` columns below reflect the pre-`v0.4.2` adaptive relax profile (`--relax 0.30 --relax-prose 0.10`).
- **Pure Prefill**:
  - Measured TTFT-separated via `vx-prefill` with `pf_hi` (default-on starting in `v0.4.4`; historical `v0.3.8` numbers measured with `--opt-in pf_hi`).
  - With `--mode fast`, `4× NVLink 2.0` reaches **`14,517.8 / 15,082.1 / 15,985.7 tok/s`** (`Qwen4-35B`) and **`6,764.3 / 7,817.8 / 7,639.3 tok/s`** (`120B`).
- **Full Tables**: 10-domain tables, `v0.3.9` A/B gains, and `KL` 95% CIs are in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

### 1. Six Canonical `qwen4exp` Topologies (`Qwen4-35B` & `Qwen3.8-Flash-Next 120B`)

| Model (`VTQ 1.0`) | V100 Topology (Stock) | Parallelism & Drafter | **Lossless `T=0.0`** (`Peak` · `Code` · `E[τ]`) | **Lossless `T=0.7`** (`Peak` · `Code`) | **Fast `T=0.0`** (`Peak` · `Code`) | **Pure Prefill `4K / 16K / 32K`** (`tok/s`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **`Qwen4-35B`** (`5.1bpw`) | **`1× V100-16GB`** (PCIe + RAM) | Single `VR` + AVX2 `i8`, `DFlash2` | **`391.55`** (`291.82`, `7.97`) | **`351.90`** (`229.02`) | **`387.74`** (`288.04`) | **`4,246.9` / `4,720.6` / `4,450.8`** |
| **`Qwen4-35B`** (`5.1bpw`) | **`2× V100-16GB`** (Pure PCIe) | `TP-EP-2` (`host`, `0` miss, `DFlash2`) | **`530.83`** (`529.51`, `9.11`) | **`470.52`** (`389.19`) | **`531.59`** (`531.14`) | **`5,622.7` / `5,574.7` / `5,564.3`** |
| **`Qwen4-35B`** (`5.1bpw`) | **`4× V100-16GB`** (NVLink 2.0) | `TP-EP-4` (`0` miss, `DFlash2`) | **`742.02`** (`742.02`, `9.33`) | **`662.74`** (`607.96`) | **`787.69`** (`787.69`) | **`14,530.9` / `13,755.8` / `13,525.0`** |
| **`Flash-Next 120B`** (`3.4bpw`) | **`1× V100-16GB`** (PCIe + RAM) | Single `VR` + AVX2 `i8`, `mtp.vxd` | **`178.02`** (`115.50`, `7.97`) | **`168.15`** (`103.15`) | **`179.38`** (`112.78`) | **`1,147.9` / `1,914.8` / `1,876.5`** |
| **`Flash-Next 120B`** (`3.4bpw`) | **`2× V100-16GB`** (Pure PCIe) | `PP-2` (`host` + AVX2 `i8`, `mtp.vxd`) | **`271.43`** (`179.42`, `7.15`) | **`248.68`** (`188.55`) | **`257.35`** (`183.73`) | **`1,503.0` / `2,541.3` / `2,755.2`** |
| **`Flash-Next 120B`** (`3.4bpw`) | **`4× V100-16GB`** (NVLink 2.0) | `TP-EP-4` (`0` miss, `mtp.vxd`) | **`405.07`** (`344.93`, `7.50`) | **`382.58`** (`346.52`) | **`403.31`** (`377.70`) | **`6,702.4` / `6,533.6` / `6,178.0`** |

> **Why `VTQ-3.4bpw` for `120B`?**
>
> At `55.05 GB` core (`3.50` effective bpw), it is the highest-precision `VTQ 1.0` tier that fits `100%` All-VRAM on `4× 16 GB` (`64 GB`) V100 rigs.
>
> This delivers `0` misses and generous `f16` KV headroom.

### 2. Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`, `mistral5` + `mistral5_mtp`) Pure-Stock Summary

Directly measured on stock `V100-SXM2-16GB` (`300 W` TDP, `877.5 MHz` HBM2, `ECC DBE = 0`, 6 non-JSON domains of `sparkDash` / `sparkDash-KO`; full tables in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md#25-mistral-5-nemochonk-nano-95b-a7b-preview-verified-pure-stock-volta-sm_70-benchmarks)**):

| Topology (`VTQ 1.0`) | Residency & Parallelism | **RAW `T=0.0`** | **Lossless MTP `T=0.0`** (`Peak` · `Code` · `E[τ]`) | **Lossless MTP `T=0.7`** (`Peak` · `Code`) | **Relaxed `T=0.0`** (`Peak` · `Code`) | **Pure Prefill `4K / 16K / 32K`** (`tok/s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`1× V100-16GB`** (`4.2bpw`) | `S3` (`21.1–23.2%` VRAM + AVX2 `i8` + MTP Graph) | `74.81` | **`101.85`** (`78.15`, `2.91`) | **`98.12`** (`66.77`) | **`117.27`** (`90.29`) | **`1,639.4` / `1,542.2` / `1,449.9`** |
| **`2× V100-16GB`** (`4.2bpw`, PCIe) | `TP-EP-2` `S3` (`52.4–55.8%` VRAM + `LL8_BF16`) | `105.93` | **`163.86`** (`144.57`, `2.97`) | **`134.64`** (`119.96`) | **`164.23`** (`155.65`) | **`2,181.7` / `1,969.3` / `1,847.2`** |
| **`4× V100-16GB`** (`4.2bpw`, NVL2) | `TP-EP-4` (`100%` VRAM, `LL128_BF16`) | `161.67` | **`417.94`** (`KO Code 259.91` · `EN 237.37`, `5.88`) | **`382.25`** (`238.52`) | **`305.79`** (`278.74`) | **`6,464.4` / `6,425.0` / `6,303.1`** *(c4096: `7,313.7` / `6,615.8` / `6,837.0`)* |
| **`5× Hybrid`** (`5.1bpw`, `1+4`) | `TP4-NVL + EP5-Asym` (`100%` VRAM, `112E` aux) | `152.99` | **`260.94`** (`256.39`, `2.98`) | **`223.02`** (`211.83`) | **`312.96`** (`282.91`) | **`5,031.1` / `4,679.3` / `4,464.4`** |
| **`6× Hybrid`** (`5.1bpw`, `2+4`) | `TP4-NVL + EP6-Asym` (`100%` VRAM, `192E` aux) | `144.36` | **`267.79`** (`247.55`, `3.04`) | **`216.04`** (`188.34`) | **`302.80`** (`281.01`) | **`5,200.1` / `4,794.9` / `4,567.1`** |
| **`6× Hybrid`** (`4.2bpw`, `2+4`) | `TP4-NVL + EP6-Asym` (`100%` VRAM, `192E` aux) | — | **`428.74`** (`KO Code 264.31` · `EN 256.44`, `5.84`) | **`378.70`** (`245.38`) | **`301.44`** (`278.97`) | **`5,850.7` / `5,505.6` / `5,315.9`** *(c4096: `5,950.9` / `5,653.9` / `5,331.0`)* |

### 3. Frontier 2-Server `9× Tesla V100` Pure-Stock Summary (`Mistral 5 Flash 422B` & `DeepSeek-V4.1-Flash`)

Directly measured at 100% pure factory stock (`6× V100-SXM2-16GB` primary + `2× 16 GB + 1× 32 GB` remote over `40GbE/RoCEv2 RDMA`, `ECC DBE = 0`, Best-of-3 excluding warmup, strict lossless `--no-relax --no-think --no-reuse`; full 10-domain tables in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md#26-deepseek-v41-flash-1214-multi-tier-vtq-opt265-active-3156-bpw-verified-pure-stock-volta-sm_70-benchmarks)**):

| Frontier Model | Topology & Residency | **Lossless `T=0.0`** (`10-Dom Avg` · `Peak`) | **Lossless `T=0.7`** (`Avg` · `Peak`) | **Pure Prefill `4K / 16K / 32K`** (`tok/s`) |
| :--- | :--- | ---: | ---: | ---: |
| **`NemoChonk-Flash-422B`** (`VTQ_NM` + `NM_QP`) | `9× V100` (`4+2+3R` RoCEv2 RDMA, **`100%` All-VRAM**) | **`147.69`** (`220.39` EN Struct · `196.71` KO Guided) | **`138.29`** (`10`-dom · `213.22`) | **`2,615.5` / `2,590.1` / `2,525.3`** |
| **`NemoChonk-Flash-422B`** (`VTQ_NM` + `NM_QP`) | `9× V100` (`2-Node RoCEv2 PP + MTP`, **`100%` All-VRAM**) | **`88.79`** (`137.90` EN Struct · `114.92` KO Guided; `C=8`: `214.09` overlap-dec) | **`88.45`** (`10`-dom · `136.03`) | **`2,627.1` / `3,252.0` / `3,315.8`** *(Local-Head: `2,872.1` / `3,768.9` / `3,892.7`)* |
| **`DeepSeek-V4.1-Flash`** (`VTQ-Opt265`) | `9× V100` (`4+2+3R` RoCEv2 RemoteAux, `72.4%` VRAM) | **`143.83`** (`173.41` EN Code · `170.35` EN Struct) | **`140.41`** (`10`-dom · `168.95`) | **`1,021.9` / `1,360.0` / `1,415.7`** |
| **`DeepSeek-V4.1-Flash`** (`VTQ-Opt265`) | `9× V100` (`2-Node RoCEv2 PP`, **`100%` All-VRAM**) | **`123.83`** (`143.61` KO JSON · `138.73` EN Code) | **`105.41`** (`7`-dom · `122.99`) | **`2,204.8` / `3,465.7` / `3,894.7`** |

<details>
<summary><b>Supported Special &amp; Heterogeneous Volta Topologies (<code>32GB</code>, Mixed VRAM, <code>3×</code>, <code>5×/6×</code>, <code>VRS</code> SSD)</b></summary>

- **Single-Card Large / Compact**: `1× V100-32GB` (`100%` All-VRAM `Qwen4 VTQ-4.5/5.1bpw` up to `128K` ctx) and `Titan V 12GB` (`VR` offload or `VTQ-2.2bpw`).
- **Asymmetric Mixed-VRAM PCIe**: `16 + 32 GB` (`48 GB` `PP-2`) and `16 + 16 + 32 GB` (`64 GB` All-VRAM `PP-3`, `0` misses on `120B 3.4bpw`).
- **Odd-Count (`3×`) & Cross-NUMA (`SYS`)**: `3× V100` Pure `EP-3` (`--parallel tp_ep`), `2+1` (`TP-EP-2` + dedicated `DFlash2-B16`), and `4×` Cross-NUMA PCIe.
- **`5×` / `6×` Hybrid & Multi-Replica**: `1+4 NVLink Hybrid` (including `Prefix-S3` for `82.7 GB` `5.1bpw` on `80 GB`), `4+1` / `4+2` Dual-Drafter Lookahead, and Multi-Replica (`--stages "0,1;2,3"`).
- **3-Tier `VRAM + RAM + NVMe SSD` (`VRS`)**: Direct `O_DIRECT` + `io_uring` async SSD streaming (`vx-tier`) for `Q8_0` / `BF16` (`251 GB`) when host RAM is limited.
- **Community Profiles**: Indexed by release in **[docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md)** (copy-paste flags in **[docs/OPTIMAL_SETUP_GUIDE.md](docs/OPTIMAL_SETUP_GUIDE.md)** & **[profiles/volta/README.md](profiles/volta/README.md)**).

</details>

---

## Optimal Setup Cheat-Sheet (`sm_70` V100)

Matching codec (`VTQ` vs `FITQ`), parallelism, and drafter to your V100 rig yields a **`1.3×–2.3×`** speedup:

| V100 Hardware | Best `Qwen4-35B` Pick | Best `Flash-Next 120B` Pick | Key Topology Rule |
| :--- | :--- | :--- | :--- |
| **`1× V100-16GB`** | `qwen4-vtq-5.1bpw` / `qwen4-4.2bpw` *(or `vtq-2.2bpw` 0-miss)* | `flash-vtq-3.4bpw` (`>= 96 GB` RAM) | `AVX2 int8` CPU lane runs in parallel with PCIe; `4.2/2.2bpw` raise VRAM hit rate. |
| **`1× V100-32GB`** | **`qwen4-vtq-4.5bpw`** (`128K` KV) or **`5.1bpw`** | `flash-vtq-3.4bpw` (`VR` offload) | `100%` All-VRAM `VTQ` Direct-`HMMA.884` + co-resident `DFlash2-B16`. |
| **`2× V100-16GB`** *(PCIe or NVL2)* | **`qwen4-vtq-5.1bpw`** (`--stages 0,1 --parallel tp_ep`) | `flash-vtq-3.4bpw` (`PP-2`) | **Even on pure PCIe**, `TP-EP-2 + DFlash2-B16` is much faster than `PP-2` for Qwen4! |
| **`4× V100-16GB`** *(64 GB NVL2)* | **`qwen4-vtq-5.1bpw`** (`C=1`: `TP-4`; `C=8+`: `0,1;2,3`) | **`flash-vtq-3.4bpw`** (`0` miss, `TP-4`) | Stay inside the `100%` VRAM cliff (`3.4bpw` `0`-miss beats `3.7bpw` `98%`-VRAM by `+35%`). |
| **`6× V100-16GB`** *(96 GB NVL2)* | **`qwen4-vtq-5.1bpw`**: **`4+2`** ([1,002 tok/s](docs/SHOWCASE_QWEN4_1000TOK_V100.md)) | **`flash-vtq-5.1bpw`** (`100%` All-VRAM) | `4× TP-EP-4` (`0,1,2,3`) + `2×` Dual `DFlash2-B16` (`VX_DFLASH2_DEVICE=4`, `DEVICE2=5`). |

- Copy-paste launch templates (`1×..6×`), NUMA core rules, and `volta-doctor` clock checklist: **[docs/OPTIMAL_SETUP_GUIDE.md](docs/OPTIMAL_SETUP_GUIDE.md)**

---

## Documentation Map

| Document | Contents |
| :--- | :--- |
| **[docs/SHOWCASE_QWEN4_1000TOK_V100.md](docs/SHOWCASE_QWEN4_1000TOK_V100.md)** | `6× V100` (`4+2`) `1,002.26 tok/s` decode & `10,148.6 tok/s` `4K` prefill showcase + stock baseline & recipe |
| **[docs/OPTIMAL_SETUP_GUIDE.md](docs/OPTIMAL_SETUP_GUIDE.md)** | Real-world `1×–6×` PCIe/NVLink setup matrices, `VTQ` vs `FITQ`, sampling recipes, and system tuning |
| **[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)** | Eliminating foreign-script leaks & coined words (`--lang-guard`, `min_p`/`top_k`/`dry_multiplier`, BPW tiers) |
| **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** | Full 6-topology 10-domain & `4K/16K/32K` prefill tables, Mistral 5 tables, `KL` 95% CIs, reproduction gates |
| **[docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md)** | Community hardware profiles (`V100-32GB`, `Titan V`, dual-socket NUMA) by release + submission guide |
| **[benchmarks/prompts/README.md](benchmarks/prompts/README.md)** | Committed `.tok` / `.json` benchmark prompt suites, `SHA256SUMS.txt`, and `gen_long_ctx.py` |
| **[docs/MODELS.md](docs/MODELS.md)** | Complete Qwen4, Flash-Next, and Mistral 5 model/drafter catalog, 3-tier regimes, and `vx fetch-mtp` |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default\|reproducible\|exact\|lossless\|fast`, strict vs relax rules, and `sm_70` KL disclosures |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | Detailed build guide, CLI reference, HTTP loopback security, and all 148 public `VX_*` env vars |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | Internal engine design, 3-tier moving market, Volta `sm_70` kernels, and codebase roadmap |
| **[CHANGELOG.md](CHANGELOG.md)** · **[SECURITY.md](SECURITY.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** | Release history (`v0.4.5`), security policy, and contributor guidelines |

---

## License

- **Engine**: MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Companion Hugging Face Models** *(each repo bundles its upstream `LICENSE`)*:
  - **Qwen4-35B-A3B** derivatives: **Apache-2.0**.
  - **Qwen3.8-Flash-Next** derivatives: **Qwen Community License 1.0**.
