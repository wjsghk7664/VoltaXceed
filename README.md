# VoltaXceed

**English** · [한국어](README.ko.md) · [Benchmarks](docs/BENCHMARKS.md) · [Models & Drafters](docs/MODELS.md) · [Precision Modes](docs/PRECISION_MODES.md) · [CLI & Env Reference](docs/CLI_AND_ENV.md) · [Architecture](docs/ARCHITECTURE.md)

[![Target: NVIDIA Volta sm_70](https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg)](#scope--requirements)
[![CUDA](https://img.shields.io/badge/CUDA-12.8%20%7C%2012.9-blue.svg)](docs/CLI_AND_ENV.md#1-build-instructions-linux-x86_64--volta-sm_70--cuda-128--129)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

VoltaXceed is a standalone C++20/CUDA inference engine built specifically to run **`qwen4exp`-family MoE models** — **Qwen3.8-Flash-Next** (120B MoE) and **Qwen4-35B-A3B** (35B MoE) — at high speed on **1–6× NVIDIA Volta (`sm_70`) GPUs** (Tesla V100 16/32 GB, Titan V) with automatic 3-tier `VRAM ↔ Pinned RAM ↔ SSD` offloading, speculative decoding (`MTP` / `DFlash2` / `DMTP`), prompt-aware `--lang-guard`, and an OpenAI/Ollama-compatible HTTP server.

### Scope & Requirements
VoltaXceed is intentionally specialized rather than a general-purpose framework:
- **GPU**: NVIDIA Volta `sm_70` (`Tesla V100-SXM2 / PCIe 16/32 GB`, `Titan V 12 GB`).
- **Platform**: Linux `x86_64` (`AVX2`), **CUDA 12.8 / 12.9** (NVIDIA dropped `sm_70` in CUDA 13.x), and the **NVIDIA proprietary kernel driver `< R590`** (`nvidia-open` does not support Volta).
- **Models**: `Qwen3.8-Flash-Next` (`48L / 512E`) and `Qwen4-35B-A3B` (`40L / 256E`) GGUF v2/v3 shards (`general.architecture == "qwen4exp"`), across 38 weight formats (`1.5–16 bpw`, including calibration-free GGUF-native `FITQ-128`, custom `NL3`/`NL4`, and standard `llama.cpp`-compatible GGUF formats `IQ3_*`..`Q8_0`/`BF16`).
- **Verification & Reproducibility**: GitHub Actions runs host-only builds (`-DVX_CUDA=OFF`, `CTest 11/11`), ASan+UBSan sanitizers, and Volta `sm_70` CUDA 12.9 compile/smoke checks (`-DVX_WERROR=ON`). Physical V100 benchmarks and `vx gpu-kcheck` / `vx-prefill pf-kcheck` results below are directly measured on our local V100 servers using the committed prompt sets in [`benchmarks/prompts/`](benchmarks/prompts/README.md) (`SHA256SUMS.txt`); see [docs/BENCHMARKS.md](docs/BENCHMARKS.md#6-reproducing-benchmarks--verification-gates) to reproduce them on your own V100 hardware.

> **`v0.3.2` Highlights (100% Pure Factory-Stock `877.5 MHz` Baseline — 243 Runs, `172/172` JSONs `0` Invariance Mismatches, `ECC DBE = 0`)**: Ships **6 multi-GPU & FITQ P1 fixes** (Issue #25 FITQ-128 multi-GPU scalar CPU trap `5.7×` fix; `3×` NVLink `tp_ep` S4 prefill crash fix; `--parallel pp` embedded MTP fallback fix; exact `hc_q8` dense accounting boosting `P6 5.1bpw 1+4 Hybrid` **`+32.4%` decode** with `0` TP+EP RAM spill; decoupled Hybrid suffix prefill boosting `P6 5.1bpw 1+4 Hybrid` `32K` pure prefill **`4.79×`** `523.9 → 2,510.0 tok/s`; and asymmetric `16+32 GB` PP L1 balance **`+24–28%`**) alongside a complete **pure factory-stock `877.5 MHz`** benchmark refresh across all PCIe and NVLink (`TP 2 / 3 / 4`, `4+1`, `1+4 Hybrid`) topologies. At pure stock `877.5 MHz`: **`Qwen4-35B-A3B` (`4.2 / 5.1bpw`)** `4+0 NVLink` `C=16` (`rows=128`) hits **`1,316.9 / 1,294.0 tok/s`** lossless overlap (**`1,322.1 / 1,307.2`** full-accel = **`115.9% / 119.2%`** of `4× 900 GB/s` stock wall / **`127.7% / 131.3%`** STREAM; `Code C=16` **`1,165.9 / 1,143.0`** lossless, **`1,209.8 / 1,225.1`** full-accel), `2× NVLink` `C=16` **`1,077.5 / 1,102.5 tok/s`**, `C=1` `4+1` **`663.2 / 652.8 tok/s`** (`T=0.7`: `607.6 / 598.2`, `E[τ]=7.97`), and `4× NVLink` pure `vx-prefill` **`9,649 / 9,617 tok/s`** (`4K pf_hi`). **`Qwen3.8-Flash-Next` (`P6-Uncensored`)** reaches **`390.8` EN / `386.9` KO** (`T=0.7`: `371.9 / 368.3`), **`C=16` `519.4 / 540.8 tok/s`**, and **`3,653 / 3,419 tok/s`** (`16K / 32K pf_hi`) at `4.2bpw` (`1+4 Hybrid`, 100% VRAM); **`327.2` EN / `322.7` KO** (`+50.3%` vs `PP-5`), **`C=16` `379.2`**, and **`2,510.0 tok/s`** (`32K pf_hi`) at `5.1bpw` (`1+4 Hybrid` Prefix-S3); **`383.9`** (`C=8` **`594.4`**) on `4× NVLink` `3.4bpw` (`NL3-CNY256`: **`400.1`** / `C=8` **`607.5`**); and **`249.0 tok/s`** (`C=8` **`375.2`**) on pure PCIe `16+16+32 GB` (`3.4bpw`, 100% static VRAM). Global dense `Q8S` GEMV sustains **`892 GB/s` (`99.1%` of `900 GB/s` peak)**. See [docs/BENCHMARKS.md §1.5](docs/BENCHMARKS.md#15-v032-pure-stock-8775-mhz-all-topology-benchmarks-baseline-v032-243-runs) and [CHANGELOG.md](CHANGELOG.md).

---

## Pure Stock-Clock (`877.5 MHz`) Benchmarks Across V100 Topologies (`v0.3.2`)

All numbers in both tables below are **directly measured on `VoltaXceed v0.3.2` at 100% factory stock `877.5 MHz` HBM2 clock** (`ECC DBE = 0`, Best-of-3 excl. warmup on `sparkDash` EN + `sparkDash-KO` KO, `172/172` JSONs `0` invariance mismatches). Separated historical `v0.1.7–v0.3.1` tables and optional non-stock `1,053 MHz` OC sweeps remain archived in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

> **Mode & Prefill Disclosure**: **Raw** is non-speculative (`--no-drafter`, `T=1`). **100% Lossless** uses `--no-relax` (exact target distribution at both `T=0.0` and `T=0.7`). **Full-Accel** uses default quality-gated greedy acceptance (`--relax 0.30, prose=0.10`, unshaped `T=0.0`, non-lossless) plus `--opt-in pf_hi`. **Pure Prefill** is measured via standalone `vx-prefill` (`def` exact `hi+lo` / `--opt-in pf_hi`, TTFT-separated).

### 1. Qwen3.8-Flash-Next (`120B MoE`, `FITQ` Headline + `NL3-CNY256`, Pure Stock `877.5 MHz`)

| V100 Topology (Stock `877.5 MHz`) | Model (`bpw`) & Mode | Raw (`T=1`) | **100% Lossless (`T=0.0` / `T=0.7`)** | **Full-Accel (`--relax 0.30`)** | 32K Pure Prefill (`def` / `--opt-in pf_hi`) | Multi-Req (`C=8` / `C=16`, overlap) |
|---|---|---:|---:|---:|---:|---:|
| **`1×16 GB`** (PCIe offload) | `FITQ-3.4` (`VR`) | `50.2` | **`115.4`** / `112.6` (`τ 3.98`) | `114.3` (`Code 79.3`) | `874` / `1,152` | *(NL3 `C=4`: `140.3`)* |
| **`1×32 GB`** (PCIe offload) | `FITQ-3.4` / `3.7` (`VR`) | `48.8` / `48.6` | **`117.2`** / `114.5` · `114.7` / `112.3` | `117.0` / `114.2` | `920` / `1,184` · `928` / `1,191` | — |
| **`2×16 GB`** (Pure PCIe) | `FITQ-3.4` (`PP-2`) | `54.6` | **`193.8`** / `186.5` (`τ 3.81`) | `190.1` (`JSON 157.7`) | `1,457` / `1,898` | *(2× NVLink `NL3 C=8`: `282.1`)* |
| **`16+32 GB`** (Asym PCIe, Fix #6) | `FITQ-3.4` / `3.7` / `4.2` (`PP-2`) | `52.9` / `52.2` / `53.5` | **`182.7`** (`182.9`) / **`174.1`** / **`177.3`** (`177.6`) | **`182.7`** / **`176.8`** / **`180.4`** | `1,210/1,549` · `1,244/1,589` · `1,249/1,605` | — |
| **`16+16+32 GB`** (64 GB PCIe) | `FITQ-3.4` (`PP-3`, `0` miss) | `70.9` | **`249.0`** / `238.9` (`KO 222.3`, `τ 6.07`) | `248.3` (`Code 200.6`) | `1,344` / `1,744` | **`C=8`: `375.2`** (`steady 341.9`) |
| **`16+16+32 GB`** (64 GB PCIe) | `FITQ-3.7` (`PP-3`, `98.3%` VRAM) | `69.7` | **`183.7`** / `177.9` (`τ 5.80`) | `183.1` (`Code 154.1`) | `1,331` / `1,730` | `C=8`: `250.1` (`steady 230.8`) |
| **`4×16 GB NVLink`** (64 GB) | `FITQ-3.4` (`TP-4+EP-4`, `0` miss) | `114.4` | **`383.9`** / `363.4` (`τ 7.50`) | `381.8` (`Code 349.6`, `JSON 334.5`) | `1,968` / `2,916` (`4K 4,342`) | **`C=8`: `594.4`** (`steady 555.0`) |
| **`1+4 NVLink Hybrid`** (`5×16G`) | **`FITQ-4.2`** (`0` miss, Flagship) | `104.5` | **`390.8`** / **`371.9`** (`s2 τ 10.20`; `s1 368.5`) | `390.5` (`JSON 320.7`, `Prose 247.4`) | **`2,468`** / **`3,419`** (`16K 3,653`) | **`C=16`: `519.4`** / **`540.8`** (`fa`) |
| **`1+4 NVLink Hybrid`** (`5×16G`) | **`FITQ-5.1`** (`82.7 GB` Prefix-S3) | **`87.8`** (`+53%`) | **`327.2`** / **`299.3`** (`KO 322.7`, `+50%` vs `PP-5`) | **`328.2`** (`JSON 245.9`, `Prose 188.6`) | **`2,175`** / **`2,510`** (`4.79×` Fix #5) | **`C=16`: `379.2`** (`steady 351.1`) |
| **`4×16 GB NVLink`** *(Speed Ref)* | `NL3-CNY256` (`TP-4+EP-4`, `0` miss) | `114.4` | **`400.1`** / `377.1` (`τ 7.50`) | `396.9` (`Code 368.6`, `JSON 365.1`) | `2,277` / `3,348` (`4K 5,070`) | **`C=8`: `607.5`** (`steady 564.6`) |

*(PCIe `16+16+32 GB` sweet-spot note: `FITQ-3.4bpw` fits `13/13/22` with 100% static VRAM on all 3 cards -> `249.0 tok/s`, whereas `3.7bpw` puts `dev 2` at `98.3%` dynamic S3. Additional `NL3-CNY256` `v0.3.2` stock rows: `1×16G` `139.5`, `1×32G` `148.9`, `2×16G NVLink PP-2` `230.4`, `16+32G PCIe` `230.0`, `3×16G PP-3` `263.8 tok/s` — full breakdown in [docs/BENCHMARKS.md §1.5](docs/BENCHMARKS.md#15-v032-pure-stock-8775-mhz-all-topology-benchmarks-baseline-v032-243-runs).)*

---

### 2. Qwen4-35B-A3B (`35B MoE`, `FITQ 4.2bpw / 5.1bpw`, Pure Stock `877.5 MHz`)

| V100 Topology (Stock `877.5 MHz`) | Parallelism & Drafter | Raw (`4.2 / 5.1`) | **100% Lossless (`T=0.0` / `T=0.7`)** | **Full-Accel (`--relax 0.30`, `Code / JSON`)** | Pure Prefill `4K / 32K` (`--opt-in pf_hi`) | **`C=16` (`rows=128`, overlap · `%` of `N×900`)** |
|---|---|---:|---:|---:|---:|---:|
| **`1×16 GB`** (offload, `4.2bpw`) | Single (`VR`, `@emb`) | `86.5` | **`246.3`** / `237.0` (`τ 5.80`) | `244.4` (`Code 220.0`, `JSON 218.2`) | `3,190` / `2,988` | — |
| **`1×32 GB`** (100% VRAM) | Single (`DFlash2 128K`) | `113.4` / `111.0` | **`379.3`** (`354.4`) / **`373.4`** (`357.4`) | `376.5` / `370.9` (`Code 350.6 / 333.7`) | `2,118/2,008` · `2,069/1,965` | **`523.0`** / **`539.5`** (`fa`, `189.2%`) |
| **`2×16 GB`** (Pure PCIe) | `PP-2` (`@emb`) | `121.9` / `119.4` | **`345.1`** (`326.5`) / **`317.2`** (`298.2`) | `314.4` (`5.1`, `Code 294.8`, `JSON 302.5`) | `2,271/3,368` · `2,219/3,292` | — |
| **`16+32 GB`** (Asym PCIe, `4.2`) | `PP-2` (`@emb`) | `117.2` | **`323.4`** / `305.0` (`τ 5.54`) | `320.5` (`Code 269.4`, `JSON 271.0`) | `2,204` / `2,863` | — |
| **`2×16 GB NVLink`** | **`TP-2+EP-2`** (`DFlash2`) | `148.6` / `146.4` | **`562.9`** (`521.4`) / **`551.6`** (`511.3`, `τ 7.97`) | `559.7` / `546.2` (`Code 530.2 / 497.0`) | `5,772/5,374` · `5,716/5,334` | **`1,077.5`** / **`1,102.5`** (`fa`, `193.3%`) |
| **`3×16 GB NVLink`** (Fix #2) | **Pure `EP-3`** (`DFlash2`) | `118.0` / `116.7` | **`439.3`** (`416.4`) / **`434.6`** (`412.4`) | `437.7` / `431.9` (`Code 408.1 / 393.5`) | `4,738/4,301` · `4,711/4,276` | **`961.1`** / **`995.2`** (`fa`, `116.3%`) |
| **`4+0 NVLink`** | **`TP-4+EP-4`** (`DFlash2`) | `167.8` / `165.0` | **`659.2`** (`606.7`) / **`647.9`** (`595.1`, `τ 7.97`) | `658.2` / `643.4` (`Code 626.9 / 585.6`) | **`9,649/6,874`** · **`9,617/6,793`** | **`1,316.9 / 1,294.0`** (**`fa 1,322.1 / 1,307.2`**, **`115.9–119.2%`**) |
| **`4+1 NVLink`** (+ Aux V100) | **`TP-4+EP-4`** (`DFlash2`) | `167.8` / `165.0` | **`663.2`** (`607.6`) / **`652.8`** (`598.2`, `τ 7.97`) | **`661.1`** / **`648.2`** (`Code 635.1 / 590.4`) | *(same `4×` target)* | *(4+0 Code `C=16`: **`1,209.8 / 1,225.1`**)* |

> **Quality & `DMTP-v4` / `3×` Notes**: `DMTP-v4` (`4+0` / `4+1` NVLink) reaches **`589.6 / 577.7 tok/s`** lossless (`EN Prose` **`326.1 / 309.3`**, `KO JSON Guided` **`324.9 / 339.4 tok/s`**). Because `Qwen4` has `16` attention heads (`16 % 3 != 0`), `3× NVLink --parallel tp_ep` runs **Pure `EP-3`** (replicated dense layers + sharded routed experts over NVLink P2P), sitting between `3× PP-3` (`388.7 tok/s`) and `2×`/`4×` full `TP+EP` across decode, `C=16`, and `4K/32K` prefill. All FITQ KL ladders (`n_pos = 2,017` Flash-Next & `4,946` Qwen4 vs `Q8_0`, 10,000-resample 95% CIs) are strictly monotonic (`FITQ-3.4bpw` has `1.84× [1.52×, 2.15×]` lower KL than `NL3-CNY256`); see [docs/BENCHMARKS.md §4](docs/BENCHMARKS.md#4-calibration-free-gguf-native-fitq-128-quality-ladders-large-sample-kl--95-bootstrap-cis).

---

## Quickstart

### 1. Build (Linux `x86_64`, CUDA 12.8 / 12.9, GCC 13–14)
```bash
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-volta -j
```
*(No GPU? Build host-only with `-DVX_CUDA=OFF` to run `ctest`, `vx sim`, `vx inspect`, and `vx plan --cards ...`.)*

### 2. Pick a Companion Quantized Model
- **Qwen3.8-Flash-Next (`Hugging Face: karwin7664`, bundled `mtp.vxd`)**:
  - **Best 64 GB quality (no imatrix)**: [VX-P6-Uncensored-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) (`55.0 GB` core, `128K f16 KV` on `4× 16 GB`)
  - **Best 64 GB speed**: [VX-P6-Uncensored-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256) (`55.5 GB` core)
  - **48 GB (`3× 16 GB` / `16+32 GB`)**: [VX-P6-Uncensored-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.2bpw) (`37.4 GB`) or [VX-P6-Uncensored-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS) (`46.5 GB`)
- **Qwen4-35B-A3B (`Hugging Face: karwin7664`, embedded official Dec 7 MTP `e45bb95` + community GGUFs)**:
  - **Flagship (`4× 16 GB` `128K f16 KV` / `1× 32 GB`)**: [VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw) (`21.86 GB` core `+ 11.52 GB` RAM PLE) or [VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw) (`17.16 GB` core)
  - **`1× 16 GB` Core-in-VRAM (`0` routed misses)**: [VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw) (`12.46 GB` core `+ 11.52 GB` RAM PLE, `23.98 GB` total)
  - **Full 8-Bit Standard GGUF & `4+1` Aux Drafters**: [VX-Qwen4-35B-A3B-KO-Q8_0](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0) (`38.13 GB` core) and [Qwen4-35B-A3B-KO-DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4) (`770 MiB`, re-distilled on `FITQ-5.1bpw` `m=0.15` + official Dec 7 `e45bb95` MTP; legacy [DMTP-v3](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v3) also archived); all 7 `FITQ` tiers (`2.2 → 5.1 bpw`) plus third-party GGUF drop-in details in [docs/MODELS.md](docs/MODELS.md).

### 3. Pull, Inspect, Chat, or Serve
```bash
# Pull a curated quantized model (resumable + SHA-256 verified) and inspect public VX_* env vars
./build-volta/vx pull --list
./build-volta/vx pull qwen4-4.5bpw --dir ./models/qwen4
./build-volta/vx env

# Check detected V100 GPUs and 3-tier memory plan
./build-volta/vx probe
./build-volta/vx plan ./models/qwen4/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw-00001-of-00002.gguf --notice

# Interactive terminal chat (strict lossless greedy requires --temperature 0 --no-relax; --lang-guard auto for Qwen4 KO/EN)
./build-volta/vx chat /path/to/model-00001.gguf --stages auto --lang-guard auto --temperature 0 --no-relax

# OpenAI & Ollama-compatible HTTP server on 127.0.0.1:8080 (with /metrics and streaming tool calls)
./build-volta/vx serve /path/to/model-00001.gguf --stages auto --lang-guard auto --host 127.0.0.1 --port 8080
```

---

## Documentation Map

| Document | Contents |
|---|---|
| **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** | Pure stock `877.5 MHz` 9-topology & Strict-vs-Relax tables (Flash-Next & Qwen4), large-sample FITQ-128 KL with 95% CIs, separated `1,053 MHz` OC sweep, and reproduction commands |
| **[benchmarks/prompts/README.md](benchmarks/prompts/README.md)** | Committed `.tok` / `.json` benchmark prompt suites, `SHA256SUMS.txt`, and `gen_long_ctx.py` |
| **[docs/MODELS.md](docs/MODELS.md)** | Complete Flash-Next (`karwin7664` HF) & Qwen4-35B-A3B model/drafter catalog (`FITQ`, `NL3`, `NL4`, `T4..Q8_0`, `@embedded`, `mtp.vxd`, `DFlash2`, `DMTP`), 3-tier memory, and `vx fetch-mtp` |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default|reproducible|exact`, Strict vs Relax acceptance rules, default-on vs opt-in lossy items with measured `sm_70` KL, and certified exact kernel coverage |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | Full build instructions, CLI command reference, `--lang-guard`, HTTP loopback security, key flags, and supported public `VX_*` environment variables |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | Internal engine design, 3-tier moving market, Volta `sm_70` kernel architecture, directory map, and candid codebase scale / modularization roadmap |
| **[CHANGELOG.md](CHANGELOG.md)** · **[SECURITY.md](SECURITY.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** | Release history, security policy, and contributor guidelines |

## License
MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Companion models on Hugging Face follow each upstream model's license (with the full `LICENSE` text included in every repo): **Qwen4-35B-A3B** derivatives are released under **Apache-2.0**, and **Qwen3.8-Flash-Next** derivatives are released under the **Qwen Community License 1.0**.
