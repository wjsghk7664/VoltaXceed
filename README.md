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

> **`v0.3.1` Highlights**: Practical `4.2bpw` / `5.1bpw` **100% lossless (`--no-relax`)** `sparkDash` + `sparkDash-KO` peaks on Server B (`Tesla V100-SXM2-16GB`, mixed-clock: GPU 2 `877.5 MHz` stock barrier + GPU 1/3/4/5 OC `1,026–1,080 MHz`, `ECC DBE = 0`; see `§5.7` for per-GPU clocks): **`Qwen4-35B-A3B`** TRUE full-batch **`C=16` (`rows=128`)** breaks past the `4× 900 GB/s` stock V100 R=1 HBM2 wall at **`1,201.0 / 1,179.0 tok/s`** overlap (`+45.6% / +45.2%` vs `v0.3.0`; `eqBW 3,790 / 3,870 GB/s` = **`105.3% / 107.5%`** of `4× 900 GB/s` wall / `100.5% / 102.6%` Server B STREAM, `Code C=16` **`1,032.9 / 1,004.6 tok/s`** = **`90.6% / 91.6%`**), while `C=1` `DFlash2 128K` reaches **`738.1 / 712.0 tok/s`** (`4+0`, `T=0.7`: `679.3 / 655.0`, `E[τ]=8.00`; `4+1`: `732.2 / 718.8`; `2× NVLink`: **`604.1 / 580.4 tok/s`**, `T=0.7`: `481.9 / 459.8`, `E[τ]=7.92/8.00`, `105.9% / 105.8%` of `2× 900 GB/s`), grammar-guided `DMTP-v4` jumps **`+57.3%` EN (`307.5 tok/s`) / `+35.1%` KO (`292.2 tok/s`, `T=0.0`)**, and pure multi-GPU `vx-prefill` (`H2D 0 bytes`) sustains **`10,234 / 9,631 tok/s`** (`4K pf_hi`). **`Qwen3.8-Flash-Next` (`P6-Uncensored`)** hits **`423.9 tok/s`** (`--slots 2`, `T=0.7`: `358.0`, `E[τ]=10.24`, JSON Guided **`+70.8%` EN / `+35.9%` KO**; `--slots 1`: `360.1`, JSON Guided `184.7 / 195.1`), **`C=16` `517.9 tok/s`**, and **`3,103 tok/s`** pure `vx-prefill` (`H2D 0 bytes`) at `4.2bpw` (`1+4 NVLink Hybrid`, 100% ALL-VRAM); and **NEW Prefix-S3 `1+4 NVLink Hybrid`** unlocks `82.73 GB` **`5.1bpw`** on `5× 16 GB` (`80 GB` VRAM) at **`96.1 tok/s` Raw (`+55.5%` vs `PP-5`)**, **`332.4 tok/s` MTP (`T=0.7`: `279.4`, `E[τ]=3.86`, `+39.8%` vs `PP-5`, winning 20/20 EN/KO items)**, and **`408.8 tok/s` `C=16`** (`55.3%` of `5× 900 GB/s`). With **Full-Acceleration (`--relax 0.30` + `--opt-in pf_hi`, quality-gated, non-lossless, unshaped `T=0.0`)**, **`Qwen4`** reaches **`1,210.7 / 1,190.0 tok/s`** Struct `C=16` (**`106.1% / 108.5%`** of `4× 900 GB/s`), **`1,083.0 / 1,083.7 tok/s`** Code `C=16` (**`94.9% / 98.8%`**), **`801.8 / 833.0 tok/s`** Prose `C=16` (`+13.1% / +15.7%`), and `C=1` EN Code **`679.9 / 624.4 tok/s`** (`+24.2% / +22.4%`), while **`P6`** `1+4 Hybrid` climbs to **`427.9 tok/s`** (`EN JSON Free 293.0` `+33.4%`, `EN Prose 230.7` `+30.4%`, **`C=16` `552.1 tok/s`** `71.8%`) at `4.2bpw` and **`361.4 tok/s`** (`+52.0%` vs `PP-5`, `C=16` `409.3 tok/s`) at `5.1bpw`. Global dense `Q8S` GEMV sustains **`892 GB/s` (`99.1%` of `900 GB/s` peak)** at pure stock `877.5 MHz`. See [docs/BENCHMARKS.md §5.7](docs/BENCHMARKS.md#57-v031-true-full-batch-c16-rows128-prefix-s3-14-hybrid-l1-grammar-fix--roofline-breakthrough) and [CHANGELOG.md](CHANGELOG.md).

---

## Pure Stock-Clock (`877.5 MHz`) Benchmarks Across V100 Topologies

All numbers in both tables below are **directly measured at 100% stock `877.5 MHz` HBM2 clock** on physical Tesla V100 servers (zero estimates, zero mixed-clock rows). Separated non-stock `1,053 MHz` HBM2 overclock sweeps are reported in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#5-optional-non-stock-hbm2-overclock-1053-mhz-20--full-precision-sweep).

### 1. Topology Matrix (`Qwen3.8-Flash-Next NL3-CNY256`, `55.5 GB` Core, Stock `877.5 MHz`)

> **Mode & Prefill Disclosure**: `No-MTP` is strictly autoregressive (`T=1`). `MTP (relax 0.30)` uses default unshaped greedy relaxed acceptance (`--relax 0.30, prose=0.10`), which is **not** strictly lossless; see Section 2 immediately below for direct pure-stock Strict (`--no-relax`) vs Relax (`0.30`) measurements. Prefill reports both default `hi+lo` (exact GEMM) and opt-in single-pass `--opt-in pf_hi`.

| V100 Topology (Stock `877.5 MHz`) | Parallelism | No-MTP (`256t` / `512t`) | MTP (`relax 0.30`, `256t` / `512t`) | 32K Prefill (`def hi+lo` / `--opt-in pf_hi`) | Concurrent `N=8` (`steady-sum`, TTFT) |
|---|---|---:|---:|---:|---:|
| **`1× V100-16GB`** (PCIe, offload) | Single (`VR`) | `51.2` / `53.3 tok/s` | `96.1` / `104.7 tok/s` | `995` / `1,449 tok/s` | `N=4`: `83.3 tok/s` (`1,044 ms`) |
| **`1× V100-32GB`** (PCIe, offload) | Single (`VR`) | `53.7` / `56.4 tok/s` | `102.4` / `114.0 tok/s` | `973` / `1,436 tok/s` | `135.3 tok/s` (`1,286 ms`) |
| **`2× V100-16GB`** (Pure PCIe) | `PP-2` (2-lane) | `56.7` / `61.8 tok/s` | `130.7` / `134.4 tok/s` | `1,632` / `2,249 tok/s` | `160.1 tok/s` (`1,493 ms`) |
| **`16+32 GB`** (Asymmetric PCIe) | `PP-2` (2-lane) | `59.0` / `62.8 tok/s` | `131.5` / `137.4 tok/s` | `1,413` / `1,966 tok/s` | `211.1 tok/s` (`851 ms`) |
| **`16+16+32 GB`** (64 GB Pure PCIe) | `PP-3` (2-lane, `0` miss) | `67.3` / `72.7 tok/s` | `156.5` / `163.7 tok/s` | `1,928` / `2,667 tok/s` | `329.7 tok/s` (`704 ms`) |
| **`3× V100-16GB`** (48 GB NVLink) | `PP-3` | `64.5 tok/s` | `157.0 tok/s` | `2,061` / `2,320 tok/s` (`IQ3`: `3,052`) | `156.5 tok/s` (`IQ3`: `200.0`) |
| **`4× V100-16GB`** (64 GB NVLink 2.0) | `TP-4+EP-4` (`0` miss) | `106.1` / `114.7 tok/s` | `250.7` / `281.0 tok/s` | `3,504` / `5,437 tok/s` (`IQ3`: `5,611`) | `527.8 tok/s` (`324 ms`) |

Full 9-topology stock matrix (including `1×`/`2×` 8-NUMA SXM2 and `4K`/`16K`/`32K` prefill breakdowns): [docs/BENCHMARKS.md](docs/BENCHMARKS.md#2-stock-clock-8775-mhz--9-topology-matrix-flash-next-nl3-cny256-555-gb-core).

---

### 2. Pure Stock (`877.5 MHz`) Direct Strict (`--no-relax`) vs Relaxed Greedy (`--relax 0.30`)

In `--mode default` unshaped greedy (`temperature = 0`, no output grammar), VoltaXceed enables relaxed greedy acceptance (`--relax 0.30, prose=0.10`) by default. Pass `--no-relax` to keep speculative decoding enabled with **strict target-exact verification** (or use `--mode exact` / `--mode reproducible` / `temperature > 0` / JSON grammar; note that `--mode reproducible` disables speculative drafting by default unless overridden).

| Model & Hardware (All GPUs Pure Stock `877.5 MHz`) | No-MTP (`T=1`) | **Strict Lossless (`--no-relax`)** | Relaxed Greedy (`--relax 0.30`) | Notes |
|---|---:|---:|---:|---|
| **Flash-Next `NL3-CNY256`** (`55.5 GB`, `4× NVLink`) + `mtp.vxd` | `108.1 tok/s` | **`235.8 tok/s`** (`2.18×`) | `256.6 tok/s` (`2.37×`) | `#120` natural EOS (`4D 512t` Strict: `259.8 tok/s`) |
| **Flash-Next `NL3-CNY256`** + `4+1` `vx-p6-ko-dmtp` / `dflash2-gen3` | `108.1 tok/s` | **`246.6`** / **`243.7 tok/s`** | `272.0` / `282.1 tok/s` | `#120` natural EOS, aux V100 stock `877.5 MHz` |
| **Flash-Next `FITQ-3.4bpw`** (`55.0 GB`, zero imatrix, `4× NVLink`) + `4+1` `dmtp` | `85.5 tok/s` | **`162.0 tok/s`** (`mtp`: `143.0`) | **`229.6 tok/s`** (`mtp`: `197.6`) | `4D 512t`; `1.84× [1.52×, 2.15×]` lower KL vs `NL3-CNY256` (`n=2,017`, vs `Q8_0`); S4 `32K` `2,349 / 3,856 tok/s` |
| **Qwen4-35B-A3B `FITQ-4.5bpw`** (`21.9 GB`, `4× NVLink`) + `@embedded` | `141.5 tok/s` | **`223.4 tok/s`** (`1.58×`) | `235.5 tok/s` (`1.66×`) | `bench12`; `R=8` steady `703.3`; S4 `32K` `5,070 / 7,938`, `128K` `4,273 / 6,354 tok/s` |
| **Qwen4-35B-A3B `FITQ-4.5bpw`** (`4× NVLink`) + `4+1` `DMTP-v3` | `141.5 tok/s` | **`254.3 tok/s`** (`1.80×`) | **`269.6 tok/s`** (`1.91×`) | `bench12` speed (`--lang-guard auto`; `0/15` CJK leaks on `komix15`); `calib4` Strict **`286.7 tok/s`** |
| **Qwen4-35B-A3B `FITQ-3.4bpw`** (`17.2 GB`, `4× NVLink`) + `4+1` `DMTP-v3` | `135.0 tok/s` | **`257.4 tok/s`** (`@emb`: `220.9`) | `262.7 tok/s` (`@emb`: `217.1`) | `bench12`; S4 `32K` `5,158 / 8,054 tok/s` |
| **Qwen4-35B-A3B `FITQ-2.2bpw`** (`12.5 GB` core `+ 11.5 GB` RAM PLE, **`1×16G`**) + `@embedded` | `90.4 tok/s` | **`112.5 tok/s`** (`1.24×`) | `133.3 tok/s` (`1.47×`) | Core fits in single 16 GB V100 (`0` routed-expert misses) + `11.52 GB` host RAM PLE; S4 `4K` `1,975 / 2,846`, `16K` `1,633 / 2,262 tok/s` |

> **Quality & Trade-Off Note**: All FITQ KL comparisons are teacher-forced against each family's `Q8_0` reference (not `BF16`) with 10,000-resample 95% prompt-cluster bootstrap CIs: Flash-Next `FITQ-3.4bpw` achieves `KL_mean = 0.01506 [0.0112, 0.0196]` vs `NL3-CNY256` `0.02763 [0.0203, 0.0360]` (`1.84× [1.52×, 2.15×]` lower KL, `n_pos = 2,017`, `N = 12`, zero imatrix) while trading multi-row throughput for FWHT-128 trellis decoding and `Q8_0` dense layers. Qwen4-35B-A3B `FITQ-2.2..5.1bpw` (`n_pos = 4,946`, `N = 27`, vs `KO-Q8_0`) is strictly monotonic from `0.51530` down to `0.04593` (`4.5bpw`: `0.07574 [0.0626, 0.0899]`); see [docs/BENCHMARKS.md](docs/BENCHMARKS.md#4-calibration-free-gguf-native-fitq-128-quality-ladders-large-sample-kl--95-bootstrap-cis) for full CIs and overlap notes.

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
