# VoltaXceed

**English** · [한국어](README.ko.md) · [Benchmarks](docs/BENCHMARKS.md) · [Models & Drafters](docs/MODELS.md) · [Precision Modes](docs/PRECISION_MODES.md) · [CLI & Env Reference](docs/CLI_AND_ENV.md) · [Architecture](docs/ARCHITECTURE.md)

[![Target: NVIDIA Volta sm_70](https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg)](#scope--requirements)
[![CUDA](https://img.shields.io/badge/CUDA-12.8%20%7C%2012.9-blue.svg)](docs/CLI_AND_ENV.md#1-build-instructions-linux-x86_64--volta-sm_70--cuda-128--129)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

VoltaXceed is a standalone C++20/CUDA inference engine built specifically to run **Qwen3.8-Flash-Next** (`qwen4exp`, 120B MoE) at high speed on **1–6× NVIDIA Volta (`sm_70`) GPUs** (Tesla V100 16/32 GB, Titan V) with automatic 3-tier `VRAM ↔ Pinned RAM ↔ SSD` offloading, speculative decoding, and an OpenAI/Ollama-compatible HTTP server.

### Scope & Requirements
VoltaXceed is intentionally specialized rather than a general-purpose framework:
- **GPU**: NVIDIA Volta `sm_70` (`Tesla V100-SXM2 / PCIe 16/32 GB`, `Titan V 12 GB`).
- **Platform**: Linux `x86_64` (`AVX2`), **CUDA 12.8 / 12.9** (NVIDIA dropped `sm_70` in CUDA 13.x), and the **NVIDIA proprietary kernel driver `< R590`** (`nvidia-open` does not support Volta).
- **Model**: `Qwen3.8-Flash-Next` GGUF v2/v3 shards (`general.architecture == "qwen4exp"`), across 38 weight formats (`1.5–16 bpw`, including calibration-free GGUF-native `FITQ-128`, custom `NL3`/`NL4`, and standard `llama.cpp`-compatible GGUF formats `IQ3_*`..`Q8_0`/`BF16`).
- **Verification Notice**: GitHub Actions runs host-only builds (`-DVX_CUDA=OFF`) and unit/simulator tests (`CTest 9/9`). Physical V100 benchmarks and `vx gpu-kcheck` results below are measured on our local V100 servers; see [docs/BENCHMARKS.md](docs/BENCHMARKS.md#6-reproducing-benchmarks--verification-gates) to reproduce them on your own V100 hardware.

---

## Stock-Clock Benchmarks (`877.5 MHz`) Across V100 Topologies

The table below reports **100% stock `877.5 MHz` HBM2 clock** measurements on physical Tesla V100 servers (`VX-P6-Uncensored-NL3-CNY256`, `55.5 GB` core, `KV f16`, zero-flag `--stages auto`). Non-stock `1,053 MHz` HBM2 overclock sweeps (`~+4.6%` to `+7.0%` decode delta) are reported separately in the Strict-vs-Relax table below (with exact clocks labeled per row) and in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#5-optional-non-stock-hbm2-overclock-1053-mhz-20--full-precision-sweep).

> **Mode & Prefill Disclosure**: `No-MTP` is strictly autoregressive (`T=1`). `MTP (relax 0.30)` uses default unshaped greedy relaxed acceptance (`--relax 0.30, prose=0.10`), which is **not** strictly lossless; see the next section for side-by-side Strict (`--no-relax`) vs Relax (`0.30`) measurements (~8–10% delta). Prefill shows both default `hi+lo` (exact GEMM) and opt-in single-pass `--opt-in pf_hi`.

| V100 Topology (Stock `877.5 MHz`) | Parallelism | No-MTP (`256t` / `512t`) | MTP (`relax 0.30`, `256t` / `512t`) | 32K Prefill (`def hi+lo` / `--opt-in pf_hi`) | Concurrent `N=8` (`steady-sum`, TTFT) |
|---|---|---:|---:|---:|---:|
| **`1× V100-16GB`** (PCIe, offload) | Single (`VR`) | `51.2` / `53.3 tok/s` | `96.1` / `104.7 tok/s` | `995` / `1,449 tok/s` | `N=4`: `83.3 tok/s` (`1,044 ms`) |
| **`1× V100-32GB`** (PCIe, offload) | Single (`VR`) | `53.7` / `56.4 tok/s` | `102.4` / `114.0 tok/s` | `973` / `1,436 tok/s` | `135.3 tok/s` (`1,286 ms`) |
| **`2× V100-16GB`** (Pure PCIe) | `PP-2` (2-lane) | `56.7` / `61.8 tok/s` | `130.7` / `134.4 tok/s` | `1,632` / `2,249 tok/s` | `160.1 tok/s` (`1,493 ms`) |
| **`16+32 GB`** (Asymmetric PCIe) | `PP-2` (2-lane) | `59.0` / `62.8 tok/s` | `131.5` / `137.4 tok/s` | `1,413` / `1,966 tok/s` | `211.1 tok/s` (`851 ms`) |
| **`16+16+32 GB`** (64 GB Pure PCIe) | `PP-3` (2-lane, `0` miss) | `67.3` / `72.7 tok/s` | `156.5` / `163.7 tok/s` | `1,928` / `2,667 tok/s` | `329.7 tok/s` (`704 ms`) |
| **`3× V100-16GB`** (48 GB NVLink) | `PP-3` | `64.5 tok/s` | `157.0 tok/s` | `2,061` / `2,320 tok/s` (`IQ3`: `3,052`) | `156.5 tok/s` (`IQ3`: `200.0`) |
| **`4× V100-16GB`** (64 GB NVLink 2.0) | `TP-4+EP-4` (`0` miss) | `106.1` / `114.7 tok/s` | `250.7` / `281.0 tok/s` | `3,504` / `5,437 tok/s` (`IQ3`: `5,611`) | `527.8 tok/s` (`324 ms`) |

Full 9-topology stock matrix (including `1×`/`2×` 8-NUMA SXM2 and `4K`/`16K`/`32K` prefill breakdowns): [docs/BENCHMARKS.md](docs/BENCHMARKS.md#2-stock-clock-8775-mhz--9-topology-matrix-nl3-cny256-555-gb-core).

---

## Strict Lossless (`--no-relax`) vs Relaxed Greedy (`--relax 0.30`)

In `--mode default` unshaped greedy (`temperature = 0`, no output grammar), VoltaXceed enables relaxed greedy acceptance (`--relax 0.30, prose=0.10`) by default. Pass `--no-relax` to keep speculative decoding enabled with **strict target-exact verification** (or use `--mode exact` / `--mode reproducible` / `temperature > 0` / JSON grammar; note that `--mode reproducible` also disables speculative drafting by default unless overridden).

| Model & Hardware (Exact HBM2 Clock Disclosed) | No-MTP (`T=1`) | **Strict Lossless (`--no-relax`)** | Relaxed Greedy (`--relax 0.30`) | Notes |
|---|---:|---:|---:|---|
| **`NL3-CNY256`** (`55.5 GB`, `4× NVLink @ 1,053 MHz` OC) + `mtp.vxd` | `98.0 tok/s` | **`261.0 tok/s`** (`2.66×`) | `285.6 tok/s` (`2.91×`) | `#120` 12-prompt natural EOS |
| **`NL3-CNY256`** + `4+1` `vx-p6-ko-dflash2-gen3` (`1,053 MHz` OC) | `98.0 tok/s` | **`276.2 tok/s`** (`2.82×`) | `301.1 tok/s` (`3.07×`) | `B=16` aux V100 |
| **`NL3-CNY256`** + `4+1` `vx-p6-ko-dmtp` (`1,053 MHz` OC) | `98.0 tok/s` | **`269.0 tok/s`** (`2.74×`) | `299.3 tok/s` (`3.05×`) | `N=2` Strict: `398.6 tok/s` |
| **`FITQ-3.4bpw`** (`55.0 GB`, zero imatrix, `4× NVLink`, GPU 2 `877.5 MHz` / 3–5 `1,053 MHz`) + `mtp.vxd` | `103.5 tok/s` | **`157.0 tok/s`** (`1.52×`) | `169.0 tok/s` (`1.63×`) | `2.48×` lower KL vs `NL3-CNY256`; `4+1` DMTP Strict `156.5` / Relax `180.1 tok/s` |
| **`FITQ-2.2bpw`** (`37.4 GB`, zero imatrix, `3× V100` `48 GB @ 1,053 MHz` OC) + `mtp.vxd` | `68.4 tok/s` | **`126.3 tok/s`** (`1.85×`) | `139.7 tok/s` (`2.04×`) | `0` misses on 48 GB; `1.55×` lower KL vs `NL3-XXS` |

> **Methodology & Trade-Off Notes**:
> - *Why `No-MTP` is `98.0 tok/s` on `#120` natural EOS (`1,053 MHz`) vs `114.7 tok/s` on fixed-`512t` (`877.5 MHz`)*: `#120` natural EOS generates shorter variable-length outputs (`vx-spec` harness including per-prompt prefill/teardown), whereas fixed-`512t` 4-domain runs amortize decode over 2,048 tokens (`113.9–114.7 tok/s` stock / `121.9 tok/s` at `1,053 MHz`). On unmodified stock `877.5 MHz` cards, expect Strict `NL3-CNY256` speeds ~5–6% below the `1,053 MHz` rows above.
> - *Why `FITQ-3.4bpw` is slower than `NL3-CNY256` under multi-row speculation*: `FITQ-128` trades throughput for **`2.48×` lower KL vs `Q8_0` without any imatrix** (`0.01124` vs `0.02789`, `98.7%` argmax agreement) due to per-row FWHT-128 + trellis-state decoding (vs 1-cycle LUT shuffle in `NL3`), `Q8_0` dense projections, and GPU 2 running at stock `877.5 MHz` during the `TP-4` run.

---

## Quickstart

### 1. Build (Linux `x86_64`, CUDA 12.8 / 12.9, GCC 13–14)
```bash
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-volta -j
```
*(No GPU? Build host-only with `-DVX_CUDA=OFF` to run `ctest`, `vx sim`, `vx inspect`, and `vx plan --cards ...`.)*

### 2. Pick a Companion Quantized Model (`Hugging Face: karwin7664`)
Every `karwin7664` repo bundles the universal 1-layer `mtp.vxd` drafter (`1.89 GB`, zero extra GPUs):
- **Best 64 GB quality (no imatrix)**: [VX-P6-Uncensored-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) (`55.0 GB` core, `KL 0.01124` vs `Q8_0`, supports `128K f16 KV` on `4× 16 GB`)
- **Best 64 GB speed**: [VX-P6-Uncensored-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256) (`55.5 GB` core)
- **48 GB (`3× 16 GB` / `16+32 GB`)**: [VX-P6-Uncensored-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.2bpw) (`37.4 GB`) or [VX-P6-Uncensored-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS) (`46.5 GB`)
- **Standard `llama.cpp`-compatible GGUFs (`Q4`..`Q8_0`)**: `T4-IQ4XS-IQ4NL`, `T5-Q5K-Q51`, `T6-Q6K-Q80`, `Q8_0` — full 16-model catalog in [docs/MODELS.md](docs/MODELS.md).

### 3. Inspect, Chat, or Serve
```bash
# Check detected V100 GPUs and 3-tier memory plan
./build-volta/vx probe
./build-volta/vx plan /path/to/model-00001-of-00004.gguf --notice

# Interactive terminal chat (pass --no-relax for strict lossless greedy)
./build-volta/vx chat /path/to/model-00001-of-00004.gguf --stages auto --no-relax

# OpenAI & Ollama-compatible HTTP server on 127.0.0.1:8080
./build-volta/vx serve /path/to/model-00001-of-00004.gguf --stages auto --host 127.0.0.1 --port 8080
```

---

## Documentation Map

| Document | Contents |
|---|---|
| **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** | Full stock `877.5 MHz` 9-topology matrix, Strict vs Relax breakdown, 7-tier FITQ-128 KL/speed ladder, separated `1,053 MHz` OC sweep (`2.96–16 bpw`), and reproduction commands |
| **[docs/MODELS.md](docs/MODELS.md)** | Complete `karwin7664` Hugging Face model & drafter catalog (`FITQ`, `NL3`, `NL4`, `T4..Q8_0`, `mtp.vxd`, `DFlash2`, `DMTP`), 3-tier memory regimes, and `vx fetch-mtp` instructions |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default|reproducible|exact`, Strict vs Relax acceptance rules, default-on vs opt-in lossy items with measured `sm_70` KL, and certified exact kernel coverage |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | Full build instructions, CLI command reference, HTTP loopback security, key flags, and supported public `VX_*` environment variables |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | Internal engine design, 3-tier moving market, Volta `sm_70` kernel architecture, and complete source directory map |
| **[CHANGELOG.md](CHANGELOG.md)** · **[SECURITY.md](SECURITY.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** | Release history, security policy, and contributor guidelines |

## License
MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Companion models on Hugging Face are released under Apache-2.0.
