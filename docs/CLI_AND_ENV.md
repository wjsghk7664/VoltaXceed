# Build Instructions, CLI Reference & Environment Variables

---

## 1. Build Instructions (Linux `x86_64` · Volta `sm_70` · CUDA 12.8 / 12.9)

### Prerequisites
- **CMake**: `>= 3.24` (`Ninja` recommended: `-G Ninja`)
- **CUDA Toolkit**: **CUDA 12.8 or CUDA 12.9** (static `cudart`, zero compile-time cuBLAS/cuDNN/CUTLASS link dependencies; optional runtime `dlopen` of `libcublas.so.12` via `VX_CUBLAS_LIB` for dense prefill GEMM with built-in Volta Tensor Core fallback). *NVIDIA dropped `sm_70` in CUDA 13.x.*
- **NVIDIA Driver**: Linux `>= 525.60.13` and `< R590` using the **NVIDIA proprietary kernel module** (`nvidia-open` does not support Volta; pass `--ignore-driver` if bypassing version checks).
- **C++20 Host Compiler**: `GCC 13–14` or `Clang 17–19`. On distributions shipping GCC 15+ by default, pass both host compiler flags explicitly:
  ```bash
  cmake -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14
  ```

### Standard Volta `sm_70` Release Build (Default)
`cmake/fork_default.cmake` sets `CX_ARCH_PACK=volta` and `CX_CUDA_ARCH=70-real` (pure `sm_70` SASS for Tesla V100 / Titan V):

```bash
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-volta -j
# Optional install (<prefix>/bin and <prefix>/share/voltaxceed)
cmake --install build-volta --prefix /opt/voltaxceed
```

Built executables: **`vx`** (unified CLI, chat, planner, simulator, HTTP server), **`vx-serve`** (standalone HTTP server), **`vx-spec`**, **`vx-tier`**, and **`vx-prefill`**. Pass `-DVX_WERROR=ON` for zero-warning builds or `-DCX_ENABLE_DFLASH2=OFF` to omit the optional DFlash2/DMTP plugin.

### Host-Only Build Without CUDA (`-DVX_CUDA=OFF`)
For unit tests (`ctest`, `9/9`), deterministic policy simulation (`vx sim`), GGUF inspection (`vx inspect`), hypothetical planning (`vx plan --cards ...`), and mock HTTP tests (`vx serve --backend mock`):

```bash
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
./build-host/vx sim
```

---

## 2. CLI Command Reference

| Command | Description & Example |
|---|---|
| **`vx probe`** | Probes V100 GPUs, VRAM, NUMA/CPU topology, host RAM & PCIe/HBM bandwidth, and P2P/NVLink topology.<br>`./build-volta/vx probe [--remeasure] [--no-mem] [--no-link] [--json probe.json]` |
| **`vx plan`** | Computes the 3-tier memory ledger (`V`/`VR`/`VRS`), expert residency, hit rate, and startup notice for local or hypothetical hardware (`--ctx 32768`, `--slots 1` defaults).<br>`./build-volta/vx plan <model.gguf> [--ctx 8192] [--slots 8] [--kv f16\|k32\|f32\|i8] [--notice]`<br>`./build-volta/vx plan <model.gguf> --cards 16,16,32 --ram 128 --ctx 8192` |
| **`vx sim`** | Runs the deterministic planner & budget invariant suite (`CUDA` and `-DVX_CUDA=OFF`).<br>`./build-volta/vx sim` |
| **`vx chat`** | Interactive terminal chat directly on V100 GPU(s) or attached to a running `vx serve` daemon.<br>`./build-volta/vx chat <model.gguf> [--drafter mtp.vxd] [--stages auto] [--no-relax] [--max-tokens 512] [--no-think]`<br>`./build-volta/vx chat --url http://127.0.0.1:8080/v1` |
| **`vx serve`** | Starts the OpenAI & Ollama-compatible HTTP server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/status`, `/v1/cancel`, `/v1/sleep`, `/v1/wake`, `/health`, `/api/chat`, `/api/generate`, `/api/tags`, `/api/version`, `/api/ps`, `/api/show`, `/tokenize`, `/detokenize`).<br>`./build-volta/vx serve <model.gguf> [--drafter mtp.vxd] [--host 127.0.0.1] [--port 8080] [--api-key SECRET] [--stages auto] [--ctx 8192]` |
| **`vx bench`** | Runs multi-request serving benchmarks (`--no-relax` for strict lossless greedy; `--backend mock` for GPU-free tests).<br>`./build-volta/vx bench <model.gguf> [--drafter mtp.vxd] --set prompts.json [--n 1,2,4,8] [--max-tokens 128] [--no-relax]`<br>`./build-host/vx bench --backend mock --n 1,2 --max-tokens 8` |
| **`vx run`** | Low-level token-ID runner (`int32` `.tok` files), reference KL evaluation (`--kl-ref`), and batch-invariance testing.<br>`./build-volta/vx run <model.gguf> --prompts p1.tok [--gen 64] [--bench 128] [--check-invariance]` |
| **`vx gpu-kcheck`** | Verifies dequantization, all 4 KV modes, GDN, router sync, and GEMV/MoE accuracy across all 38 formats against CPU FP32/FP64 references.<br>`./build-volta/vx gpu-kcheck <model.gguf> [--device 0] [--rows 64] [--timing]` |
| **`vx stage-plan`** / **`vx stage-trial`** / **`vx split`** | Inspects, benchmarks, or resolves multi-GPU pipeline / `TP+EP` / hybrid layer-split plans.<br>`./build-volta/vx stage-plan <model.gguf> (--cards 0,1 \| --what-if 16x8,32x8)`<br>`./build-volta/vx split <model.gguf> [--stages auto\|0,1] [--split auto] [--parallel auto\|pp\|tp_ep\|hybrid]` |
| **`vx inspect`** | Validates GGUF shard layout, tensor bindings, layer pattern, and byte breakdown.<br>`./build-volta/vx inspect <model.gguf> [--json inspect.json]` |
| **`vx ref`** | Runs the CPU reference forward pass on token IDs (`--tokens` / `--tokens-file`).<br>`./build-volta/vx ref <model.gguf> --tokens 1,2,3 [--gen 16] [--logits-out logits.f32]` |
| **`vx ctl`** | Controls a running `vx serve` daemon (`status`, `sleep`, `wake`, `cancel <id>`).<br>`./build-volta/vx ctl status [--url http://127.0.0.1:8080/v1]` |
| **`vx fetch-mtp`** | Downloads the 31 BF16 MTP drafter tensors (`~5.21 GB`, SHA-256 verified) for `vx-spec convert`.<br>`./build-volta/vx fetch-mtp ./mtp_raw [--yes] [--conns 8]` |
| **`vx export-tokenizer`** | Exports GGUF vocabulary, merges, and Jinja chat template to a directory for host mock tests (`--tok-dir`).<br>`./build-host/vx export-tokenizer <model.gguf> ./tok_dir` |
| **`vx version`** | Prints brand, version, and build identifier (`vx version`, `--version`, `-V`). |

### HTTP Loopback Security (`403` / `415`)
When bound to `127.0.0.1` without `--api-key`, `vx serve` rejects non-loopback `Host` headers (`403`), cross-origin browser `Origin` headers (`403`), and non-JSON `POST` `Content-Type` headers (`415`) to block DNS rebinding and CSRF. Behind Docker UIs (e.g., Open WebUI) or reverse proxies, pass `--api-key <secret>` (or `VX_API_KEY`); for browser apps, also set `--cors-allow-origin <origin>`.

---

## 3. Key CLI Flags

- **`--stages auto`** (or `--stages 0,1,...`, `--split auto|B1,B2,...|CUTS@G0+G1+...`, `--parallel auto|pp|tp_ep|hybrid`, `--stage-link auto|p2p|host`, `--replicas auto|N`): plans single-GPU offloading, full-VRAM `TP+EP` (NVLink or Pure-PCIe Host-L3), `Dual TP+EP` / `Auto-Hybrid` chains, headroom-aware `PP` (with 2-lane concurrent serving), or DP replicas.
- **`--kv f16|k32|f32|i8|auto`**: runtime KV cache precision (`f16` default; `f32` enforced in `--mode exact`; `i8` requires `--mode default --opt-in kv_int8`).
- **`--host <addr>`**, **`--port <0..65535>`** (`8080` default; `0` binds an ephemeral port), **`--port-file <path>`**, **`--threads <1..1024>`** (`32` default), **`--access-log <path>`**: HTTP listener and thread-pool configuration for `vx serve`.
- **`--api-key <key>`** & **`--cors-allow-origin <origin>`**: Bearer/API-key auth (`VX_API_KEY` fallback) and CORS origin allowlist.
- **`--backend gpu|mock`**, **`--slots <1..4096>`** (`16` mock default), **`--rows <1..65536>`** (`16` mock default), **`--max-active <N>`**, **`--max-queue <N>`**, **`--queue-timeout-s <S>`**, **`--ram-guard-gb <GB>`**, **`--repeat-stop <N>`**, **`--max-think-tokens <N>`**: continuous-batching scheduler admission, queue limits, and guardrails (`0` = disabled/auto).
- **`--expert-ram-gb <GB>`** & **`--expert-vram-gb <GB>`**: caps pinned host RAM pool or GPU VRAM expert cache (`-1` = auto).
- **`--max-context <tokens>`** (or `--ctx <tokens>`): per-slot max context (`32768` default; `VX_AUTO_MAX_CONTEXT=1` clamps automatically to VRAM).
- **`--no-relax`**, **`--disable <name>`**, **`--opt-in <feature>`**: controls precision/lossy entries (see [PRECISION_MODES.md](PRECISION_MODES.md)).
- **`--track-opt s3:...`**: offloading policy options (e.g., `s3:auto_policy=2;cpus=0-7;policy=waterfill`).

---

## 4. Public Environment Variables

| Variable | Default | Description |
|---|---|---|
| **`VX_DEFAULT_RELAX`** | `1` | `0` disables default-on greedy `relax` (`--no-relax`); non-zero keeps `R=0.30, prose=0.10` in unshaped greedy `default` mode. |
| **`VX_KV_DTYPE`** | `f16` (`exact`: `f32`) | Runtime KV cache precision (`f16`, `k32`, `f32`, `i8`, `auto`). |
| **`VX_AUTO_TP_EP`** | `1` | Automatic `TP+EP`, `Dual TP+EP`, and `Hybrid` selection under `--stages auto --parallel auto` (`0` = stay on `PP`). |
| **`VX_PP_LANES`** | `1` *(auto-probed)* | Async 2-lane `PP` concurrent serving (`0` = disable; OFF in `reproducible`/`exact`). |
| **`VX_L1_PW`** | `auto` | Multi-GPU L1 Pipeline Wavefront overlap (`0` = serialized stages, `1` = overlapped wavefront). |
| **`VX_TP_HOST_FP16`** | `0` | Pure-PCIe Host-L3 AllReduce wire precision (`0` = lossless FP32 default; `2` = FP16 D2H/FP32 H2D; `1` = Full FP16 wire). |
| **`VX_CUBLAS_LIB`** | *(auto-detect)* | Explicit path to `libcublas.so.12` for dense prefill GEMM. |
| **`VX_DRAFTER`** / **`VX_POPULARITY`** / **`VX_ASSETS_DIR`** | *(auto-detect)* | Override paths to `.vxd` MTP drafter, expert popularity profile, or relocated `assets/` directory. |
| **`VX_DFLASH2_MODEL`** / **`VX_DFLASH2_VOCAB`** / **`VX_DFLASH2_DEVICE`** | *(unset)* | Auxiliary DFlash2/DMTP model directory, 64K vocab file, and auxiliary V100 device index for `4+1` decoding. |
| **`VX_DFLASH2_S4_PREFILL`** | `1` | Captures 5-layer (`L5/15/25/35/45`) DFlash2/DMTP taps directly inside S4 chunked prefill (`12K` TTFT `4.46×` faster). |
| **`VX_DMTP_BATCH_MIN_CAP`** | `4` | Per-request draft budget below which multi-slot DMTP automatically falls back to Native MTP with zero overhead (`N >= 4`). |
| **`VX_DMTP_MIN_T1_P`** / **`VX_DMTP_MIN_T1_P_RELAX`** | `0.55` / `0.40` | Native MTP `T1` confidence threshold below which DMTP defers to sequential MTP passes. |
| **`VX_CPU_ISA`** | `auto` (`avx2`) | Host CPU expert kernel ISA (`avx2`, `scalar`, or opt-in `avxvnni`, `avx512vnni`, `avx512`). |
| **`VX_S3`** / **`VX_S3_CROSS_NUMA`** | *(empty)* / `0` | Offloading track options and NUMA worker locality (`0` = primary local NUMA node). |
| **`VX_PF_SHORT_MAX`** | *(auto)* | Prompt length threshold switching from `CertainChain` decode-graph prefill to S4 chunked prefill in `default` mode. |
| **`VX_PAGED_KV`** / **`VX_RADIX_CACHE`** | `1` | 64-token physical KV paging and Copy-on-Write radix prefix caching (`0` = disable). |
| **`VX_PREFILL_INTERLEAVE`** | `1` | Interleaves long-prompt prefill chunks with active decode requests (`0` = disable). |
| **`VX_AUTO_KV_BUDGET`** | `1` | Sizes default serving slots/context via attention HBM + offloading slope solver (`0` = static defaults). |
| **`VX_STARTUP_TRIAL`** / **`VX_ONLINE_REPLAN`** | `auto` / `1` | Cached startup micro-trials and `20%` EWMA drift replanning (OFF in `reproducible`/`exact`). |
| **`VX_FAST_LOAD`** / **`VX_MMAP_PREFETCH`** | `1` | Parallel NUMA shard prefetching and weight upload (`0` = disable). |
| **`VX_PROBE_CACHE_DIR`** | `~/.cache/voltaxceed` | Directory storing hardware probe and autotune caches. |
| **`VX_API_KEY`** | *(unset)* | Bearer API key used by `vx serve` (auth enforcement) and `vx chat` / `vx ctl` (`Authorization` header). |
| **`VX_NO_HF_TOKEN`** | `0` | `1` suppresses `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` headers in `vx fetch-mtp` (`--no-hf-token`). |
| **`VX_SIM_VRAM_GB`** / **`VX_SIM_LINK_GBS`** | *(unset)* | Simulated per-card VRAM or PCIe link speed overrides for planner testing. |
| **`CX_ARCH_PACK`** / **`CX_ENABLE_DFLASH2`** | `volta` / `ON` *(Linux)* | CMake build-time architecture pack (`volta`, `ampere`, `blackwell`, `generic`) and optional DFlash2/DMTP plugin toggle. |

> **Note on Internal `VX_*` Knobs**: The variables listed above form the supported public configuration surface. Undocumented `VX_*` diagnostic, ablation, and micro-benchmark variables in the source tree are internal development knobs subject to change or removal without notice.
