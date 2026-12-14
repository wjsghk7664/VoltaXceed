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
For unit tests (`ctest`, `11/11`), deterministic policy simulation (`vx sim`), GGUF inspection (`vx inspect`), hypothetical planning (`vx plan --cards ...`), and mock HTTP tests (`vx serve --backend mock`):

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
| **`vx plan`** | Computes the 3-tier memory ledger (`V`/`VR`/`VRS`), expert residency, hit rate, and startup notice for local or hypothetical hardware.<br>`./build-volta/vx plan <model.gguf> [--ctx 8192] [--slots 8] [--kv f16\|k32\|f32\|i8] [--notice]`<br>`./build-volta/vx plan <model.gguf> --cards 16,16,32 --ram 128 --ctx 8192` |
| **`vx sim`** | Runs the deterministic planner & budget invariant suite (`CUDA` and `-DVX_CUDA=OFF`).<br>`./build-volta/vx sim` |
| **`vx env`** | Lists all 50 supported public `VX_*` environment variables, defaults, categories, and live values (`VX_API_KEY` redacted), in table or JSON format.<br>`./build-volta/vx env [--json env.json\|-]` |
| **`vx chat`** | Interactive terminal chat directly on V100 GPU(s) or attached to a running `vx serve` daemon.<br>`./build-volta/vx chat <model.gguf> [--drafter mtp.vxd\|@embedded] [--stages auto] [--lang-guard auto] [--no-relax] [--max-tokens 1024] [--no-think]`<br>`./build-volta/vx chat --url http://127.0.0.1:8080/v1` |
| **`vx serve`** | Starts the OpenAI & Ollama-compatible HTTP server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/models/:id`, `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps`, `/`, `/ui`, `/studio`, `/health`, `/metrics`, `/v1/status`) with the built-in zero-dependency **VoltaXceed Studio** WebUI (`/ui`; pass `--no-webui` to disable).<br>`./build-volta/vx serve <model.gguf> [--drafter mtp.vxd\|@embedded] [--lang-guard auto] [--host 127.0.0.1] [--port 8080] [--api-key SECRET] [--no-webui] [--stages auto] [--ctx 8192]` |
| **`vx bench`** | Runs multi-request serving benchmarks (`--no-relax` for strict lossless greedy; `--each-item` sweeps each prompt individually with optional per-item `"temperature"` overrides; supports `json_schema` / `grammar` / `json_object` items and Best-of-N GOLD peak/median summaries excluding warmup; `--backend mock` for GPU-free tests).<br>`./build-volta/vx bench <model.gguf> [--drafter mtp.vxd\|@embedded] --set prompts.json [--each-item] [--n 1,2,4,8] [--reps 4] [--max-tokens 128] [--no-relax]` |
| **`vx-prefill prefill`** | Standalone TTFT-separated pure prefill benchmark across `1×` GPU or multi-GPU `--stages` (`tp_ep`, `hybrid`, `pp`) with default `hi+lo` or `--opt-in pf_hi`.<br>`./build-volta/vx-prefill prefill <model.gguf> [--stages 0,1,2,3 --parallel auto\|tp_ep\|hybrid\|pp] --prompts p4k.tok,p16k.tok,p32k.tok --max-context 33792 --bench 4` |
| **`vx run`** | Low-level token-ID runner (ASCII comma-separated `.tok` files), reference KL evaluation (`--kl-ref`), and batch-invariance testing.<br>`./build-volta/vx run <model.gguf> --prompts p1.tok [--gen 64] [--bench 128] [--check-invariance]` |
| **`vx gpu-kcheck`** | Verifies dequantization, all 4 KV modes, GDN, router sync, and GEMV/MoE accuracy across all 38 formats against CPU FP32/FP64 references.<br>`./build-volta/vx gpu-kcheck <model.gguf> [--device 0] [--rows 64] [--timing]` |
| **`vx stage-plan`** / **`vx stage-trial`** | Inspects or benchmarks multi-GPU pipeline layer-split candidates.<br>`./build-volta/vx stage-plan <model.gguf> (--cards 0,1 \| --what-if 16x8,32x8)` |
| **`vx inspect`** | Validates GGUF shard layout, tensor bindings, layer pattern, and byte breakdown.<br>`./build-volta/vx inspect <model.gguf> [--json inspect.json]` |
| **`vx ctl`** | Controls a running `vx serve` daemon (`status`, `sleep`, `wake`, `cancel <id>`).<br>`./build-volta/vx ctl status [--url http://127.0.0.1:8080]` |
| **`vx pull`** | Pulls curated VoltaXceed GGUF models or DMTP drafters (or any Hugging Face `owner/repo`) with resumable downloads and SHA-256 verification.<br>`./build-volta/vx pull --list`<br>`./build-volta/vx pull qwen4-4.5bpw --dir ./models/qwen4 [--yes] [--check] [--conns 4]` |
| **`vx fetch-mtp`** | Downloads the 31 BF16 MTP drafter tensors (`~5.21 GB`, SHA-256 verified) for `vx-spec convert`.<br>`./build-volta/vx fetch-mtp ./mtp_raw [--yes] [--conns 4]` |

### HTTP Loopback Security (`403` / `415`)
When bound to `127.0.0.1` without `--api-key`, `vx serve` rejects non-loopback `Host` headers (`403`), cross-origin browser `Origin` headers (`403`), and non-JSON `POST` `Content-Type` headers (`415`) to block DNS rebinding and CSRF. Behind Docker UIs (e.g., Open WebUI) or reverse proxies, pass `--api-key <secret>` (or `VX_API_KEY`); for browser apps, also set `--cors-allow-origin <origin>`.

---

## 3. Key CLI Flags

- **`--stages auto`** (or `--stages 0,1,...`, `--split auto|B1,B2,...|CUTS@G0+G1+...`, `--parallel auto|pp|tp_ep|hybrid`, `--stage-link auto|p2p|host`, `--replicas auto|N`): plans single-GPU offloading, full-VRAM `TP+EP` (NVLink or Pure-PCIe Host-L3), `Dual TP+EP` / `Auto-Hybrid` chains, headroom-aware `PP` (with 2-lane concurrent serving), or DP replicas.
- **`--kv f16|k32|f32|i8|auto`**: runtime KV cache precision (`f16` default; `f32` enforced in `--mode exact`; `i8` requires `--mode default --opt-in kv_int8`).
- **`--api-key <key>`**, **`--cors-allow-origin <origin>`**, & **`--no-webui`**: Bearer/API-key auth, CORS origin allowlist, and optional switch to disable the built-in `/ui` VoltaXceed Studio HTML shell.
- **`--expert-ram-gb <GB>`** & **`--expert-vram-gb <GB>`**: caps pinned host RAM pool or GPU VRAM expert cache (`-1` = auto).
- **`--max-context <tokens>`** (or `--ctx <tokens>`): per-slot max context (`VX_AUTO_MAX_CONTEXT=1` clamps automatically to VRAM).
- **`--no-relax`**, **`--disable <name>`**, **`--opt-in <feature>`**: controls precision/lossy entries (see [PRECISION_MODES.md](PRECISION_MODES.md)).
- **`--lang-guard off|auto|force`** & **`--ban-mask <file>`**: prompt-aware script guard for Korean/English generation that masks CJK (Hanzi/Kana/Bopomofo/fullwidth Chinese punctuation), Cyrillic, Arabic, Thai, Indic, Hebrew, Vietnamese extended Latin, and combining diacritical mark tokens (plus incomplete CJK UTF-8 byte fragments) across both target and speculative drafter heads (`auto`: enabled when prompt has zero banned tokens and no structured output grammar is active, passing Chinese/Japanese prompts and JSON/GBNF structured requests through untouched; `force`: always apply the ban mask; `off`: disabled). Under `--no-relax`, lossless parity is defined against the same guard-masked target distribution.
- **`--track-opt s3:...`**: offloading policy options (e.g., `s3:auto_policy=2;cpus=0-7;policy=waterfill`).

---

## 4. Public Environment Variables

Run `./build-volta/vx env [--json -]` to inspect this exact 50-variable public registry (`src/core/env_registry.h`) along with live process overrides (`VX_API_KEY` is redacted automatically).

| Variable | Default | Description |
|---|---|---|
| **`VX_DEFAULT_RELAX`** | `1` | `0` disables default-on greedy `relax` (`--no-relax`); non-zero keeps `R=0.30, prose=0.10` in unshaped greedy `default` mode. |
| **`VX_LANG_GUARD`** / **`VX_BAN_MASK`** | `off` / *(unset)* | Environment equivalents of `--lang-guard off\|auto\|force` and `--ban-mask <file>` (applied cleanly to both target and speculative drafter heads). |
| **`VX_KV_DTYPE`** | `f16` (`exact`: `f32`) | Runtime KV cache precision (`f16`, `k32`, `f32`, `i8`, `auto`). |
| **`VX_API_KEY`** | *(unset)* | Bearer / `x-api-key` authentication token for `vx serve` HTTP endpoints (redacted in `vx env` output). |
| **`VX_AUTO_TP_EP`** | `1` | Automatic `TP+EP`, `Dual TP+EP`, and `Hybrid` selection under `--stages auto --parallel auto` (`0` = stay on `PP`). |
| **`VX_PARALLEL_MODE`** | `auto` | Default multi-GPU parallel mode override (`auto`, `pp`, `tp_ep`, `hybrid`). |
| **`VX_PP_LANES`** | `1` *(auto-probed)* | Async 2-lane `PP` concurrent serving (`0` = disable; OFF in `reproducible`/`exact`). |
| **`VX_L1_PW`** | `auto` | Multi-GPU L1 Pipeline Wavefront overlap (`0` = serialized stages, `1` = overlapped wavefront). |
| **`VX_TP_LL16`** | `1` | Verified-NVLink LL16 low-latency AllReduce for `TP+EP` decode windows (`0` falls back to the legacy AllReduce path). |
| **`VX_TP_HOST_FP16`** | `0` | Pure-PCIe Host-L3 AllReduce wire precision (`0` = lossless FP32 default; `2` = FP16 D2H/FP32 H2D; `1` = Full FP16 wire). |
| **`VX_DENSE_Q8S`** | `1` (`sm_70`) | Enables Volta `sm_70` global dense `Q8S` lane-repacked GEMV weights (`0` keeps raw `Q8_0` layout). |
| **`VX_FITQ_SP`** | `1` (`sm_70`) | Enables Volta `sm_70` `FITQ-SP` split-plane zero-SMEM MoE routed-expert kernels (`0` falls back to canonical SMEM kernels). |
| **`VX_CUBLAS_LIB`** | *(auto-detect)* | Explicit path to `libcublas.so.12` for dense prefill GEMM. |
| **`VX_DRAFTER`** / **`VX_POPULARITY`** / **`VX_ASSETS_DIR`** | *(auto-detect)* | Override paths to `.vxd` / `@embedded` MTP drafter, expert popularity profile, or relocated `assets/` directory. |
| **`VX_DFLASH2_MODEL`** / **`VX_DFLASH2_VOCAB`** / **`VX_DFLASH2_DEVICE`** | *(unset)* | Auxiliary DFlash2/DMTP model directory, compact 64K–128K vocab file (auto-discovers bundled `128K` `qwen4_enko_vocab128k_ids.txt` / `qwen38fn_enko_vocab128k_ids.txt` relative to `assets/` or the executable install prefix when unset), and auxiliary V100 device index for `4+1` or `4+0` co-resident decoding. |
| **`VX_DFLASH2_S4_PREFILL`** | `1` | Captures 5-layer DFlash2/DMTP taps (`L5/15/25/35/45` Flash-Next; `L20/24/28/32/36` Qwen4-35B-A3B) directly inside S4 chunked prefill. |
| **`VX_DFLASH2_TAP_MODE`** / **`VX_DFLASH2_TAP_LAYERS`** | *(auto)* | Override DFlash2/DMTP tap extraction mode (`attn_mix`\|`mixed`\|`1` vs `hc4_mean`\|`hc4`\|`0`; default auto from drafter `config.json`, or `attn_mix` for `H=2048` Qwen4 and `hc4_mean` for `H=2560` Flash-Next) and exact 5 comma-separated, strictly ascending 0-based target body layer indices in `[0, n_layer)` (e.g., `20,24,28,32,36` for Qwen4 `attn_mix` or `5,15,25,35,45` for Flash-Next `hc4_mean`; trailing `nextn` indices are rejected). |
| **`VX_DFLASH2_ZFULL`** | `0` | Opt-in exact compact-vocab (64K–128K) partition logsumexp normalization in DFlash2/DMTP top-k (`0` keeps fast top-16 normalization). |
| **`VX_DMTP_BATCH_MIN_CAP`** | `4` (`3` Qwen4) | Per-request draft budget below which multi-slot DMTP automatically falls back to Native MTP with zero overhead (`4` for Flash-Next `N >= 4`; `3` for Qwen4 `H=2048` so `N = 4` enters batched `DMTP-v4` / `DMTP-v3` at `R = 16`). |
| **`VX_DMTP_MIN_T1_P`** / **`VX_DMTP_MIN_T1_P_RELAX`** | `0.55` (`0.45` Qwen4) / `0.40` | Native MTP `T1` confidence threshold below which DMTP defers to sequential MTP passes. |
| **`VX_DMTP_TREE`** | `1` | Free-slot Top-2 sibling branching inside unused verify-bucket slots (`0` = off, `1` = all modes, `2` = strict only). |
| **`VX_DMTP_EWMA`** | `1` | Online spike-winsorized verify-bucket latency EWMA tracker for `R = 2/3/4/8/12/16` (`0` = static cost priors). |
| **`VX_DMTP_D2D`** | `1` | Direct HBM2 device-to-device tap staging for `4+0` co-resident DMTP (`0` forces pinned host staging). |
| **`VX_P15_L1X_Q8`** / **`VX_P15_L1X_Q8_MIN_R`** | `1` (`sm_70`) / `9` | Enables coalesced `Q8_0` 22-bit Volta Tensor Core decode GEMV (`l1x_q8_tc2_kernel`) when a single kernel launch carries `min_r <= R <= 16` rows (`128 <= K <= 6144` multiple of `128`, `M >= 256` multiple of `32`). In default decode, the shape-matching `R = 12` / `R = 16` buckets qualify (larger batched windows `R >= 17` such as `C=4..C=16` dispatch to single-read HMMA `pf_gemm_hilo` via `VX_DENSE_R_GEMM=1` when `>= 512 MiB` VRAM is free). Requires `--mode default`, `!sel.verify` (`vx-spec check` / `exact` / `reproducible` bypass automatically), and non-batch-invariant execution. |
| **`VX_P15_RTBF16`** / **`VX_P15_RTBF16_MIN_R`** / **`VX_P15_RTBF16_ALL`** | `1` (`sm_70`) / `9` / `0` | Enables `BF16` 22-bit Volta Tensor Core decode GEMV (`router_fp16_hilo_kernel<IS_BF16=true>`) when a single kernel launch carries `min_r <= R <= 16` rows (default decode hits `R = 12` / `R = 16`; `R >= 17` uses HMMA `pf_gemm_hilo` when `VX_DENSE_R_GEMM=1`), with `K == 2048` and `512 <= M0 <= 640` (`M0 % 32 == 0`) by default to avoid concurrent `sh_st` contention (`VX_P15_RTBF16_ALL=1` lifts the `M0 >= 512` lower bound while keeping `K == 2048` and `M0 <= 640`). Requires `--mode default`, `!sel.verify`, and non-batch-invariant execution. |
| **`VX_CPU_ISA`** | `auto` (`avx2`) | Host CPU expert kernel ISA (`avx2`, `scalar`, or opt-in `avxvnni`, `avx512vnni`, `avx512`). |
| **`VX_S3`** / **`VX_S3_CROSS_NUMA`** | *(empty)* / `0` | Offloading track options and NUMA worker locality (`0` = primary local NUMA node). |
| **`VX_PF_SHORT_MAX`** | *(auto)* | Prompt length threshold switching from `CertainChain` decode-graph prefill to S4 chunked prefill in `default` mode. |
| **`VX_PAGED_KV`** / **`VX_RADIX_CACHE`** | `1` | 64-token physical KV paging and Copy-on-Write radix prefix caching (`0` = disable). |
| **`VX_PREFILL_INTERLEAVE`** | `1` | Interleaves long-prompt prefill chunks with active decode requests (`0` = disable). |
| **`VX_AUTO_KV_BUDGET`** | `1` | Sizes default serving slots/context via attention HBM + offloading slope solver (`0` = static defaults). |
| **`VX_STARTUP_TRIAL`** / **`VX_ONLINE_REPLAN`** | `auto` / `1` | Cached startup micro-trials and `20%` EWMA drift replanning (OFF in `reproducible`/`exact`). |
| **`VX_FAST_LOAD`** / **`VX_MMAP_PREFETCH`** | `1` | Parallel NUMA shard prefetching and weight upload (`0` = disable). |
| **`VX_PROBE_CACHE_DIR`** | `~/.cache/voltaxceed` | Directory storing hardware probe and autotune caches. |
| **`VX_SIM_VRAM_GB`** / **`VX_SIM_LINK_GBS`** | *(unset)* | Simulated per-card VRAM or PCIe link speed overrides for planner testing. |

> **Note on Internal `VX_*` Knobs**: The variables listed above form the supported public configuration surface. Undocumented `VX_*` diagnostic, ablation, and micro-benchmark variables in the source tree are internal development knobs subject to change or removal without notice.
