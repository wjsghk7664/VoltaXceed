# Build Instructions, CLI Reference & Environment Variables

---

## 1. Build Instructions (Linux `x86_64` · Volta `sm_70` · CUDA 12.8 / 12.9)

### Prerequisites

- **CMake**: `>= 3.24` (`Ninja` recommended: `-G Ninja`).
- **CUDA Toolkit**: **CUDA 12.8 or CUDA 12.9** (*NVIDIA dropped `sm_70` in CUDA 13.x*).
  - Links static `cudart` with zero compile-time cuBLAS/cuDNN/CUTLASS dependencies.
  - Optional runtime `dlopen` of `libcublas.so.12` via `VX_CUBLAS_LIB` accelerates dense prefill GEMM, with built-in Volta Tensor Core fallback.
- **NVIDIA Driver**: Linux `>= 525.60.13` and `< R590` using the **NVIDIA proprietary kernel module** (`nvidia-open` does not support Volta; pass `--ignore-driver` to bypass checks).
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

Built executables and optional CMake flags:

- **`vx`**: Unified CLI, interactive chat, planner, simulator, and HTTP server.
- **`vx-serve`**, **`vx-spec`**, **`vx-tier`**, **`vx-prefill`**: Standalone HTTP server, speculative, SSD-tier, and prefill drivers.
- **CMake Options**: Pass `-DVX_WERROR=ON` for zero-warning builds, or `-DCX_ENABLE_DFLASH2=OFF` to omit the optional DFlash2/DMTP plugin.

### Host-Only Build Without CUDA (`-DVX_CUDA=OFF`)

Supports unit tests (`ctest`, `11/11`), deterministic policy simulation (`vx sim`), and GGUF inspection (`vx inspect`).

Also supports hypothetical hardware planning (`vx plan --cards ...`) and mock HTTP tests (`vx serve --backend mock`):

```bash
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
./build-host/vx sim
```

---

## 2. CLI Command Reference

### 2.1 Discovery, Planning & Diagnostics

| Command | Description |
|---|---|
| **`vx probe`** | Probes V100 GPUs, VRAM, NUMA/CPU topology, host RAM, PCIe/HBM bandwidth, and P2P/NVLink links. |
| **`vx plan`** | Computes 3-tier memory ledger (`V`/`VR`/`VRS`), Rung 1–5 VRAM budget, residency, hit rate, topology-aware parallelism advice, and notice. |
| **`vx sim`** | Runs the deterministic planner & budget invariant suite (`CUDA` and `-DVX_CUDA=OFF`). |
| **`vx env`** | Lists all 141 public `VX_*` variables, defaults, categories, and live values (`VX_API_KEY` redacted). |
| **`vx inspect`** | Validates GGUF shard layout, tensor bindings, layer pattern, and byte breakdown. |
| **`vx stage-plan`** / **`vx stage-trial`** | Inspects or benchmarks multi-GPU pipeline layer-split candidates. |

```bash
./build-volta/vx probe [--remeasure] [--no-mem] [--no-link] [--json probe.json]

./build-volta/vx plan <model.gguf> [--ctx 8192] [--slots 8] \
  [--kv f16|k32|f32|k16v8|i8|k8v4|q4] [--notice]
./build-volta/vx plan <model.gguf> --cards 16,16,32 --ram 128 --ctx 8192

./build-volta/vx sim
./build-volta/vx env [--json env.json|-]
./build-volta/vx inspect <model.gguf> [--json inspect.json]
./build-volta/vx stage-plan <model.gguf> (--cards 0,1 | --what-if 16x8,32x8)
```

### 2.2 Chat, Serving, Daemon Control & Remote Workers

| Command | Description |
|---|---|
| **`vx chat`** | Interactive terminal chat directly on V100 GPU(s) or attached to a running `vx serve` daemon. |
| **`vx serve`** | Starts the OpenAI, Anthropic & Ollama-compatible HTTP server with streaming SSE and tool calling. |
| **`vx ctl`** | Controls a running `vx serve` daemon (`status`, `sleep`, `wake`, `cancel`, `swap`, `lora`). |
| **`vx m5-aux-worker`** | Single-session remote auxiliary expert daemon for 2-server `Mistral 5` / `NemoChonk-Flash-422B` All-VRAM over RoCEv2 RDMA or TCP. |
| **`vx m5-pp-worker`** | Remote multi-stage pipeline-parallel (`--pp-peer`) tail worker daemon for 2-server `Mistral 5` / `NemoChonk-Flash-422B` All-VRAM over RoCEv2 RDMA or TCP. |
| **`vx ds41-aux-worker`** / **`vx ds41-pp-worker`** | Remote auxiliary expert (`--aux-peer`) and 2-node pipeline-parallel (`--pp-peer`) worker daemons for `DeepSeek-V4.1` over RoCEv2 RDMA or TCP. |

- **`vx chat` Remote Mode**: Attach to an existing `vx serve` daemon via `--url http://127.0.0.1:8080/v1`.
- **`vx serve` Endpoints**:
  - OpenAI & Control: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/models/:id`, `/v1/models/swap`, `/v1/lora`, `/v1/status`, `/`, `/health`, `/metrics`.
  - Anthropic: `/v1/messages`, `/v1/messages/count_tokens`.
  - Ollama: `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps`.
- **`vx ctl` Subcommands**: `status`, `sleep`, `wake`, `cancel <id>`, `swap <model.gguf>`, `lora [name scale]`.
- **`vx m5-aux-worker` Pairing**: Runs over 40GbE/RoCEv2 RDMA or TCP paired with `--remote-aux <host:port>` on the primary node.
  - Requires `--replicas 1` on `vx serve`/`vx bench`/local `vx chat`; `vx run` is inherently single-replica and does not accept `--replicas`.
  - `--once` exits after the first client session closes; omit `--once` if automatic TCP-only reconnect after a fatal RDMA handshake is needed.

```bash
# Direct GPU chat or remote daemon attachment
./build-volta/vx chat <model.gguf> [--drafter mtp.vxd|@embedded] [--stages auto] \
  [--lang-guard auto] [--no-relax] [--max-tokens 1024] [--no-think]
./build-volta/vx chat --url http://127.0.0.1:8080/v1

# HTTP server & daemon control
./build-volta/vx serve <model.gguf> [--drafter mtp.vxd|@embedded] [--lang-guard auto] \
  [--lora adapter.gguf[:scale]] [--prefix-cache-dir DIR] \
  [--host 127.0.0.1] [--port 8080] [--api-key SECRET] [--stages auto] [--ctx 8192]
./build-volta/vx ctl status [--url http://127.0.0.1:8080]

# Mistral 5 & DeepSeek-V4.1 remote auxiliary / PP workers
./build-volta/vx m5-aux-worker <model.gguf> --listen 10.254.42.2:19800 \
  [--gpus 0,1,2] [--vram-reserve-mb 384] [--once]
./build-volta/vx m5-pp-worker <model.gguf> --listen 10.254.42.2:19810 \
  [--gpus 0,1,2] [--load-threads N] [--once]
./build-volta/vx ds41-aux-worker --bind 10.254.42.2 --port 29410 [--gpus 0,1,2] [--once]
./build-volta/vx ds41-pp-worker --bind 10.254.42.2 --port 29420 [--gpus 0,1,2] [--model <dir>] [--once]
```

### 2.3 Benchmarking, Verification & Asset Downloads

| Command | Description |
|---|---|
| **`vx bench`** | Runs single- or multi-request serving benchmarks with Best-of-N GOLD summaries (excluding warmup). |
| **`vx-prefill prefill`** | Standalone TTFT-separated pure prefill benchmark across `1×` GPU or multi-GPU `--stages`. |
| **`vx run`** | Low-level token-ID runner (ASCII comma-separated `.tok`), reference KL (`--kl-ref`), and invariance tests. |
| **`vx gpu-kcheck`** | Verifies dequantization, all 7 KV modes, GDN, router sync, and GEMV/MoE across all 44 formats vs CPU. |
| **`vx pull`** | Downloads curated VoltaXceed GGUFs, drafters, or any HF `owner/repo` with resume & SHA-256 checks. |
| **`vx fetch-mtp`** | Downloads the 31 BF16 MTP drafter tensors (`~5.21 GB`, SHA-256 verified) for `vx-spec convert`. |

- **`vx bench` Highlights**:
  - Supports `--no-relax` (strict lossless greedy), `--each-item` (per-prompt sweeps with optional per-item `"temperature"`), and `--backend mock` (GPU-free tests).
  - Semicolon-separated `--set "a.json@1;b.json@2,4,8,16" --out "a_out.json;b_out.json"` sweeps multiple prompt sets and concurrency lists on one loaded server.
  - Supports `json_schema` / `grammar` / `json_object` items and scales up to `--rows 512 --max-save 64` on all-VRAM multi-GPU `TP-EP` (`--stages 0,1,2,3 --parallel tp_ep`).
- **`vx-prefill prefill` Precision**: Supports `tp_ep`, `hybrid`, and `pp` stages with default-on 1-pass `pf_hi` in `--mode default`.
  - Switch to 2-pass `hi+lo` via `--disable pf_hi`, `VX_PF_HILO=1`, or `--mode exact`/`lossless`/`reproducible`.
- **`vx gpu-kcheck` Coverage**: Verifies all 7 KV modes (`f16`, `k32`, `f32`, `k16v8`, `i8`, `k8v4`, `q4` + QJL) and all 44 formats against CPU FP32/FP64 references.

```bash
./build-volta/vx bench <model.gguf> [--drafter mtp.vxd|@embedded] --set prompts.json \
  [--each-item] [--n 1,2,4,8] [--slots 16 --rows 64] [--reps 4] [--max-tokens 128] [--no-relax]

./build-volta/vx-prefill prefill <model.gguf> [--stages 0,1,2,3 --parallel auto|tp_ep|hybrid|pp] \
  --prompts p4k.tok,p16k.tok,p32k.tok --max-context 33792 --bench 4

./build-volta/vx run <model.gguf> --prompts p1.tok [--gen 64] [--bench 128] [--check-invariance]
./build-volta/vx gpu-kcheck <model.gguf> [--device 0] [--rows 64] [--timing]

./build-volta/vx pull --list
./build-volta/vx pull qwen4-vtq-5.1bpw --dir ./models/qwen4-vtq51 [--yes] [--check] [--conns 4]
./build-volta/vx fetch-mtp ./mtp_raw [--yes] [--conns 4]
```

### HTTP Loopback Security (`403` / `415`)

- Bound to `127.0.0.1` without `--api-key`, `vx serve` blocks DNS rebinding and CSRF:
  - Rejects non-loopback `Host` (`403`), cross-origin `Origin` (`403`), and non-JSON `POST` `Content-Type` (`415`).
- Behind Docker UIs (e.g., Open WebUI) or reverse proxies, pass `--api-key <secret>` (or `VX_API_KEY`); for browser apps, also set `--cors-allow-origin <origin>`.

---

## 3. Key CLI Flags

- **Multi-GPU Staging & Parallelism**:
  - Flags: `--stages auto` (or `--stages 0,1,...`), `--split auto|B1,B2,...|CUTS@G0+G1+...`, `--parallel auto|pp|tp_ep|hybrid`, `--stage-link auto|p2p|host`, `--replicas auto|N`.
  - Plans single-GPU offloading, full-VRAM `TP+EP` (NVLink or Pure-PCIe Host-L3), `Dual TP+EP` / `Auto-Hybrid` chains, headroom-aware `PP` (2-lane concurrent serving), or DP replicas.
- **`--kv f16|k32|f32|k16v8|i8|k8v4|q4|auto`** (Runtime KV Cache Precision):
  - `f16` default on Tier 0 surplus GPUs; `f32` enforced in `--mode exact` / `--mode lossless`.
  - Manual `--kv k16v8|i8|k8v4|q4` requires `--mode default` with matching `--opt-in kv_k16v8` / `--opt-in kv_int8` / `--opt-in kv_k8v4` / `--opt-in kv_q4`.
  - `q4` uses pure `sm_70`-safe Hadamard NVFP4 + default-on TurboQuant 1-bit QJL K-cache sidecar.
  - On VRAM-squeezed `--mode default` GPUs, `VX_AUTO_VRAM_PLAN=1` may auto-select `i8`/`q4` at Rung 3–4.
    - Block auto-selection via `--kv f16`, `VX_AUTO_VRAM_PLAN=lossless` / `0`, or `--disable kv_int8` / `--disable kv_q4`.
  - *Note*: `mistral5` supports `--kv f16|f32|auto` only and rejects the other 5 KV modes explicitly.
- **`--api-key <key>` & `--cors-allow-origin <origin>`**: Bearer/API-key auth and CORS origin allowlist.
- **`--expert-ram-gb <GB>` & `--expert-vram-gb <GB>`**: Caps pinned host RAM pool or GPU VRAM expert cache (`-1` = auto).
- **`--max-context <tokens>`** (or `--ctx <tokens>`): Per-slot max context (auto-clamped to VRAM via `VX_AUTO_KV_BUDGET=1` or internal knob `VX_AUTO_MAX_CONTEXT=1`).
- **`--mode default|exact|lossless|reproducible|fast`** (or `VX_MODE`):
  - Selects a runtime precision/acceleration bundle while keeping every individual flag overridable.
  - `lossless` enforces `f32` KV with zero lossy kernels while admitting lossless `VTQ`/`FITQ` `dense2` + strict `DFlash2`.
  - `fast` bundles `pf_hi`, `pf_far`, `pf_lastdead`, and `relax 0.30/0.10`.
- **Fine-Grained Precision & Feature Overrides**:
  - Flags: `--no-relax`, `--relax <R>`, `--relax-prose <R>`, `--route-tau <T>`, `--pf-far-topk <K>`, `--pf-far-near <N>`, `--pf-lastdead 0|1`, `--disable <name>`, `--opt-in <feature>`.
  - Includes `--opt-in hobbit` for mixed-precision `Q4_0` shadow expert offloading on high-bit (`>5 bpw`) models (see [PRECISION_MODES.md](PRECISION_MODES.md)).
- **Sampling, Penalties & Async Delivery**:
  - Defaults for `vx serve`/`vx chat`: `--temperature <T>` (`0.7`), `--top-p <P>` (`0.95`), `--top-k <K>` (`20`), `--min-p <P>` (`0.05`).
  - Advanced samplers & penalties: `--top-nsigma <S>`, `--xtc-probability <P>`, `--xtc-threshold <T>` (exact lossless XTC), `--repeat-penalty <R>`, `--dry-multiplier <M>`.
  - Delivery overlap: `--no-async-overlap` disables async CPU detokenization & HTTP/SSE overlap.
- **Language Guard & Script Controls** (`--lang-guard`, `--lang-profile`, `--ban-mask`, `--ko-en-penalty`):
  - `--lang-guard off|auto|force|auto-ko-only|force-ko-only|auto-en|force-en|auto-latin|force-latin`, `--lang-profile ko-en|ko|en|latin`, `--ban-mask <file>`, `--ko-en-penalty off|auto|<val>`.
  - Masks foreign-script tokens across target and speculative drafter heads (under `--no-relax`, lossless parity matches the guard-masked target distribution).
  - **`ko-en` (default)**: Keeps Korean Hangul + English/Latin + code/math/emoji while banning CJK/Kana/Cyrillic/Arabic/Thai/Indic/Hebrew/Vietnamese.
  - **`ko` / `ko-only`**: Opt-in pure Korean chat mode that also bans English/Latin letters.
    - In `auto` mode, chat-template role headers (`system`/`user`/`assistant`/`tool` after `<|im_start|>`) are ignored, and English/code prompts auto-disarm the guard.
  - **`latin` & `en`**: `latin` bans Hangul + CJK/non-Latin while allowing Western European accents; `en` enforces strict English/code/math (also banning Hangul and accented Latin letters).
  - **`--ko-en-penalty`**: Soft logit penalty (default `1.5` when `auto`/`on`, or any `[0, 10]` float; per-request `vx_ko_en_penalty`), unified with `LangGuardProfile`.
    - Penalizes generic English prose words during Korean conversations without banning acronyms or technical terms.
  - **CJK Punctuation**: In `auto` mode, pasted CJK fullwidth punctuation stays banned in output without disarming `auto`.
  - **EN-64K Draft Vocab**: Setting `--lang-profile en|latin` (or `--lang-guard auto-en|force-en`) prefers pure-English 64K draft vocabularies (`99.86%` EN coverage):
    - `assets/qwen4_en_vocab64k_ids.txt` and `assets/qwen38fn_en_vocab64k_ids.txt`.
- **`--prefix-cache-dir <dir>`, `--prefix-cache-ram <MB>`, & `--prefix-cache-max-gb <GB>`**:
  - Enables HiCache L2 Host RAM demotion and L3 NVMe persistent `.vxp` radix prefix checkpoints across server restarts with automatic model/KV compatibility hashing.
- **`--lora <adapter.gguf>[:scale]` (repeatable) & `/v1/lora`**:
  - Attaches one or more `llama.cpp`-format GGUF LoRA adapters to dense layers at runtime with zero unused overhead.
  - Supports graph-safe hot-scaling via `GET`/`POST /v1/lora` or `vx ctl lora`.
- **`--remote-aux <host:port>`** (or `VX_M5_REMOTE_AUX`):
  - Connects a `Mistral 5` primary node (`vx serve`, `vx bench`, local `vx chat`, or `vx run`) to a single-session `vx m5-aux-worker`.
  - Verifies identical checkpoints via full-content 128-bit weight fingerprint + `relu_sqr_clamp`.
  - Spills overflow routed experts onto a second server's V100 GPUs for 100% All-VRAM execution (`none`/`off`/`0` disables).
  - On `vx serve`/`vx bench`/local `vx chat`, `--replicas auto` stays at 1 and explicit `--replicas > 1` is rejected (`vx run` is inherently single-replica and does not take `--replicas`).
- **`--pp-peer <host:port>`** (or `VX_M5_PP_PEER`):
  - Connects a `Mistral 5` primary node (`vx-prefill`, `vx serve`, `vx bench`, `vx chat`, or `vx run`) to a `vx m5-pp-worker` over RoCEv2 RDMA or TCP for general topology-adaptive multi-stage Hybrid `TP × PP` with native `mistral5_mtp` lossless speculative decoding and per-stage CUDA Graphs.
  - Auto-groups NVLink cliques and PCIe VRAM tiers on both nodes and runs an exact DP layer-cut solver with topology-adaptive pipeline direction (`Remote-Head → Local-NV4-Tail` by default when the primary terminal stage has higher bandwidth, placing `lm_head` (`V/4`) + 1-Graph fused MTP locally on `NVLink4` with zero-RTT piggybacked commit; set `VX_M5_PP_REMOTE_HEAD=0` for `Local-Head` prefill-max `3,892.7 tok/s` at `32K`).
  - Mutually exclusive with `--remote-aux` (`--pp-peer` targets `100%` All-VRAM prefill-heavy + PP+MTP serving; `--remote-aux` still yields peak `C=1` interactive decode).
- **`--track-opt s3:...`**: Offloading policy options (e.g., `s3:auto_policy=2;cpus=0-7;policy=waterfill`).

---

## 4. Public Environment Variables

Run `./build-volta/vx env [--json -]` to inspect this exact 148-variable public registry (`src/core/env_registry.h`) and live overrides (`VX_API_KEY` redacted).

### 4.1 Precision Modes, Relaxation, Routing, Prefill & Language Guard

| Variable | Default | Description |
|---|---|---|
| **`VX_MODE`** | `default` | Default runtime precision preset (`default`, `exact`, `lossless`, `reproducible`, `fast`) when `--mode` is omitted. |
| **`VX_DEFAULT_RELAX`** | `1` | `0` disables default-on greedy `relax` (`--no-relax`); non-zero keeps `R=0.30, prose=0.10` in unshaped greedy `default`. |
| **`VX_ADAPTIVE_RELAX`** | `1` | Per-request adaptive variable relaxed acceptance in unshaped greedy relaxed mode (`0` keeps static `base_r`). |
| **`VX_ROUTE_TAU`** | `0` | Dynamic MoE routing gate threshold (`w_k < tau * sum(w)`, top-1 kept, no renorm; `0` = off; CLI `--route-tau`). |
| **`VX_PF_FAR_TOPK`** / **`VX_PF_FAR_KEEP`** | *(auto)* | Far-context prefill MoE top-k and near-tail keep count when `pf_far` is active (`0` disables; `--pf-far-topk`/`--pf-far-near`). |
| **`VX_PF_LASTDEAD`** | `1` | Skips unused non-logit rows on terminal prefill layer (`1` default in `default`/`fast`; `0` or `--pf-lastdead 0`). |
| **`VX_PF_HILO`** | `0` | Forces exact 2-pass FP16 `hi+lo` S4 prefill activations (`0` uses fast 1-pass `pf_hi` + cuBLAS MoE in `default`). |
| **`VX_PF_FA2_SPARSE`** / **`VX_PF_MOE_ZEROSYNC`** / **`VX_PF_GDN_WY2_CH64`** | `0` / `0` / `0` | Opt-in Wave 2 prefill accelerators: `Br=16` sparse QSA FA2, zero-host-sync fused `HMMA.884` grouped MoE, and `CH=64` GDN WY2 (`0` default preserves peak `sm_70` pure prefill; OFF in `exact`/`reproducible`). |
| **`VX_PF_SHORT_MAX`** | *(auto)* | Prompt length threshold switching from `CertainChain` decode-graph prefill to S4 chunked prefill in `default` mode. |
| **`VX_LANG_GUARD`** / **`VX_LANG_PROFILE`** | `off` / `ko-en` | Environment equivalents of `--lang-guard` and `--lang-profile` across both target and speculative drafter heads. |
| **`VX_BAN_MASK`** / **`VX_KO_EN_PENALTY`** | *(unset)* / `0` | Environment equivalents of `--ban-mask <file>` and `--ko-en-penalty` (`en`/`latin` also prefers `*_en_vocab64k_ids.txt`). |

- **`VX_ADAPTIVE_RELAX` Thresholds**:
  - Auto-bypasses to `0.0` at `>= 0.76` exact hit, tightens over `[0.68, 0.76)`, and backs off on persistent post-relax next-window collapse (`>= 0.68` / `0.85` across `>= 4` samples).
  - Probes every 8 bypass windows and is never looser than `base_r`.
- **Strict-Mode Rejections**: `VX_ROUTE_TAU` is rejected in `exact`/`lossless`/`reproducible`; `exact`/`lossless`/`reproducible` always enforce `HiLo` and reject `VX_PF_HILO=0`.
- **Language Guard Values**:
  - `VX_LANG_GUARD`: `off`, `auto`, `force`, `auto-ko-only`, `force-ko-only`, `auto-en`, `force-en`, `auto-latin`, `force-latin`.
  - `VX_LANG_PROFILE`: `ko-en`, `ko`, `en`, `latin`; `VX_KO_EN_PENALTY`: `off`, `auto`, or `<val>`.

### 4.2 KV Cache, Memory Budget, Requantization & Security

| Variable | Default | Description |
|---|---|---|
| **`VX_KV_DTYPE`** / **`VX_KV_QJL`** | `f16` (`exact`: `f32`) / `1` | Runtime KV precision (`f16`, `k32`, `f32`, `k16v8`, `i8`, `k8v4`, `q4`, `auto`) and `KvMode::Q4` 1-bit QJL sidecar (`0` off). |
| **`VX_KV_RAM`** / **`VX_KV_RAM_PAGES`** | `1` / `0` | Lossless active `KvTier::Ram` pinned host RAM spillover when `--ctx` exceeds VRAM (`0` disables / `0` = auto pages). |
| **`VX_PAGED_KV`** / **`VX_KV_BT_2D`** / **`VX_RADIX_CACHE`** | `1` | 64-token physical KV paging, 2D `[max_req][max_pages]` `block_table` collapse (`0` keeps 3D), and CoW radix prefix caching (`0` = disable). |
| **`VX_PREFIX_CACHE_DIR`** / **`VX_PREFIX_CACHE_MAX_GB`** | *(unset)* / `16` | L3 NVMe persistent `.vxp` prefix cache directory and disk quota (`GB`, LRU file eviction). |
| **`VX_PREFIX_CACHE_RAM_MB`** / **`VX_HICACHE_RAM_MB`** | `auto` / `auto` | HiCache L2 Host RAM demotion budget (`MB`, `auto` = `min(4 GiB, avail/4)`, `0` = off; alias pair). |
| **`VX_AUTO_KV_BUDGET`** | `1` | Sizes default serving slots/context via attention HBM + offloading slope solver (`0` = static defaults). |
| **`VX_AUTO_VRAM_PLAN`** | `1` | Runs dynamic VRAM Pareto budget planner (Rung 1–5) in `--mode default` (`lossless` = lossless levers only; `0` = off). |
| **`VX_DENSE_RQ`** / **`VX_HEAD_RQ`** | *(unset)* | Manual opt-in load-time dense projection & `lm_head` requantization target formats (e.g. `q4_k`, `iq4_nl`, `q5_k`, `q6_k`). |
| **`VX_API_KEY`** | *(unset)* | Bearer / `x-api-key` authentication token for `vx serve` HTTP endpoints (redacted in `vx env` output). |

- **`VX_KV_RAM` Overhead**: Zero overhead when `n_ram_pages == 0`.
- **`VX_AUTO_VRAM_PLAN` Rungs**:
  - Tier 0 surplus GPUs stay untouched at Rung 0 (`FP16` KV); `--mode exact`, `--mode lossless`, and `--mode reproducible` always stay at Tier 0.
  - VRAM-squeezed GPUs first apply lossless levers (drafter `host_emb`/`host_cb`/`Q4`/`64K` & 1-buf prefill).
  - If S3 expert headroom still needs room, Rung 3–5 activates `Int8`/`Q4` KV and `Q5_K`/`Q4_K`/`Q6_K` dense/head RQ (reported in startup notice).
  - `VX_AUTO_VRAM_PLAN=lossless` blocks `Int8`/`Q4` KV and dense/head RQ; `--disable kv_int8`, `--disable kv_q4`, `--disable dense_rq`, `--disable head_rq`, or `--kv f16` block specific rungs.
- **`VX_DENSE_RQ` / `VX_HEAD_RQ` Rules**:
  - Require `--mode default` (rejected in `exact`/`lossless`/`reproducible`).
  - Empty = auto via `VX_AUTO_VRAM_PLAN=1` Rung 5 on VRAM-squeezed GPUs, or off on Tier 0 surplus / `VX_AUTO_VRAM_PLAN=lossless` / `0`.

### 4.3 Multi-GPU Parallelism, Collectives & Transport

| Variable | Default | Description |
|---|---|---|
| **`VX_AUTO_TP_EP`** | `1` | Automatic `TP+EP`, `Dual TP+EP`, and `Hybrid` selection under `--stages auto --parallel auto` (`0` = stay on `PP`). |
| **`VX_PARALLEL_MODE`** | `auto` | Default multi-GPU parallel mode override (`auto`, `pp`, `tp_ep`, `hybrid`). |
| **`VX_PP_LANES`** | `1` *(auto-probed)* | Async 2-lane `PP` concurrent serving (`0` = disable; OFF in `reproducible`/`exact`). |
| **`VX_L1_PW`** | `auto` | Multi-GPU L1 Pipeline Wavefront overlap (`0` = serialized stages, `1` = overlapped wavefront). |
| **`VX_TP_LL16`** / **`VX_TP_LL16_F16`** | `1` / `1` | Verified-NVLink/PCIe-P2P LL16 AllReduce (`0` = legacy) and symmetric `6×FP16+seq` LL16 for `R = 1..60` in `default`/`lossless` (`0` = `3×FP32`). |
| **`VX_TP_DIRECT_PUSH`** / **`VX_TP_W2_ACCUM`** | `0` / `auto` | Opt-in zero-`ybuf` `EpDirectPushLL16` (`1` enables) and MoE `W2` direct-accumulate into `[R, H]` `ybuf` (`auto` = `0` at `R == 1`, `1` at `R >= 2`; OFF in strict modes). |
| **`VX_VTQ_LL16_EAGER`** / **`VX_VTQ_LL16_3PEER`** | `1` / `1` | Eager peer-read (`256`-thread) and 3-peer-warp (`288`-thread) NVLink2 `LL16` `SS4` AllReduce on 4-GPU cliques (`H=2048`). |
| **`VX_LL16_RSAG`** / **`VX_LL16_RSAG_CTAS`** | `1` / `128` | Fence-free 2-phase FP16 Reduce-Scatter + AllGather NVLink2 `LL16` `SS4` AllReduce for `R >= 64` in `default` mode. |
| **`VX_TP_HOST_FP16`** | `auto` | Pure-PCIe Host-L3 AllReduce wire precision (`0` = FP32, `1` = FP16 D2H/H2D, `2` = FP16 D2H / FP32 H2D). |
| **`VX_DECODE_DCP`** | `auto` | Topology-adaptive Decode Context Parallelism across fast P2P/NVLink `world ∈ {2,3,4}` at `ctx >= 8192` or uneven `kv_heads % world != 0` (`auto`/`1`/`0`; OFF on `1×`/`HostMailbox`/`PP`/strict). |

- **`LL16` Details**: `VX_VTQ_LL16_3PEER=1` requires `VX_VTQ_LL16_EAGER=1` on verified 4-GPU full-mesh `TP+EP` cliques.
  - `VX_VTQ_LL16_3PEER=0` selects `256`-thread eager `LL16`; `VX_VTQ_LL16_EAGER=0` selects baseline `LL16`.
  - `VX_TP_LL16_F16` always uses exact FP32 under `--mode exact`, `--mode reproducible`, batch-invariant, or `--verify`.
- **`RSAG` Details**: `VX_LL16_RSAG=0` falls back to 3-peer `LL16`; `VX_LL16_RSAG_CTAS` caps active CTAs across `R = 64..512`.
- **`VX_TP_HOST_FP16` Auto Mode**: Resolves to `1` (FP16 wire with F16C FP32 host accumulation) in `default` mode, and `0` (FP32 wire) in `exact`/`reproducible`/batch-invariant/verify modes.

### 4.4 Volta `sm_70` Decode & Prefill Kernels

| Variable | Default | Description |
|---|---|---|
| **`VX_DENSE_Q8S`** | `1` (`sm_70`) | Enables Volta `sm_70` global dense `Q8S` lane-repacked GEMV weights (`0` keeps raw `Q8_0` layout). |
| **`VX_FITQ_SP`** | `1` (`sm_70`) | Enables Volta `sm_70` `FITQ-SP` split-plane zero-SMEM MoE routed-expert kernels (`0` = canonical SMEM). |
| **`VX_VTQ_DIRECT_GU`** / **`VX_VTQ_DIRECT_DN`** | `2` / `2` (`sm_70`) | Direct `VTQ_T2..T5` MoE `gate`/`up` & `down` kernels (`2` = reg LUT, `1` = SMEM LUT, `0` = generic `VTQ`). |
| **`VX_VTQ_FUSED_GU_SWIGLU`** / **`VX_PAGED_SPLITK_FUSED`** | `0` / `0` (`sm_70`) | Opt-in small-`M` fused `VTQ` `Gate+Up+SwiGLU → VtqAct128` epilogue and SM-adaptive Split-K PagedAttn atomic reduction (`0` default keeps faster `sm_70` paths; OFF in `exact`/`reproducible`/`verify`). |
| **`VX_VTQ_PREP_ONCE`** | `1` (`sm_70`) | Single-pass `float4` HiLo activation packing (`vtq_q8_prep_kernel`) for `Q8_0`/`Q8S` `L1X` GEMV (`0` = `prep_x_packed`). |
| **`VX_VTQ_HC_REDUCE`** | `4` (`sm_70`) | Bitmask (`1`/`2`/`4` for `NP = 1, 2, 4`) for fused non-atomic HC workspace reduction + HiLo `t320` packing (`H == 2048`). |
| **`VX_VTQ_HC_MT`** / **`VX_HC_MT_HI`** | `1` / `1` (`sm_70`) | Multi-token `8`-tokens-per-MMA L2-resident TC Hyper-Connection kernel for `R > 16` (`1`-pass `Hi` vs `2`-pass `HiLo`). |
| **`VX_PF_HI_DENSE64`** | `1` (`sm_70`) | Auto-enables 1-pass `pf_gemm_hi` on dense projections (`nrows < 32768`) for `R >= 64` decode windows in `default` (`0` = `HiLo`). |
| **`VX_BUCKETS_POW2`** | `0` | Uses power-of-2 CUDA Graph decode buckets above `R = 16` (`32, 64, 128, 256, 512`) for fast startup capture (`0` = `16`/`32`-step). |
| **`VX_VTQ_LOCAL_SPLIT`** | `3` (`sm_70`) | Bitmask (`1`=`Q8S`, `2`=`Q8_0`, `3`=both, `0`=off) for intra-CTA 4-warp `K`-split Volta TC decode GEMV when `S == 4`. |
| **`VX_VTQ_GDN_STAGE4`** | `1` | Enables 4-row `float4` warp-staged GDN tree recurrence step (`kd = vd = 128`; `0` falls back to 1-row `w8`). |
| **`VX_P15_L1X_Q8`** / **`VX_P15_L1X_Q8_MIN_R`** | `1` (`sm_70`) / `9` | Coalesced `Q8_0` 22-bit Volta TC decode GEMV (`l1x_q8_tc2_kernel`) for `min_r <= R <= 16` in `default` mode. |
| **`VX_FUSED_HEAD_ARGMAX`** | `0` (`sm_70`) | Opt-in fused `lm_head` `m8n8k4` GEMV with per-CTA partial argmax across `R = 1..16` (`0` default avoids `R = 1` overhead; `1` enables). |
| **`VX_P15_RTBF16`** / **`VX_P15_RTBF16_MIN_R`** / **`VX_P15_RTBF16_ALL`** | `1` / `9` / `0` (`sm_70`) | `BF16` 22-bit Volta TC decode GEMV (`router_fp16_hilo_kernel<IS_BF16=true>`) for `min_r <= R <= 16` in `default`. |
| **`VX_CUBLAS_LIB`** | *(auto-detect)* | Explicit path to `libcublas.so.12` for dense prefill GEMM. |

- **`VX_VTQ_DIRECT_*` & `VX_VTQ_PREP_ONCE` Shapes**:
  - Direct `VTQ` covers 128-column / 8-row geometries (`H % 128 == 0`, `n_ff % 8 == 0`, `R = 1..512`, `kMaxCells = 5120`, generic fallback = `VTQ` quadpair).
  - `vtq_q8_prep_kernel` covers `K` in `{512, 1024, 2048}`, `1 <= R <= 16`; `VX_VTQ_HC_REDUCE=4` enables `NP = 4` for `9 <= R <= 16` (`0` disables).
- **`VX_VTQ_HC_MT` / `VX_HC_MT_HI`**: `VX_VTQ_HC_MT=0` falls back to legacy HC; `VX_HC_MT_HI=1` uses 1-pass `Hi`-only FP16 TC in `default` mode (`0` or `exact`/`reproducible` uses 2-pass `HiLo`).
- **`VX_P15_L1X_Q8` & `VX_P15_RTBF16` Gates**:
  - Require `--mode default`, `!sel.verify` (`vx-spec check` / `exact` / `reproducible` bypass automatically), and non-batch-invariant execution.
  - Default decode hits `R = 12` / `R = 16`; larger windows `R >= 17` (`C=4..C=16`) dispatch to HMMA `pf_gemm_hilo` via `VX_DENSE_R_GEMM=1` (`>= 512 MiB` free VRAM).
  - `l1x_q8_tc2_kernel` applies to `128 <= K <= 6144` (multiple of `128`), `M >= 256` (multiple of `32`).
  - `router_fp16_hilo_kernel<IS_BF16=true>` applies to `K == 2048` and `512 <= M0 <= 640` (`M0 % 32 == 0`) to avoid `sh_st` contention (`VX_P15_RTBF16_ALL=1` lifts `M0 >= 512`).
- **`VX_FUSED_HEAD_ARGMAX` Scope**:
  - Eliminates separate HBM2 logits readback in both single-GPU and 4-GPU TP+EP distributed argmax.
  - Auto-bypassed in `exact`/`lossless`/`reproducible`/`verify`, with active `--lang-guard`/`--ban-mask`, padded vocab masking, or LoRA on `lm_head`.

### 4.5 Speculative Decoding, DFlash2, DMTP & Suffix Drafting

| Variable | Default | Description |
|---|---|---|
| **`VX_DRAFTER`** / **`VX_POPULARITY`** | *(auto)* / *(auto)* | Override paths to `.vxd` / `@embedded` MTP drafter or expert popularity profile. |
| **`VX_POP_AUTOCACHE`** / **`VX_ASSETS_DIR`** | `1` / *(auto)* | Toggle auto-persisted popularity disk cache (`0` disables) or specify relocated `assets/` directory. |
| **`VX_GRAMMAR_JUMP`** | `1` | Lossless multi-token DFA grammar/tool-call jump-forward across DFlash2, DMTP, and `--no-drafter` (`0` = disable). |
| **`VX_SUFFIX_DRAFT`** / **`VX_SUFFIX_CROSS_REQ`** | `1` / `1` | Lossless Suffix Decoding 2.0 continuation drafting and 256K O(1) cross-request shared suffix pool (`0` = off/isolate). |
| **`VX_DFLASH2_MODEL`** / **`VX_DFLASH2_VOCAB`** | *(unset)* | Auxiliary DFlash2/DMTP model directory and compact 64K–128K vocab file (prefers colocated 64K vocab before bundled `128K` `assets/`). |
| **`VX_DFLASH2_DEVICE`** / **`VX_DFLASH2_DEVICE2`** | *(unset)* | Primary V100 device index (or multi-replica pool) for `4+1`/`4+0`/`2×[2+1]` and optional secondary device for `4+2` lookahead. |
| **`VX_DFLASH2_BLOCK`** | `16` *(or `config.json`)* | Overrides `DFlash2`/`DMTP` draft block size `B` in `[2, 16]` (`16` default for `DFlash2`, `8` for legacy unannotated `DMTP`). |
| **`VX_ADAPTIVE_DRAFT_K`** / **`VX_BATCH_COHORT_K`** | `1` / `1` | Adaptive per-slot `DFlash2` draft window `K ∈ {3/(4), 7, 15}` and heterogeneous micro-cohort batch partitioning (`0` = fixed/uniform; OFF in strict/pinned modes). |
| **`VX_DFLASH2_SOLO_LOOKAHEAD`** | `auto` | Speculative `worker0` bonus-token lookahead (`auto`: ON when `VX_DFLASH2_DEVICE2` active & `slots == 1`; `1`/`0`). |
| **`VX_DFLASH2_WORKER_CPU`** / **`VX_DFLASH2_WORKER2_CPU`** | *(auto-NUMA)* | Physical CPU core IDs pinning `DFlash2`/`DMTP` `worker0` / `worker2` threads (auto-binds to draft GPU's local NUMA node). |
| **`VX_DFLASH2_S4_PREFILL`** | `1` | Captures 5-layer DFlash2/DMTP taps (`L5/15/25/35/45` Flash-Next; `L20/24/28/32/36` Qwen4-35B-A3B) inside S4 prefill. |
| **`VX_DFLASH2_TAP_MODE`** / **`VX_DFLASH2_TAP_LAYERS`** | *(auto)* | Override tap extraction mode (`attn_mix`/`mixed`/`1` vs `hc4_mean`/`hc4`/`0`) and 5 ascending 0-based target layer indices. |
| **`VX_DFLASH2_ZFULL`** | `0` | Opt-in exact compact-vocab (64K–128K) partition logsumexp normalization in top-k (`0` keeps fast top-16 normalization). |
| **`VX_DFLASH2_Q8`** / **`VX_DFLASH2_Q4`** | `1` / `auto` | Runtime `Q8_0` and `Q4_1` quantization modes for `DFlash2`/`DMTP` drafter weights (`0`..`5`). |
| **`VX_DFLASH2_HOST_EMB`** / **`VX_DFLASH2_HOST_CB`** | `auto` / `auto` | Keep `token_embd` and selector codebooks in pinned host RAM to save ~`720 MB` VRAM (`0` = VRAM, `1` = host). |
| **`VX_DFLASH2_OFFLOAD_ADAPT`** / **`VX_DMTP_BUCKET_COST`** | `1` / *(auto)* | Offload-aware `DmtpBucketEwma` verify scaling when VRAM residency `< 0.99` (`0` off) and manual bucket priors (`ms`). |
| **`VX_DFLASH2_PRE_SUFFIX`** | `1` | Pre-`DFlash2` lossless Suffix Decoding 2.0 bypass (`0` = off, `1` = intra-request, `2` = intra + cross-request pool). |
| **`VX_DMTP_BATCH_MIN_CAP`** | `4` (`3` Qwen4) | Per-request draft budget below which multi-slot DMTP falls back to Native MTP with zero overhead. |
| **`VX_DMTP_MIN_T1_P`** / **`VX_DMTP_MIN_T1_P_RELAX`** | `0.55` (`0.45` Qwen4) / `0.40` | Native MTP `T1` confidence threshold below which DMTP defers to sequential MTP passes. |
| **`VX_DMTP_TREE`** | `1` | Free-slot Top-2 sibling branching inside unused verify-bucket slots (`0` = off, `1` = all modes, `2` = strict only). |
| **`VX_DMTP_EWMA`** | `1` | Online spike-winsorized verify-bucket latency EWMA tracker for `R = 2/3/4/8/12/16` (`0` = static cost priors). |
| **`VX_DMTP_D2D`** | `1` | Direct HBM2 device-to-device tap staging for `4+0` co-resident DMTP (`0` forces pinned host staging). |

- **`DFlash2` Auto-Discovery & Tap Presets**:
  - When `VX_DFLASH2_VOCAB` is unset, prefers colocated 64K vocabs (`vocab64k_en.txt` / `qwen4_ko_vocab64k_ids.txt` / `vocab64k_ids.txt` / `vocab_ids.txt` in `draft_dir` or `model_dir`) before bundled `128K` `qwen4_enko_vocab128k_ids.txt` / `qwen38fn_enko_vocab128k_ids.txt` in `assets/` or the install prefix.
  - `VX_DFLASH2_TAP_MODE` defaults from drafter `config.json`, or `attn_mix` for `H=2048` Qwen4 and `hc4_mean`/`wide_res_readout` for `H=2560` Flash-Next and `H=3072` Mistral 5.
  - `VX_DFLASH2_TAP_LAYERS` takes 5 comma-separated, strictly ascending 0-based body layer indices in `[0, n_layer)` (trailing `nextn` indices are rejected):
    - Presets: `20,24,28,32,36` (Qwen4 `attn_mix`), `5,15,25,35,45` (Flash-Next `hc4_mean`), `4,12,20,28,36` (Mistral 5 `H=3072`).
- **`DFlash2` Low-VRAM & DMTP Thresholds**:
  - `VX_DFLASH2_Q4=auto` enables `Q4=2` on squeezed single-GPU offload cards when `VX_DFLASH2_Q8!=0` (`0` = off, `1` = head, `2` = all, `3` = head+mlp, `4` = mlp, `5` = mlp+attn+fc).
  - `VX_DFLASH2_HOST_EMB` / `VX_DFLASH2_HOST_CB` `auto` enables when model+overhead exceeds card VRAM.
  - `VX_DFLASH2_OFFLOAD_ADAPT` is always bypassed on All-VRAM; `VX_DMTP_BUCKET_COST` takes comma-separated priors for `R=2,3,4,8,12,16` (ms).
  - `VX_DMTP_BATCH_MIN_CAP` defaults to `4` for Flash-Next (`N >= 4`) and `3` for Qwen4 (`H=2048`) so `N = 4` enters batched `DMTP-v4` / `DMTP-v3` at `R = 16`.

### 4.6 Host CPU Offload, S3 Cache, Serving & Diagnostics

| Variable | Default | Description |
|---|---|---|
| **`VX_CPU_ISA`** | `auto` (`avx2`) | Host CPU expert kernel ISA (`avx2`, `scalar`, or opt-in `avxvnni`, `avx512vnni`, `avx512`). |
| **`VX_FITQ_CPU_I8`** | `0` | Opt-in AVX2 INT8 (`VPSIGNB`+`VPMADDUBSW`+`VPMADDWD`) CPU lane for `FITQ`/`VTQ` offload (`0` = exact FP32). |
| **`VX_S3`** / **`VX_S3_CROSS_NUMA`** | *(empty)* / `0` | Offloading track options and NUMA worker locality (`0` = primary local NUMA node). |
| **`VX_S3_EVICT`** / **`VX_S3_LRFU_LAMBDA`** | `s3fifo` / `0.02` | S3 VRAM L1 expert cache eviction policy (`s3fifo`, `lrfu`, `lfu`, `clock`) and LRFU decay constant. |
| **`VX_S3_PF_REUSE`** / **`VX_S3_AUTO_GROW`** / **`VX_S3_SLOT_LEND`** | `1` / `1` / `1` | S4 prefill cache reuse (`warm_from_prefill`), post-capture `grow=64` expansion, and idle slot/KV-tail VRAM lending (`0` off). |
| **`VX_PREFILL_INTERLEAVE`** / **`VX_ASYNC_OVERLAP`** | `1` / `1` | Interleaves prefill chunks with active decode, and overlaps CPU detok & HTTP/SSE delivery (`VX_ASYNC_OVERLAP` OFF in `reproducible`). |
| **`VX_STARTUP_TRIAL`** / **`VX_ONLINE_REPLAN`** | `auto` / `1` | Cached startup micro-trials and `20%` EWMA drift replanning (OFF in `reproducible`/`exact`). |
| **`VX_FAST_LOAD`** / **`VX_MMAP_PREFETCH`** | `1` | Parallel NUMA shard prefetching and weight upload (`0` = disable). |
| **`VX_PROBE_CACHE_DIR`** | `~/.cache/voltaxceed` | Directory storing hardware probe and autotune caches. |
| **`VX_SIM_VRAM_GB`** / **`VX_SIM_LINK_GBS`** | *(unset)* | Simulated per-card VRAM or PCIe link speed overrides for planner testing. |

- **`VX_FITQ_CPU_I8` Details**:
  - Covers `FITQ` (`58..63`) and `VTQ` (`64..69`, canonical and Quadpair) MoE offload models in `--mode default`.
  - Default `0` (exact FP32 activations) measured faster and higher-`E[τ]` on non-VNNI AVX2 offload.
  - Auto-disabled in `exact`/`lossless`/`reproducible`, with `cpu_act=f32`, or via `--disable cpu-act-q8`.

### 4.7 Mistral 5 (`mistral5`) Topology, Kernel, S3 Offload & RemoteAux

| Variable | Default | Description |
|---|---|---|
| **`VX_M5_EP_AUX`** / **`VX_M5_EP_AUX_EXPS`** | `auto` / `auto` (`112`/`192`) | Asymmetric `TP(N)-NVLink + EP(N+K)-Asym` hybrid enable (`1`/`0`/`auto`) and total PCIe auxiliary routed-expert count. |
| **`VX_M5_PP_HYBRID`** | `0` | Opt-in legacy `1+(W-1)` PP-Hybrid topology (`VX_M5_PP_HYBRID=1` when `K=1`). |
| **`VX_M5_P2P`** / **`VX_M5_LL128`** | `auto` / `1` | PCIe P2P override (`auto` disables unsafe P2P on strict-IOMMU Linux; `0`/`1`) and 4-GPU NVLink2 `LL128_BF16` (`0` = `LL8_BF16`). |
| **`VX_M5_GRAPH`** / **`VX_M5_FUSED_MTP`** / **`VX_M5_ROUTER_F32`** | `1` / `1` / `0` | CUDA Graph capture (`0` off; OFF in `exact`), 1-Graph GPU-fused MTP draft+verify (`0` off), and FP32 router opt-out (`1` = FP32). |
| **`VX_M5_CPU_MOE`** / **`VX_M5_CPU_THREADS`** | `1` / `auto` | Mistral 5 S3 AVX2+FMA CPU MoE executor (`0` disables) and physical-core thread count (`auto` spans sockets up to `64`). |
| **`VX_M5_DYN_CACHE`** / **`VX_M5_PREFILL_CPU_PCT`** / **`VX_M5_THP`** | `1` / `auto` / `0` | Background async LFU/LRU VRAM cache (`0`/OFF in `exact`/`reproducible`), hybrid prefill CPU cap (`0..100`), and `MADV_HUGEPAGE`. |
| **`VX_M5_REMOTE_AUX`** / **`VX_M5_REMOTE_AUX_FP32`** | *(unset)* / `0` | Remote `vx m5-aux-worker` endpoint (`host:port`, overridden by `--remote-aux`; `none`/`off`/`0` off) and FP32 wire override. |
| **`VX_M5_REMOTE_AUX_TIMEOUT_MS`** / **`VX_M5_REMOTE_AUX_SPIN_MS`** | `60000` / `25` | Per-RPC socket timeout in ms (`1..3600000`) and client I/O busy-spin window before CV sleep (`0..500` ms). |
| **`VX_M5_RDMA`** / **`VX_M5_PROFILE`** | `1` / `0` | Zero-copy Linux RoCEv2 `ibverbs` RDMA upgrade (`0` forces TCP) and deferred per-step microsecond per-phase profiler (`1` enables). |
| **`VX_M5_VTQ_CUBLAS_MIN_NC`** / **`VX_M5_SEG_GRAPHS`** / **`VX_M5_RA_BALANCE`** | `48` / `1` / `1` | Minimum active cells per expert for ragged row-major `VTQ` cuBLAS prefill (`0` disables), per-layer segmented decode CUDA Graphs (`R < 16`), and NVLink-first RemoteAux VRAM rebalancing (`0` disables). |
| **`VX_M5_PP_PEER`** / **`VX_M5_PP`** / **`VX_M5_PP_MB`** | *(unset)* / `0` / `512` | Remote `vx m5-pp-worker` endpoint (`host:port`, overridden by `--pp-peer`), multi-stage Hybrid `TP × PP` toggle (`1` = hybrid, `pure` = 1-GPU/stage `PP-N`, `0` = off), and prefill micro-batch size (`64..2048`; default `512`). |
| **`VX_M5_PP_STAGES`** / **`VX_M5_PP_REMOTE_STAGES`** / **`VX_M5_PP_CUTS`** / **`VX_M5_PP_FP32`** | *(auto)* / *(auto)* / *(DP)* / `0` | Explicit local/remote GPU stage groupings (e.g. `0,5\|1,2,3,4` and `0,1\|2`), explicit ascending layer cuts (e.g. `10,30,42`), and FP32 inter-stage/RoCEv2 activation wire override (`0` = overflow-guarded FP16 in default mode). |

- **`VX_M5_EP_AUX` Hybrid Behavior**:
  - On verified `K× PCIe + N× NVLink` cliques (`5×` `4+1` -> `112` aux experts, `6×` `4+2` -> `192` aux experts for `512E`), `auto` enables when 100% resident trunk experts fit.
  - Transparently falls back to standard `TP+EP` S3 offload on VRAM/capacity shortfall.
  - Auto-rebalances for tighter or heterogeneous VRAM; explicit counts outside `[K, E-N]` are clamped with a stderr note.
- **`VX_M5_PREFILL_CPU_PCT` & `VX_M5_THP`**: `auto` scales by topology & CPU cores (`74%` on `1×` / `60%` on `2×+` at `60` cores); `VX_M5_THP=0` default avoids Linux hugepage compaction stalls.
- **`VX_M5_REMOTE_AUX` Wire, RDMA & Profiling**:
  - `VX_M5_REMOTE_AUX_FP32=0` uses FP16 wire in `default` mode and always FP32 in `exact`/`reproducible`.
  - Initial `ASSIGN` allows `>= 1800000` ms for cold-cache multi-shard loads.
  - `VX_M5_RDMA=1` dynamically loads `libibverbs.so.1` with automatic TCP fallback; optional `VX_M5_RDMA_DEV` / `VX_M5_RDMA_GID_IDX` override NIC/GID.
  - `VX_M5_PROFILE=1` records per-phase timings (`Mixer`, `Dense`, `NVLink_AR`, `LocalMoE`, `PCIeAux`, `RemoteAux_Send`, `RemoteAux_Wait`, `RemoteAux_Worker`, `MTP_Draft`, `HostSync`) with zero mid-layer syncs (disables trunk CUDA Graph while keeping `sc_lookahead`, `ep_aux`, and MTP graphs active).

> **Note on Internal `VX_*` Knobs**: The variables listed above form the supported public configuration surface.
>
> Undocumented `VX_*` diagnostic, ablation, and micro-benchmark variables in the source tree are internal development knobs subject to change or removal without notice.
