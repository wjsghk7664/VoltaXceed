# Build Instructions, CLI Reference & Environment Variables

---

## 1. Build Instructions (Linux `x86_64` · Ampere `sm_80` + `sm_86` · CUDA 12.9 / 13.x)

### Prerequisites

- **CMake**: `>= 3.24` (`Ninja` recommended: `-G Ninja`).
- **CUDA Toolkit**: **CUDA 12.9** or **CUDA 13.x** (static `cudart`, zero compile-time cuBLAS/cuDNN/CUTLASS link dependencies; optional runtime `dlopen` of `libcublas` via `VX_CUBLAS_LIB`).
- **C++20 Host Compiler**: `GCC >= 13` (`GCC 13–14` for CUDA 12.9; `GCC 13–15+` for CUDA 13.2+) or `Clang >= 17`.

### Default AmpereXceed `sm_80 + sm_86` Release Build

`cmake/fork_default.cmake` sets `CX_ARCH_PACK=ampere` and `CX_CUDA_ARCH="80-real;86-real"`.

This produces native SASS for A100 (40/80 GB), Fully-Unlocked CMP 170HX (64/80 GB), and Consumer/Workstation RTX 30-Series / A40 / A6000:

```bash
cmake -S . -B build-ampere -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build-ampere -j
# Optional install (<prefix>/bin and <prefix>/share/amperexceed)
cmake --install build-ampere --prefix /opt/amperexceed
```

### GA100-Only Cloud Build (`sm_80` Only)

```bash
cmake -S . -B build-sm80 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_CUDA_ARCH=80-real -DVX_WERROR=ON
cmake --build build-sm80 -j
```

### Host-Only Build Without CUDA (`-DVX_CUDA=OFF`)

```bash
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
./build-host/vx sim
```

### Official Docker Image (Ubuntu 22.04 `glibc <= 2.35`, `sm_80 + sm_86`) & Windows Release Packager

```bash
# Build portable AmpereXceed Docker image (default CUDA 12.9.1 + Ubuntu 22.04 + GCC 13)
docker build -t amperexceed:v0.7.0 .
docker run --gpus all -p 8080:8080 -v /path/to/models:/models amperexceed:v0.7.0 \
  serve /models/model.gguf --host 0.0.0.0 --port 8080 --api-key "$VX_API_KEY"
```

```powershell
# Package Windows x64 Ampere release zip + SHA256SUMS.txt (MSVC 2022 + Ninja + CUDA)
.\scripts\package_windows_release.ps1 -Tag v0.7.0 -Arch "86-real" -BuildDir D:\build-sm86
```

---

## 2. CLI Command Reference

| Command | Purpose |
|---|---|
| **`vx probe`** | Probes GPUs, VRAM, NUMA/CPU topology, host RAM, PCIe/HBM BW, and P2P/NVLink links. |
| **`vx plan`** | Computes 3-tier memory ledger (`V`/`VR`/`VRS`), expert residency, hit rate, and notice. |
| **`vx sim`** | Runs the deterministic planner & budget invariant suite (`CUDA` and `-DVX_CUDA=OFF`). |
| **`vx chat`** | Interactive terminal chat directly on GPU(s) or attached to a running `vx serve` daemon. |
| **`vx serve`** | Starts the OpenAI, Anthropic, and Ollama-compatible HTTP/SSE server. |
| **`vx bench`** | Runs multi-request serving benchmarks (`--no-relax` lossless; `--backend mock` GPU-free). |
| **`vx run`** | Low-level token-ID runner (`.tok` files), reference KL (`--kl-ref`), and invariance check. |
| **`vx gpu-kcheck`** | Verifies GPU dequant, KV modes, GDN, router sync, and model-family kernel parity. |
| **`vx stage-plan`** / **`vx stage-trial`** | Inspects or benchmarks multi-GPU pipeline layer-split candidates. |
| **`vx inspect`** | Validates GGUF shard layout, tensor bindings, layer pattern, bytes, or `mmproj` ViT. |
| **`vx ctl`** | Controls a running `vx serve` daemon (`status`, `sleep`, `wake`, `cancel`, `swap`, `lora`). |
| **`vx pull`** | Downloads curated HF presets (`--list` auto-recommends for VRAM) or `owner/repo` w/ SHA-256. |
| **`vx arch-matrix`** | Prints the Architecture × Model support matrix (`--live` probes GPUs; `--json -` JSON). |
| **`vx env`** | Lists supported public `VX_*` env vars, defaults, categories, and values (redacts API key). |
| **`vx fetch-mtp`** | Downloads the 31 BF16 MTP drafter tensors (`~5.21 GB`, SHA-256) for `vx-spec convert`. |

### Command Examples

```bash
# Hardware probe, memory planning & deterministic invariant checks
./build/vx probe [--remeasure] [--no-mem] [--no-link] [--json probe.json]
./build/vx plan <model.gguf> [--ctx 8192] [--slots 8] [--kv f16|k32|f32|i8|q4] [--notice]
./build/vx plan <model.gguf> --cards 64 --ram 64 --ctx 8192
./build/vx sim

# Interactive chat (local GPU or attached to running daemon)
./build/vx chat <model.gguf> [--mmproj mmproj-F16.gguf] [--vision-max-tokens 1024] \
  [--image photo.png] [--drafter mtp.vxd|@embedded] [--stages auto] \
  [--lang-guard auto] [--no-relax] [--max-tokens 1024] [--no-think]
./build/vx chat --url http://127.0.0.1:8080/v1 [--image photo.png]

# HTTP server & live daemon control
./build/vx serve <model.gguf> [--mmproj mmproj-F16.gguf] [--vision-max-tokens 1024] \
  [--drafter mtp.vxd|@embedded] [--lang-guard auto] [--ko-en-penalty on] \
  [--host 127.0.0.1] [--port 8080] [--api-key SECRET] [--stages auto] [--ctx 8192]
./build/vx ctl swap new_model.gguf [--kv k16v8] [--url http://127.0.0.1:8080]

# Benchmarks, token-ID runner, kernel checks & inspection
./build/vx bench <model.gguf> [--drafter mtp.vxd|@embedded] --set prompts.json \
  [--n 1,2,4,8] [--max-tokens 128] [--no-relax]
./build/vx run <model.gguf> --prompts p1.tok [--gen 64] [--bench 128] [--check-invariance]
./build/vx gpu-kcheck [--synthetic | <model.gguf>] [--device 0] [--rows 64] [--timing]
./build/vx stage-plan <model.gguf> (--cards 0,1 | --what-if 16x8,32x8)
./build/vx inspect <model.gguf|mmproj.gguf> [--json inspect.json]

# Curated downloads, arch matrix, env dump & MTP tensor fetch
./build/vx pull --list
./build/vx pull qwen4-4.2bpw --dir ./models/qwen4
./build/vx arch-matrix [--live] [--json -]
./build/vx env [--json -]
./build/vx fetch-mtp ./mtp_raw [--yes] [--conns 4]
```

### Command Details & Endpoint Coverage

- **`vx chat`**: Supports `--mmproj`, `--vision-max-tokens`, `--image`, and interactive `/image <path>`.
- **`vx serve` HTTP Endpoints**:
  - **OpenAI**: `/v1/chat/completions` (incl. `image_url`, streaming `tool_calls`, `logprobs`/`top_logprobs`), `/v1/completions` (incl. `echo` & `logprobs`).
  - **Anthropic**: `/v1/messages` & `/v1/messages/count_tokens` (incl. SSE, `thinking`, `tool_use`/`tool_result`, Vision).
  - **Ollama & Ops**: `/api/chat` & `/api/generate` (incl. `images`), `/api/ps`, `/api/show`, `/metrics`, `/health`, `/v1/status`.
- **`vx run`**: Reads ASCII comma-separated `.tok` files; supports reference KL evaluation (`--kl-ref`) and batch-invariance checks.
- **`vx ctl`**: Subcommands include `status`, `sleep`, `wake`, `cancel <id>`, `swap <model.gguf>`, and `lora [NAME SCALE]`.
- **`vx gpu-kcheck`**:
  - Tests dequantization, all 7 KV modes (`f16`, `k32`, `f32`, `k16v8`, `i8`, `k8v4`, `q4` + QJL), GDN, router sync, and GEMV/MoE accuracy across all 38 `qwen4exp` formats.
  - Verifies native Ampere Mistral 5 (`FITQ-128`, WY `m16n8k16` GDP, `Q8_0` LM-head, `BF16` cuBLAS, DSA top-k).
  - Verifies native Ampere **Gemma 4 26B-A4B MoE + DFlash (`B=8/16`)** (SWA/Global `K==V` p-RoPE, offload, snapshot parity).
- **`vx pull`**:
  - `--list` auto-annotates VRAM-matched presets (`qwen4-4.2bpw`, `qwen4-dflash2-b16`, `qwen4-dmtp-b16`, `flash-4.2bpw`, `flash-dflash2`, `flash-dmtp-b16`, `gemma4-26b-dflash`).
  - Also supports arbitrary `owner/repo` repositories with resumable SHA-256 verification.
- **`vx arch-matrix`**: `--live` probes local GPUs to show each card's independent `RankRoute` and pairwise `PeerLinkKind`; `--json -` emits JSON.
- **`vx env`**: Redacts `VX_API_KEY` automatically.

### HTTP Loopback Security (`403` / `415`)

When bound to `127.0.0.1` without `--api-key`, `vx serve` blocks DNS rebinding and CSRF by rejecting:

- Non-loopback `Host` headers (`403`)
- Cross-origin browser `Origin` headers (`403`)
- Non-JSON `POST` `Content-Type` headers (`415`)

Behind Docker UIs (e.g., Open WebUI) or reverse proxies, pass `--api-key <secret>` (or `VX_API_KEY`). For browser apps, also set `--cors-allow-origin <origin>`.

---

## 3. Key CLI Flags

### Multi-GPU & Memory Placement

- **`--stages auto`** (and `--stages 0,1,...`, `--split auto|B1,B2,...|CUTS@G0+G1+...`):
  - Multi-GPU topology flags: `--parallel` / `--gpu-mode auto|pp|split|tp_ep|hybrid|peer`, `--gpu-share 70:30`, `--stage-link auto|p2p|host`, `--replicas auto|N`.
  - Plans single-GPU offloading, full-VRAM Symmetric or Asymmetric `TP+EP` (NVLink or Pure-PCIe Host-L3), or Primary + Peer Expert Tier (`peer`).
  - Also plans `Dual TP+EP` / `Auto-Hybrid` chains, headroom-aware heterogeneous `PP` (`split`), or DP replicas.
- **`--kv f16|k32|f32|k16v8|i8|k8v4|q4|auto`** (runtime KV cache precision):
  - **Defaults**: `f16` default in surplus/reproducible runs; `f32` enforced in `--mode exact`.
  - **Explicit opt-in modes (require `--mode default`)**:
    - `--kv k16v8` (asymmetric FP16 K + Int8 V, `-23%` KV): requires `--opt-in kv_k16v8`.
    - `--kv i8`: requires `--opt-in kv_int8`.
    - `--kv k8v4` (asymmetric Int8 K + NVFP4 V, `-57%` KV): requires `--opt-in kv_k8v4`.
    - `--kv q4` (NVFP4 + 256-pt Hadamard + TurboQuant 1-bit QJL): requires `--opt-in kv_q4`.
  - **Dynamic step-down**:
    - When unset/`auto` in non-reproducible `--mode default`, `VX_AUTO_VRAM_PLAN=1` may step down `f16 -> i8 -> q4` under VRAM pressure.
    - Applies identically across `vx plan`, `vx plan --notice`, `vx serve`, and `vx bench`.
  - **Opt-out scopes**:
    - Pin `--kv f16` to lock KV precision only.
    - Pass `--disable kv_int8,kv_q4,dense_rq,head_rq` or `--disable all` to block automatic lossy KV and weight requantization.
    - Set `VX_AUTO_VRAM_PLAN=0` to disable all dynamic planner rungs.
- **`--prefix-cache-dir <dir>`**, **`--prefix-cache-ram <MB>`**, **`--prefix-cache-max-gb <GB>`**:
  - Enables `HiCache` L2 Host RAM demotion (auto default when Radix cache is enabled; `0` disables).
  - Enables L3 NVMe persistent prefix cache (`*.vxp`, default max `16 GB` with LRU eviction and startup index warming across cold restarts).
- **`--expert-ram-gb <GB>`** & **`--expert-vram-gb <GB>`**: Caps pinned host RAM pool or GPU VRAM expert cache (`-1` = auto).
- **`--max-context <tokens>`** (or `--ctx <tokens>`): Per-slot max context (`VX_AUTO_MAX_CONTEXT=1` clamps automatically to VRAM).
- **`--track-opt s3:...`**: Offloading policy options (e.g., `s3:auto_policy=2;cpus=0-7;policy=waterfill`).

### Serving, Adapters & Security

- **`--lora <adapter.gguf>[:scale]`**: Loads one or more standard GGUF LoRA adapters (repeatable or comma-separated; dynamically scalable via `GET/POST /v1/lora` or `vx ctl lora`).
- **`--no-async-overlap`**: Disables the single-GPU async CPU detokenize/SSE delivery overlap worker (`VX_ASYNC_OVERLAP=0`).
- **`--api-key <key>`** & **`--cors-allow-origin <origin>`**: Bearer/API-key auth and CORS origin allowlist.
- **`--enable-swap`** & **`--swap-dir <dir>`**:
  - Controls `POST /v1/models/swap` live model hot-swap (enabled by default on loopback).
  - Opt-in on non-loopback binds via `--enable-swap` or `--swap-dir`, which confines swap model/drafter/LoRA paths under `<dir>`.

### Precision Presets & Sampling Defaults

- **Precision Controls** (see [PRECISION_MODES.md](PRECISION_MODES.md)):
  - `--mode exact|lossless|reproducible|default|fast` (`VX_MODE`), `--no-relax`, `--relax R`, `--route-tau F`.
  - `--pf-far-topk N`, `--pf-far-near N`, `--pf-lastdead 0|1`, `--disable <name>`, `--opt-in <feature>`.
- **Server-Level Sampling Defaults** (for `vx serve` / `vx chat` when HTTP requests omit them; 100% overridable per request or CLI):
  - **Core**: `--temperature T` (`0.7`), `--top-p P` (`0.95`), `--top-k K` (`20`), `--min-p M` (`0.05`).
  - **Statistical Tail**: `--top-nsigma N` (`0`, pre-temperature `max_z - n·σ` statistical tail cutoff).
  - **Anti-Cliché (XTC)**: `--xtc-probability P` (`0`), `--xtc-threshold T` (`0.1`, exact closed-form marginal for lossless speculative sampling).
  - **Repetition**: `--repeat-penalty R` (`1.0`), `--dry-multiplier M` (`0.0`, curbs phrase loops without breaking Korean particles).

### Language Guard & Korean Soft English Penalty

- **`--lang-guard off|auto|force|auto-en|force-en|auto-latin|force-latin|auto-ko-only|force-ko-only`**, **`--lang-profile ko-en|en|latin|ko`**, & **`--ban-mask <file>`**:
  - Prompt-aware script guard applied consistently across target and speculative drafter heads.
  - **`ko-en` (default)**: Keeps Korean + English/Latin + code/math/emoji; bans CJK/Kana/Cyrillic/Arabic/Thai/Indic/Hebrew/Vietnamese.
  - **`en`**: Keeps strict English/ASCII/code/math; bans Hangul and accented Latin.
  - **`latin`**: Keeps European Latin + English.
  - **`ko`**: Keeps pure Korean Hangul + digits/punct/emoji; ignores `<|im_start|>` role headers in `auto` mode.
  - **Edge handling**: Pasted CJK fullwidth punctuation stays banned in output without disarming `auto`; `auto` passes JSON/GBNF structured requests through untouched.
  - **EN 64K draft vocab**: Selecting `en`/`latin` (or placing `vocab64k_en.txt` in a drafter dir) auto-prefers `assets/qwen4_en_vocab64k_ids.txt` / `assets/qwen38fn_en_vocab64k_ids.txt`.
- **`--ko-en-penalty off|on|<0..10>|force[:<val>]`** (default `off`, `VX_KO_EN_PENALTY`, per-request `"vx_ko_en_penalty"`):
  - Opt-in soft logit penalty (`1.5` default) on generic lowercase/Title-case Latin prose words across target, Native MTP, and DFlash2/DMTP heads.
  - Applied **strictly to Korean conversation turns** (auto-disabled on English/non-Korean turns, coding/JSON/translation prompts, tool calls, and grammar requests).
  - Preserves ALL-CAPS acronyms, camelCase brands, and SI units.

---

## 4. Public Environment Variables

### 4.1 Precision, Relaxation & Language Guards

| Variable | Default | Description |
|---|---|---|
| **`VX_MODE`** | `default` | Runtime precision preset (`default\|exact\|lossless\|reproducible\|fast`) if `--mode` omitted. |
| **`VX_DEFAULT_RELAX`** | `0` | Greedy relaxed acceptance (`R=0.30, prose=0.10`) in `default` (`0`=strict; auto in `fast`). |
| **`VX_ADAPTIVE_RELAX`** | `1` | Per-request adaptive relax (auto-bypass on hit, backoff on drift, 8-window; `0`=static `R`). |
| **`VX_ROUTE_TAU`** | `0` | Dynamic MoE gate threshold `w_k < tau * sum(w)` (`0`=off; top-1 kept; off in strict modes). |
| **`VX_PF_FAR_TOPK`** | *(auto)* | Far-context prefill MoE top-k (`0` disables far pruning). |
| **`VX_PF_FAR_KEEP`** | *(auto)* | Protected near-tail token count during far-context prefill (`4096`). |
| **`VX_PF_LASTDEAD`** | `1` | Terminal-layer unused-row skip (`1`=default in `default`/`fast`; `0`=off; off in strict modes). |
| **`VX_LANG_GUARD`** | `off` | Env alias for `--lang-guard` (`off\|auto\|force\|auto-en\|force-en\|auto-latin\|...`). |
| **`VX_LANG_PROFILE`** | `ko-en` | Env alias for `--lang-profile ko-en\|en\|latin\|ko` (`en`/`latin` prefers EN 64K draft vocab). |
| **`VX_BAN_MASK`** | *(unset)* | Env alias for `--ban-mask <file>`. |
| **`VX_KO_EN_PENALTY`** | `off` | Env alias for `--ko-en-penalty off\|on\|<0..10>\|force[:<val>]` (default `1.5` when `on`). |
| **`VX_ALLOW_CROSS_ARCH_EXACT`** | `0` | **Unverified**: allows `--mode exact` on architectures without dedicated KL certification. |

- **Exact guard values**:
  - `VX_LANG_GUARD` accepts `off|auto|force|auto-en|force-en|auto-latin|force-latin|auto-ko-only|force-ko-only`.
  - `en`/`latin` prefers `vocab64k_en.txt` / `*_en_vocab64k_ids.txt`.
- **Relax & strict-mode overrides**:
  - `VX_DEFAULT_RELAX` is auto-enabled in `--mode fast` (overridable via `--no-relax` or `VX_DEFAULT_RELAX=0`).
  - Strict modes (`exact`/`lossless`/`reproducible`) reject `VX_ROUTE_TAU` and force `VX_PF_LASTDEAD=0`.

### 4.2 Speculative Decoding (`Grammar Jump`, `Suffix 2.0`, `DFlash2` / `DMTP`)

| Variable | Default | Description |
|---|---|---|
| **`VX_GRAMMAR_JUMP`** | `1` | Lossless O(1) DFA Grammar/Tool-Call Jump-Forward (`Default`/`Fast`; `0`=off). |
| **`VX_SUFFIX_DRAFT`** | `1` | Lossless Suffix Decoding 2.0 history continuation drafting (`0`=off). |
| **`VX_SUFFIX_CROSS_REQ`** | `1` | 256K hashed cross-request `SharedSuffixPool` (`0`=per-request; off on `--no-reuse`). |
| **`VX_DRAFTER`** | *(auto-detect)* | Override path to `.vxd` / `@embedded` MTP drafter. |
| **`VX_POPULARITY`** | *(auto-detect)* | Override path to expert popularity profile. |
| **`VX_ASSETS_DIR`** | *(auto-detect)* | Override path to relocated `assets/` directory. |
| **`VX_DFLASH2_MODEL`** | *(unset)* | Optional DFlash2/DMTP model directory (Linux & Windows; Aux GPU or Same-GPU Zero-Copy). |
| **`VX_DFLASH2_VOCAB`** | *(unset)* | Optional 64K–128K draft vocabulary file override. |
| **`VX_DFLASH2_DEVICE`** / **`VX_DFLASH2_DEVICE2`** | *(unset)* | Primary and optional secondary GPU device index for DFlash2/DMTP. |
| **`VX_DFLASH2_Q4`** / **`VX_DFLASH2_Q8`** | `auto` / `1` | Runtime weight quant (`Q4`: `0..5`, `auto`=2 on squeeze; `Q8`: `1`=on, `0`=BF16). |
| **`VX_DFLASH2_HOST_EMB`** / **`VX_DFLASH2_HOST_CB`** | `auto` / `auto` | Zero-copy mapped host `token_embd` & selector codebooks (`auto`=1 on squeeze; `0`=VRAM). |
| **`VX_DFLASH2_BLOCK`** | `auto` | Draft block horizon cap (`<= checkpoint block_size`, e.g., `8` or `16`). |
| **`VX_DFLASH2_HYBRID_MTP`** | `auto` | Hybrid Native-MTP + DFlash2 handoff policy (`auto\|0\|1`). |
| **`VX_DFLASH2_WORKER`** / **`VX_DFLASH2_ASYNC`** | `1` / `1` | Dedicated async worker thread and overlapped aux-GPU context ingestion. |
| **`VX_DFLASH2_S4_PREFILL`** | `1` | S4 prefill tap capture (`L5/15/25/35/45` Flash-Next; `L20/24/28/32/36` Qwen4). |
| **`VX_DFLASH2_TAP_MODE`** / **`VX_DFLASH2_TAP_LAYERS`** | `auto` / `auto` | Tap extraction mode and explicit tap-layer overrides. |
| **`VX_DFLASH2_ZFULL`** | `0` | Opt-in full partition logsumexp normalization. |
| **`VX_DFLASH2_TREE`** | `0` | Opt-in standalone DFlash2 Free-Slot Top-2 sibling branching (`0`=off, `1`=all, `2`=strict). |
| **`VX_DFLASH2_SOLO_LOOKAHEAD`** / **`VX_DFLASH2_AUX_ALT`** | `0` / `0` | Async solo lookahead drafting and auxiliary top-2 alternate preservation. |
| **`VX_DFLASH2_OFFLOAD_ADAPT`** | *(unset)* | Offload-aware `DmtpBucketEwma` scaling (unset=auto `<0.85` cov; `0`=off, `1`=force). |
| **`VX_DFLASH2_PRE_SUFFIX`** | `1` | Pre-DFlash2 lossless Suffix 2.0 fast bypass (`0`=off, `1`=intra, `2`=intra+shared). |
| **`VX_DMTP_BUCKET_COST`** | `1` | Bucket-aware DMTP verify cost model (`1`=on, `0`=off; priors `VX_DMTP_R2_MS`..`R16_MS`). |
| **`VX_DMTP_BATCH_MIN_CAP`** | `4` | Multi-slot DMTP budget floor. |
| **`VX_DMTP_MIN_T1_P`** / **`VX_DMTP_MIN_T1_P_RELAX`** | `0.55` / `0.40` | Native MTP `T1` confidence gates (`0.45` strict on Qwen4). |
| **`VX_DMTP_TREE`** / **`VX_DMTP_EWMA`** / **`VX_DMTP_D2D`** | `1` / `1` / `1` | Sibling branching (`0/1/2`), verify-bucket EWMA tracker, and direct VRAM D2D tap staging. |

- **Grammar Jump & Suffix 2.0**:
  - Active across DFlash2, DMTP, Mistral 5 MTP (per-slot history takeover + grammar-validated tail extension), and `--no-drafter`.
  - `SharedSuffixPool` is always bypassed when `vx_reuse=false` / `--no-reuse`.
- **DFlash2 Q4 & Host Tables**:
  - `VX_DFLASH2_Q4`: `auto`=2 when model+overhead squeezes Volta+ VRAM and `VX_DFLASH2_Q8!=0`; values `0=off, 1=head, 2=all, 3=head+mlp, 4=mlp, 5=mlp+attn+fc`.
  - `VX_DFLASH2_HOST_EMB` / `VX_DFLASH2_HOST_CB`: `auto`=1 whenever model+overhead exceeds VRAM, saving `~800 MB` bit-identically (`0=VRAM`, `1=host`).
- **DMTP Bucket Priors**: Manual per-bucket ms priors can be supplied via `VX_DMTP_R2_MS`..`VX_DMTP_R16_MS`.

### 4.3 KV Cache, Prefix Cache (`HiCache`) & Serving

| Variable | Default | Description |
|---|---|---|
| **`VX_KV_DTYPE`** | `f16` | Runtime KV precision (`f16`, `k32`, `f32`, `k16v8`, `i8`, `k8v4`, `q4`, `auto`). |
| **`VX_KV_QJL`** | `1` | TurboQuant 1-bit QJL K-cache residual sidecar (`36 B/head` on `q4`; `0`=off). |
| **`VX_KV_RAM`** / **`VX_KV_RAM_PAGES`** | `1` / `0` | Lossless active `KvTier::Ram` overflow (`0`=disable) and explicit pinned page count (`0`=auto). |
| **`VX_PAGED_KV`** / **`VX_RADIX_CACHE`** | `1` / `1` | 64-token physical KV paging and Copy-on-Write radix prefix caching (`0`=disable). |
| **`VX_PREFIX_CACHE_DIR`** | *(unset)* | Radix `HiCache` L3 NVMe persistent prefix directory. |
| **`VX_PREFIX_CACHE_RAM_MB`** / **`VX_HICACHE_RAM_MB`** | *(auto)* | L2 Host RAM demotion budget (`0`=off; `VX_HICACHE_RAM_MB` alias). |
| **`VX_PREFIX_CACHE_MAX_GB`** | `16` | L3 NVMe persistent prefix LRU cap (GB). |
| **`VX_PREFILL_INTERLEAVE`** | `1` | Interleaves long-prompt prefill chunks with active decode requests (`0`=disable). |
| **`VX_ASYNC_OVERLAP`** | `1` | Single-GPU async CPU detokenize/SSE worker (`0`=off; auto-off in `reproducible`/`exact`). |
| **`VX_API_KEY`** | *(unset)* | Bearer / `x-api-key` auth token for `vx serve` HTTP endpoints (redacted in `vx env`). |
| **`VX_SWAP_DIR`** | *(unset)* | Root directory allowlist confining `POST /v1/models/swap` file paths (same as `--swap-dir`). |

### 4.4 Vision (`mmproj`)

| Variable | Default | Description |
|---|---|---|
| **`VX_MMPROJ`** | *(auto-detect)* | Explicit path to standalone `mmproj-*.gguf` (`0`/`off` disables auto-discovery beside model). |
| **`VX_VISION_MAX_PIXELS`** | `1003520` | Maximum smart-resized pixel budget (`[65536, 16777216]`) for Qwen4 vision encoding. |
| **`VX_VISION_CACHE_ENTRIES`** | `16` | SHA-256 LRU vision embedding cache capacity (`0` disables, max `256`). |

### 4.5 Multi-GPU Parallelism & Interconnect

| Variable | Default | Description |
|---|---|---|
| **`VX_AUTO_TP_EP`** | `1` | Automatic `TP+EP`, `Primary + Peer`, `Dual TP+EP`, and `Hybrid` selection under `--stages auto`. |
| **`VX_PARALLEL_MODE`** | `auto` | Parallel topology preference (`auto\|pp\|split\|tp_ep\|hybrid\|peer`). |
| **`VX_GPU_SHARE`** | *(unset)* | Optional per-GPU CSV/colon workload weights (e.g. `70:30`). |
| **`VX_PP_LANES`** | `1` *(auto-probed)* | Async 2-lane `PP` concurrent serving (`0`=disable; OFF in `reproducible`/`exact`). |
| **`VX_L1_PW`** | `auto` | Multi-GPU L1 Pipeline Wavefront overlap (`0`=serialized stages, `1`=overlapped). |
| **`VX_TP_HOST_FP16`** | `0` | Pure-PCIe Host-L3 AllReduce wire (`0`=FP32; `2`=FP16 D2H/FP32 H2D; `1`=Full FP16). |
| **`VX_TP_LL16`** | `0` | Opt-in release/acquire NVLink `LL16` AllReduce (3 FP32 + 32-bit seq tag; `1`=enable). |
| **`VX_TP_LL16_EAGER`** | `1` | Concurrent peer prefetch on `WORLD=4` `SS4` (`0`=disable). |

### 4.6 Offloading, Dynamic Budget Planner & Storage

| Variable | Default | Description |
|---|---|---|
| **`VX_AUTO_VRAM_PLAN`** | `1` | Dynamic Pareto VRAM planner (`1`=default; `lossless`=Rungs 1–2 only; `0`=off). |
| **`VX_AUTO_KV_BUDGET`** | `1` | Attention HBM + offloading slope KV budgeter (`0`=disable). |
| **`VX_DENSE_RQ`** / **`VX_HEAD_RQ`** | *(unset)* | Manual load-time dense / `lm_head` requantization (e.g. `q4_k`, `q6_k`; off in strict modes). |
| **`VX_RQ_CACHE`** | `1` | Caches load-time `Q8_0 → Q4_K/Q5_K/Q6_K` matrices in `~/.cache/.../rq_cache` (`0`=off). |
| **`VX_MMAP_OFFLOAD`** | `auto` | Zero-copy split-slab `mmap` S3 expert backing (`auto`=RAM squeeze; `1`=force; `0`=pin copy). |
| **`VX_S3`** / **`VX_S3_CROSS_NUMA`** | *(empty)* / `0` | Offloading track options and NUMA worker locality (`0`=primary local NUMA node). |
| **`VX_S3_EVICT`** / **`VX_S3_LRFU_LAMBDA`** | `s3fifo` / `0.02` | S3 VRAM L1 dynamic eviction policy (`s3fifo\|lrfu\|val`) and LRFU half-life decay. |
| **`VX_S3_PF_REUSE`** / **`VX_S3_SLOT_LEND`** | `1` / `1` | S4 prefill routing histogram reuse into S3 and idle slot/KV-tail lending (`0`=off). |
| **`VX_S3_MAX_STAGE_SLOTS`** / **`VX_S3_AUTO_GROW`** | `auto` / `1` | Compact staging cap (`<= 48` when `< 50%` offload, no S5) and post-capture `s3:grow=64`. |
| **`VX_POP_AUTOCACHE`** | `1` | Persists observed MoE popularity profiles (`0`=off; uses embedded Qwen4 cold-start profile). |
| **`VX_PF_SHORT_MAX`** | *(auto)* | Prompt length threshold switching `CertainChain` decode-graph prefill to S4 chunked prefill. |
| **`VX_PLE_VRAM`** | `auto` | Place per-layer token embedding (PLE) table in VRAM when headroom permits (`0\|1\|auto`). |
| **`VX_STARTUP_TRIAL`** / **`VX_ONLINE_REPLAN`** | `auto` / `1` | Cached startup micro-trials and `20%` EWMA drift replanning (OFF in `reproducible`/`exact`). |
| **`VX_WS_LEND_ASYNC`** / **`VX_WS_LEND_WAVE_MB`** | `1` / `128` | Async multi-wave H2D fill for lent S4 workspace (`0`=full sync; wave cap `[64, 4096]` MiB). |
| **`VX_FAST_LOAD`** / **`VX_MMAP_PREFETCH`** | `1` / `1` | Parallel NUMA shard prefetching and weight upload (`0`=disable). |
| **`VX_HDD_SEQ_LOAD`** | `1` | Layer-wise sequential `gate`/`up`/`down` copy under `--load-threads 1` HDD loads (`0`=off). |
| **`VX_CPU_ISA`** | `auto` (`avx2`) | Host CPU expert ISA (`avx2`, `scalar`, or opt-in `avxvnni`, `avx512vnni`, `avx512`). |
| **`VX_FITQ_CPU_I8`** | `0` | Opt-in AVX2 INT8 CPU FITQ lane (`0`=exact FP32; off in strict modes or `cpu_act=f32`). |

- **Dynamic Planner Opt-Out Scopes**:
  - `VX_AUTO_VRAM_PLAN=1` runs in non-reproducible `--mode default` (Tier 0 surplus untouched).
  - `VX_AUTO_VRAM_PLAN=lossless` keeps Rungs 1–2 drafter/staging reclamation while blocking automatic KV/Dense/Head lossy downgrades.
  - `--kv f16` pins KV only; `--disable kv_int8,kv_q4,dense_rq,head_rq` blocks automatic lossy KV and weight requantization.
  - `VX_AUTO_VRAM_PLAN=0` (or `--mode reproducible`/`--mode lossless`/`--mode exact`) disables all dynamic budget rungs.
- **Workspace Lending (`VX_WS_LEND_ASYNC`)**: Syncs only Wave 0 before Token 0 in non-repro mode to cut post-prefill TTFT.

### 4.7 Ampere Kernel & Model-Specific Controls (`qwen4exp`, `mistral5`, `gemma4`)

#### Ampere `sm_80+` Core Kernels

| Variable | Default | Description |
|---|---|---|
| **`VX_CUBLAS_LIB`** | *(auto-detect)* | Explicit path to `libcublas.so.12`/`.13` (Linux) or `cublas64_12.dll`/`_13.dll` (Windows). |
| **`VX_L2_PERSIST`** / **`VX_L2_PERSIST_MB`** | `0` / *(auto)* | Opt-in (`1`) `sm_80+` L2 cache persistence window (optional cap, e.g. `16` MB on A100 40 MB). |
| **`VX_FITQ_IMMA`** | `1` *(auto)* | FITQ-128 HC3 `mma.m16n8k32.u8.s8` (`0`=`dp4a`, `1`=auto `rows >= 32`, `2`=force `rows >= 1`). |
| **`VX_FITQ_AMPERE_R1`** | `1` *(on `sm_80+`)* | Ampere `R=1..16` 2-stage `cp.async.cg.16B` fused `gate+up+SwiGLU` + FWHT128 `down` (`0`=Volta). |
| **`VX_ROUTER_BF16_TC`** | `1` *(on `sm_80+`)* | Ampere BF16 TC 2-limb (`hi+lo`) router+shg GEMM w/ SM-dynamic Split-K (`0`=`gemv2`). |
| **`VX_P15_FUSED_RP`** | `1` *(on `sm_80+`)* | 1-launch fused `route + plan + Groups prep + xq/FitqAct128` (EP-4 `<=128` & 1-GPU `E<=512`). |
| **`VX_P15_HC_Q8S`** / **`VX_P15_SS4`** | `1` *(on `sm_80+`)* | Ampere 16B-aligned Split-Q8_0 (`Q8S`) Fused HC (`R=1`..`16`) + multi-GPU SS4 fusion. |
| **`VX_TC2_16816_R16`** | `1` *(on `sm_80+`)* | Ampere 1-pass `R=9..16` (`NP=4`) `mma.m16n8k16` dense decode GEMV (`0`=two `R=8` passes). |
| **`VX_PF_AMPERE_T64`** | `1` *(on `sm_80+`)* | Zero-shuffle `mma.m16n8k16` T64/Dynamic-`NB` S4 prefill (FITQ-128 + 19 GGML formats; `0`=generic). |
| **`VX_GDN_STAGE4`** | `1` | 4-stage pipelined Tree-verify GDN step kernel for `m==1` chains (`0`=disable). |
| **`VX_GDN_STEP_NORM_FUSE`** | `1` | 1-warp `COL_W=8` fused GDN step+norm for low-`v_heads` TP-2/TP-4 decode (`0`=disable). |

- **Kernel Notes**:
  - `VX_FITQ_AMPERE_R1=0` falls back to Volta 3-kernel `dp4a`; `VX_P15_FUSED_RP` includes a zero-fence `R=1` fast path.
  - `VX_P15_HC_Q8S`: `R=1` coalesced zero-Split-K, `R=2..16` 1-pass `mma.m16n8k16` 2-limb FP16.
  - `VX_TC2_16816_R16`: `EpStore` + `EpInject` across 11 quantized/FP16/BF16/FP4 formats.
  - `VX_PF_AMPERE_T64`: Dense + MoE prefill including `Q4_K`/`Q5_K`/`Q3_K`/`Q2_K` (`0` = generic `pf_gemm_kernel`).

#### Mistral 5 (`mistral5`) Ampere Controls

| Variable | Default | Description |
|---|---|---|
| **`VX_M5_GRAPH`** | `1` | CUDA Graph decode capture (`0`=off; MTP captures independently when VRAM-resident). |
| **`VX_M5_LL8`** | `1` | Double-buffered `LL8` AllReduce on `TP+EP` (VRAM P2P on NVLink, mapped host RAM on PCIe). |
| **`VX_M5_LL8_F16`** | `auto` | `LL8` FP16 wire packing (`auto`=PCIe `LL128-F16`/NVLink FP32; `0`=FP32; `1`=FP16). |
| **`VX_M5_P2P`** | `auto` | IOMMU-safe BAR1 P2P (`auto`=pure NVLink only; `1`=PCIe BAR1 opt-in; `0`=disable P2P). |
| **`VX_M5_Q8_IMMA`** | `1` | Ampere direct `mma.m16n8k32` INT8 TC dense `Q8_0` prefill (`0`=FP16 cuBLAS / `dp4a` fallback). |
| **`VX_M5_ROUTER_F32`** | `0` | MoE router precision (`0`=FP16 saving `91 MB/GPU`; `1`=FP32; always FP32 in strict modes). |
| **`VX_M5_MMAP_OFFLOAD`** | `0` | Zero-copy `mmap` host expert offload (`1`=force; auto-fallback if pinned alloc fails). |
| **`VX_M5_CPU_HYBRID`** | `auto` | Concurrent GPU + CPU AVX2 FITQ 1.0 MoE offload (`auto`=when offloading; `0`=GPU; `1`=force). |
| **`VX_M5_CPU_THREADS`** | `auto` | CPU hybrid worker count (`auto` = physical P-cores minus 1 on `>= 6`-core CPUs). |
| **`VX_M5_SUPER_CHUNK`** | `auto` | Layer-First super-chunk prefill capacity for offloaded FITQ 1.0 (`auto` up to `16384`; `0`=off). |
| **`VX_M5_DRAFT_LM_Q4`** | `auto` | Draft-only group-32 Q4 shortlist `lm_head` for MTP (`auto` `vocab >= 65536`; `1`=lift; `0`=off). |
| **`VX_M5_ADAPTIVE_DEPTH`** | `1` | Acceptance-aware adaptive MTP depth (`1`=on, `0`=fixed base depth; fixed in `reproducible`). |

- **Mistral 5 Detailed Rules**:
  - **`VX_M5_LL8` / `VX_M5_LL8_F16`**:
    - On PCIe, `LL8` pairs IOMMU-safe mapped host-RAM ring with zero-sync mapped-host FP16 prefill AllReduce.
    - `VX_M5_LL8=0` with `VX_M5_P2P=0`/no P2P falls back to host-pinned FP32 AllReduce; `exact`/`reproducible` strictly stay FP32.
    - When `VX_M5_LL8=1`, non-LL8 P2P and mapped-host prefill AllReduce use FP16 in default mode and FP32 in `exact`/`reproducible`.
  - **`VX_M5_Q8_IMMA=0`**: Falls back to FP16 dequant + cuBLAS FP32-accum, or `Q8_0` `dp4a` GEMV when cuBLAS is unavailable/capturing.
  - **`VX_M5_CPU_HYBRID`**: Keeps 0 threads/bytes on 100%-resident GPUs.
  - **`VX_M5_SUPER_CHUNK`**:
    - `auto` caps within `min(17% of post-staging remaining expert VRAM budget, 660 MiB)`, capped leaner on `> 75%`-resident setups to protect hot expert VRAM.
    - Uses 0 bytes on 100%-resident GPUs or in `exact`/`reproducible`.
  - **`VX_M5_DRAFT_LM_Q4`**:
    - Uses per-slot isolated dynamic prompt/history tail slots (up to `2,048` global slots, sharded per rank) for MTP drafting.
    - Requires MTP sidecar + FITQ 1.0 `plain8` `lm_head` (`rot_out=1`, `D%32==0`, `D<=8192`) in non-`exact`/non-`reproducible` mode.
    - No-op on `Q8_0` GGUF `lm_head`; target verification always uses the full `lm_head`.

#### Gemma 4 26B-A4B MoE (`gemma4`) Ampere Controls

| Variable | Default | Description |
|---|---|---|
| **`VX_G4_DFLASH`** | *(unset)* | Path to Gemma 4 DFlash `B=16` drafter (overridden by `--drafter`/`--dflash`; `none` disables). |
| **`VX_G4_CPU_HYBRID`** | `auto` | Zero-copy `mmap` CPU-hybrid offload for cold decode experts (`auto`; `0`=LRU only; `1`=force). |
| **`VX_G4_RESIDENT_PCT`** | *(unset)* | Optional `[0..100]` cap on static VRAM routed-expert residency percentage (testing/profiling). |

#### Ada Lovelace (`sm_89`, `Ada-Dual-8`) Runtime Controls

| Variable | Default | Description |
|---|---|---|
| **`VX_ADA_ENABLE`** | `auto` | Master switch for Ada `sm_89` native `Ada-Dual-8` pack (`auto`=enabled on `sm_89`; `0`=force Ampere/portable fallback). |
| **`VX_ADA_ADAPAIR`** | `auto` | Zero-SMEM `AdaPair-S8` direct-IMMA path for `VTQ 1.0` (`64..69`) weights (`auto`\|`0`\|`1`). |
| **`VX_ADA_NVFP4_FP8`** | `auto` | L2-resident `NVFP4` / `MXFP8` -> Block-128 `FP8 E4M3` full-rate QMMA prefill bridge (`auto`\|`0`\|`1`). |
| **`VX_ADA_VTQ_FP8_PF`** | `auto` | Coalesced SMEM-staged `VTQ -> E4M3/128` FP8 long-prefill bridge (`auto`=routed dynamically by `plan_vtq_fp8_min_m`; `1`=force from `M>=128`; `0`=Direct-IMMA only). |
| **`VX_ADA_FP8_ACC`** | `auto` | FP8 QMMA accumulate precision (`auto`=live 4-warp `f32/f16` cycle-ratio probe selecting `F16Block128` on GeForce / `F32Direct` on L40S; `f16`\|`f32` override). |
| **`VX_ADA_L2_PERSIST`** / **`VX_ADA_L2_FRAC`** | `auto` / *(auto)* | CUDA-Graph-safe & WDDM-safe L2 persistence guard (`auto`=`0.50` WDDM / `0.70` Linux-TCC; `VX_ADA_L2_FRAC` in `[0.0, 0.90]`). |
| **`VX_ADA_STRIP_ROWS`** | *(auto)* | Optional 64-aligned row-strip override for L2-resident FP8 weight strips (default auto-sized to `<= 25%` of live GPU L2). |

### 4.8 Platform, Diagnostics & Windows WDDM

| Variable | Default | Description |
|---|---|---|
| **`VX_PROBE_CACHE_DIR`** | `~/.cache/voltaxceed` | Directory storing hardware probe and autotune caches. |
| **`VX_SIM_VRAM_GB`** / **`VX_SIM_LINK_GBS`** | *(unset)* | Simulated per-card VRAM or PCIe link speed overrides for planner testing. |
| **`VX_WDDM_CAP_FRAC`** | `0.865` | Windows WDDM process VRAM cap fraction (`[0.50, 0.95]`, `0.865` ≈ `7.43 GB` on 8 GiB). |
| **`VX_WIN_DIRECT_PIN`** | `1` | Direct `<= 256 MB` `cudaHostAllocMapped` pinning (`1`=no 2x RAM spike; `0`=`cudaHostRegister`). |
| **`VX_WDDM_S4_SUB`** | `0` | Opt-in 8 GiB WDDM deferred S4 sub-chunk scratch cap (e.g. `1024`, keeping `chunk>=8192` + 2-buf). |
| **`VX_WDDM_GROW_FLOOR_MB`** | `1050` | Overrides `s3:grow` post-capture WDDM headroom floor (MB). |
| **`VX_WDDM_POST_MARGIN_MB`** | *(auto)* | Optional post-allocation WDDM safety margin override (MB). |

> **Note on Internal `VX_*` Knobs**: The variables listed above form the supported public configuration surface.
>
> Undocumented `VX_*` diagnostic, ablation, and micro-benchmark variables in the source tree are internal development knobs subject to change or removal without notice.
