# Build Instructions, CLI Reference & Environment Variables

---

## 1. Build Instructions (Linux `x86_64` · CUDAXceed `v1.1.0` · Multi-Arch `sm_61..sm_121a` · CUDA 12.8–13.x)

### Prerequisites

- **CMake**: `>= 3.26` for default multi-arch and Hopper/Blackwell (`*a`) CUDA builds (`>= 3.24` for host-only `-DVX_CUDA=OFF` or non-`a` builds such as `70-real`/`80-real`/`86-real`/`89-real`; `Ninja` recommended: `-G Ninja`).
- **CUDA Toolkit**: **CUDA 12.8 / 12.9** or **CUDA 13.x** (static `cudart`, zero compile-time cuBLAS/cuDNN/CUTLASS link dependencies; optional runtime `dlopen` of `libcublas.so.12`/`.13` or `cublas64_12`/`_13.dll` via `VX_CUBLAS_LIB`).
- **CUDA 13.x Compatibility**: CMake probes `nvcc --version` and `nvcc --list-gpu-code` before enabling the CUDA language so dropped architectures (`sm_61` Pascal, `sm_70` Volta) are automatically filtered out on CUDA 13.x (`sm_75..sm_121a`, covering Turing, Ampere, Ada, Hopper `sm_90a`, and Blackwell `sm_100a/103a/120a/121a`). CUDA 12.8/12.9 builds the full `sm_61..sm_121a` set including Volta `sm_70`.
- **C++20 Host Compiler**: `GCC >= 13` (`GCC 13–14` for CUDA 12.8/12.9; `GCC 13–15` for CUDA 13.0–13.1; `GCC 13–15+` for CUDA 13.2+), `Clang >= 17` (`Clang 17–19` for CUDA 12.x; `Clang 17–20` for CUDA 13.0–13.1), or Visual Studio 2022 `MSVC 19.30–19.44` (override ceiling check with `-DVX_ALLOW_UNSUPPORTED_COMPILER=ON`).

### Default CUDAXceed Multi-Arch Release Build

The unified hub compiles native SASS across supported architectures (or select a single architecture fork profile via `-DCX_FORK_PROFILE=<profile>`, e.g., `voltaxceed`, `turingxceed`, `amperexceed`, `adaxceed`, `hopperxceed`, `blackwellxceed`, or `*-dense`):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON
cmake --build build -j
# Optional install (<prefix>/bin and <prefix>/share/cudaxceed)
cmake --install build --prefix /opt/cudaxceed
```

### Targeted Architecture Builds (Ampere `sm_80/86`, Hopper `sm_90a`, Blackwell `sm_100a/103a/120a`)

```bash
# Hopper H100 / H200 (sm_90a) native WGMMA + TMA + FA3 build
cmake -S . -B build-hopper -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=hopperxceed -DCX_CUDA_ARCH=90a-real -DVX_WERROR=ON
cmake --build build-hopper -j

# Ampere GA100-only cloud build (sm_80)
cmake -S . -B build-sm80 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=amperexceed -DCX_CUDA_ARCH=80-real -DVX_WERROR=ON
cmake --build build-sm80 -j

# Lean Hopper Dense/VLM fork build (`hxd` binary)
cmake -S . -B build-hxd -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCX_FORK_PROFILE=hopperxceed-dense -DCX_CUDA_ARCH=90a-real -DVX_WERROR=ON
cmake --build build-hxd -j
```

### Host-Only Build Without CUDA (`-DVX_CUDA=OFF`)

```bash
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=OFF -DVX_WERROR=ON
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
./build-host/vx sim
```

### Official Docker Image (Ubuntu 22.04 `glibc <= 2.35`) & Windows Release Packager

```bash
# Build portable CUDAXceed Docker image (default CUDA 12.9.1 + Ubuntu 22.04 + GCC 13)
docker build -t cudaxceed:v1.1.0 .
docker run --gpus all -p 8080:8080 -v /path/to/models:/models cudaxceed:v1.1.0 \
  serve /models/model.gguf --host 0.0.0.0 --port 8080 --api-key "$VX_API_KEY"
```

```powershell
# Package Windows x64 release zip + SHA256SUMS.txt (MSVC 2022 + Ninja + CUDA)
.\scripts\package_windows_release.ps1 -Tag v1.1.0 -Arch "86-real" -BuildDir D:\build-sm86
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
- **`vx gpu-kcheck`** & **`vx dense kcheck`**:
  - Tests dequantization, all 7 KV modes (`f16`, `k32`, `f32`, `k16v8`, `i8`, `k8v4`, `q4` + QJL), GDN, router sync, and GEMV/MoE accuracy across all 38 `qwen4exp` formats.
  - Verifies native Hopper `sm_90a` WGMMA / FA3 / W4A8-FP8 / FITQ 2.0 V2 / native **`MXFP8`** (`128×128` + `128×256` FP8 WGMMA, Test 17: `667.0 TFLOPS` on H100, `695.9 / 700.8 TFLOPS` on 2× H200) + Hopper `ds41` synthetic kernels (`vx gpu-kcheck --synthetic`), native FITQ 2.0 Dense + Hopper MXFP8 kernels (`vx dense kcheck`), native Mistral 5 (`FITQ-128`, WY `m16n8k16` GDP, `Q8_0` LM-head, `BF16` GEMM, DSA top-k), and native **Gemma 4 26B-A4B MoE + DFlash (`B=8/16`)**.
- **`vx probe` & `vx arch-matrix`**:
  - `vx probe [--remeasure] [--json probe.json]` probes local GPUs (40-GPU Silicon Atlas telemetry: `l2_bytes`, `optin_smem_bytes`, bus width, `<30 us` cached `acc_f32_halved` micro-probe), CPU/NUMA topology, host RAM, and PCIe/NVLink links, writing JSON to the specified file path when `--json <path>` is passed.
  - `vx arch-matrix --live` prints each local GPU's independent `RankRoute` and pairwise `PeerLinkKind`; `vx arch-matrix --json -` prints the static compiled Architecture × Model matrix as JSON to stdout.
- **`vx pull`**:
  - `--list` auto-annotates VRAM-matched presets (`qwen4-4.2bpw`, `qwen4-dflash2-b16`, `qwen4-dmtp-b16`, `flash-4.2bpw`, `flash-dflash2`, `flash-dmtp-b16`, `gemma4-26b-dflash`).
  - Also supports arbitrary `owner/repo` repositories with resumable SHA-256 verification.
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
- **`--chunk <rows>`**: Explicit prefill chunk rows override for `vx serve` / `vx bench` / `vx-prefill` (forwarded to Mistral 5, Gemma 4, DeepSeek-V4.1, and the serve scheduler `--chunk-max` cap when `--chunk-max` is unset).
  For Hy4 `vx-prefill prefill`, `--prefill-chunk` takes precedence over `--chunk`. Omitting both selects 1024 rows. Set either option to `0` for automatic sizing.
- **`--ple-direct` / `--ple-map` / `--ple-lock` / `--ple-ram-gb <GB|auto>` / `--ple-pin-heads <auto|trigram|bigram|none|h0,h1,...>` / `--ple-qd <N>`**: Controls per-layer token embedding (PLE) host residency. When the full PLE table exceeds available RAM, `--ple-ram-gb` (or `auto`) partitions the RAM budget into zero-overhead flat pinned head ranges (prioritizing highest-miss trigram heads by default) plus a compact flat-hashed CLOCK row cache for unpinned heads, shared once across all TP+EP ranks; `--ple-qd` defaults to `32` (minimum `16`) for SSD direct I/O; `--ple-map` uses zero-copy `mmap`, and `--ple-lock` / `VX_PLE_LOCK=1` locks mapped PLE pages in RAM via `mlock()` on Linux when `RLIMIT_MEMLOCK` allows.
- **`--kv-ram <auto|0|1>` / `--kv-ram-gb <GB|auto>`**: Controls lossless active `KvTier::Ram` host-RAM overflow for QSA KV cache across single-GPU and `--parallel tp_ep` ranks (decoupled from per-rank TP+EP expert VRAM residency so multi-slot contexts preserve 100% expert VRAM residency).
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
| **`VX_ADAPTIVE_DRAFT_K`** | `1` | Adaptive per-slot DFlash2 draft window `K` in `{3/(4), 7, 15}` (`0`=fixed; OFF when `--draft` pinned or strict modes). |
| **`VX_BATCH_COHORT_K`** | `1` | Heterogeneous per-slot adaptive-`K` micro-cohort partitioning for batched spec decode (`0`=uniform `B`). |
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
| **`VX_KV_RAM`** / **`VX_KV_RAM_GB`** / **`VX_KV_RAM_PAGES`** | `1` / `auto` / `0` | Lossless active `KvTier::Ram` overflow (`0`=disable), total host RAM budget in GB (`0`=off, `auto`=headroom-sized), and explicit pinned page count (`0`=auto). |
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
| **`VX_VISION_LAZY`** | `1` | Load embedded FITQ 1.0 vision encoder weights lazily on first image request (`1`=`0 B` on text-only; `0`=eager). |
| **`VX_VISION_QUANT`** | `int8` | Host linear weight precision for Mistral 5 / Pixtral Vision (`int8` saves 52% RAM, `q4` saves 72% RAM, `fp16` exact). |

### 4.5 Multi-GPU Parallelism & Interconnect

| Variable | Default | Description |
|---|---|---|
| **`VX_AUTO_TP_EP`** | `1` | Automatic `TP+EP`, `Primary + Peer`, `Dual TP+EP`, and `Hybrid` selection under `--stages auto`. |
| **`VX_PARALLEL_MODE`** | `auto` | Parallel topology preference (`auto\|pp\|split\|tp_ep\|hybrid\|peer`). |
| **`VX_GPU_SHARE`** | *(unset)* | Optional per-GPU CSV/colon workload weights (e.g. `70:30`). |
| **`VX_PP_LANES`** | `1` *(auto-probed)* | Async 2-lane `PP` concurrent serving (`0`=disable; OFF in `reproducible`/`exact`). |
| **`VX_L1_PW`** | `auto` | Multi-GPU L1 Pipeline Wavefront overlap (`0`=serialized stages, `1`=overlapped). |
| **`VX_TP_HOST_FP16`** | `auto` | Pure-PCIe Host-L3 AllReduce wire (`auto`=FP16 in Default non-invariant/non-verify, FP32 in Exact/Reproducible/Verify; `0`=FP32; `2`=FP16 D2H/FP32 H2D; `1`=Full FP16). |
| **`VX_DECODE_DCP`** | `auto` | Topology-adaptive Decode Context Parallelism across fast P2P/NVLink (`world` in `{2,3,4}` at `ctx>=8192`; `auto\|1\|0`). |
| **`VX_TP_LL16`** | `1` | NVLink `LL16` low-latency AllReduce for `TP+EP` decode windows (`0`=legacy path). |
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
| **`VX_PLE_RAM_GB`** | `auto` | Total host RAM budget in GB for partial PLE head pinning + compact CLOCK cache when the full PLE table exceeds host RAM (overridden by `--ple-ram-gb`). |
| **`VX_PLE_PIN_HEADS`** | `auto` | PLE head-pinning policy for partial RAM residency (`auto\|trigram\|bigram\|none\|h0,h1,...`; overridden by `--ple-pin-heads`). |
| **`VX_PLE_LOCK`** | `0` | Lock mapped PLE table pages in physical RAM via `mlock()` on Linux (`0`=off, `1`=lock; overridden by `--ple-lock`). |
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

### 4.7 Architecture-Native & Model-Specific Controls (`Volta`, `Ampere`, `Ada`, `Hopper`, `Blackwell`, `Dense`, `mistral5`, `gemma4`)

#### Volta `sm_70` Runtime Controls

| Variable | Default | Description |
|---|---|---|
| **`VX_VOLTA_VTQ_HC3`** | `0` (QP) | On Volta `sm_70`, unset or `auto` allows canonical VTQ HC3. `0` disables both paths. Only `1` also enables lossy INT8 activations on quadpair (QP) weights, subject to the exact, lossless, reproducible, verify and batch-invariance guards. |
| **`VX_VTQ_DIRECT_GU`** / **`VX_VTQ_DIRECT_DN`** | `2` | QP HC3 direct gate/up (more than two rows) and down projections. `2` uses a register LUT, `1` shared memory, `0` the legacy kernels. Persisted QP HC3 prefixes are isolated by both modes. |

#### Ampere `sm_80+` Core Kernels

| Variable | Default | Description |
|---|---|---|
| **`VX_CUBLAS_LIB`** | *(auto-detect)* | Explicit path to `libcublas.so.12`/`.13` (Linux) or `cublas64_12.dll`/`_13.dll` (Windows). |
| **`VX_L2_PERSIST`** / **`VX_L2_PERSIST_MB`** | `0` / *(auto)* | Opt-in (`1`) `sm_80+` L2 cache persistence window (optional cap, e.g. `16` MB on A100 40 MB). |
| **`VX_FITQ_IMMA`** | `1` *(auto)* | FITQ-128 HC3 `mma.m16n8k32.u8.s8` (`0`=`dp4a`, `1`=auto `rows >= 32`, `2`=force `rows >= 1`). |
| **`VX_FITQ_AMPERE_R1`** | `1` *(on `sm_80+`)* | Ampere `R=1..16` 2-stage `cp.async.cg.16B` fused `gate+up+SwiGLU` + FWHT128 `down` (`0`=Volta). |
| **`VX_FITQ_FUSED_GU_SWIGLU`** | `0` | Opt-in small-`M` (`M=1..16`) fused FITQ-128 MoE Gate+Up+SwiGLU epilogue (`0` default on `cc<90` keeps lock-free `fitq_hc3_gu_swiglu_ampere_kernel`; `1`=opt-in; OFF in strict modes). |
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

#### Mistral 5 (`mistral5`) Controls

| Variable | Default | Description |
|---|---|---|
| **`VX_M5_GRAPH`** | `1` | CUDA Graph decode capture (`0`=off; MTP captures independently when VRAM-resident). |
| **`VX_M5_LL8`** | `1` | Double-buffered `LL8` AllReduce on `TP+EP` (VRAM P2P on NVLink, mapped host RAM on PCIe). |
| **`VX_M5_LL8_F16`** | `auto` | `LL8` FP16 wire packing (`auto`=PCIe `LL128-F16`/NVLink FP32; `0`=FP32; `1`=FP16). |
| **`VX_M5_LL128`** / **`VX_M5_LL16_FUSED`** | `1` / `1` | 128B coalesced NVLink2 `LL128_BF16` AllReduce and fused BF16 `LL16` AllReduce + residual/RMSNorm (`0`=off). |
| **`VX_M5_P2P`** | `auto` | IOMMU-safe BAR1 P2P (`auto`=pure NVLink only; `1`=PCIe BAR1 opt-in; `0`=disable P2P). |
| **`VX_M5_Q8_IMMA`** | `1` | Ampere direct `mma.m16n8k32` INT8 TC dense `Q8_0` prefill (`0`=FP16 cuBLAS / `dp4a` fallback). |
| **`VX_M5_ROUTER_F32`** | `0` | MoE router precision (`0`=FP16 saving `91 MB/GPU`; `1`=FP32; always FP32 in strict modes). |
| **`VX_M5_MMAP_OFFLOAD`** / **`VX_M5_PIN_PCT`** | `0` / `auto` | Zero-copy `mmap` host expert offload (`1`=force) and host RAM pinning cap percentage (`[1..90]`). |
| **`VX_M5_THP`** | `0` | Opt-in Linux `MADV_HUGEPAGE` on NUMA-interleaved host expert buffers (`0` default avoids compaction stalls). |
| **`VX_M5_CPU_HYBRID`** / **`VX_M5_CPU_MOE`** | `auto` / `1` | Concurrent GPU + CPU AVX2 FITQ 1.0 / S3 miss MoE offload (`0`=GPU only; `1`=force). |
| **`VX_M5_CPU_THREADS`** / **`VX_M5_PREFILL_CPU_PCT`** | `auto` / `auto` | CPU offload worker thread count and prefill missed-expert CPU share percentage cap (`0..100`). |
| **`VX_M5_CPU_T4`** | `1` | Whole-block AVX2 INT8 kernels for `VTQ_T4` CPU experts, bit-identical results (`0`=generic kernels). |
| **`VX_M5_DYN_CACHE`** / **`VX_M5_OVERLAP_SC`** | `1` / `1` | Async LFU/LRU dynamic VRAM hot-expert promotion and cross-stage Shortcut-MoE prelaunch (`0`=off). |
| **`VX_M5_SUPER_CHUNK`** | `auto` | Layer-First super-chunk prefill capacity for offloaded FITQ 1.0 (`auto` up to `16384`; `0`=off). |
| **`VX_M5_DSA_SLICE`** / **`VX_M5_DSA_SPLIT`** | `512` / `1` | Prefill DSA score/select row slice (`0`=whole chunk) and multi-block decode DSA scoring at `ctx > 8192`. |
| **`VX_M5_MOE_TC`** / **`VX_M5_MOE_GRP`** | `1` / `16` | INT8 TC `MXFP4` routed-expert MoE on `sm_75+` (`0`=`dp4a`) and cell group size (`16` vs `4`). |
| **`VX_M5_VTQ_CUBLAS_MIN_NC`** | `48` | Minimum active cells/expert to route ragged `VTQ` prefill through Volta TC cuBLAS GEMM (`0`=off). |
| **`VX_M5_DRAFT_LM_Q4`** / **`VX_M5_FUSED_MTP`** | `auto` / `1` | Draft-only group-32 Q4 shortlist `lm_head` (`auto` `vocab>=65536`) and 1-Graph GPU-fused MTP chain+verify. |
| **`VX_M5_ADAPTIVE_DEPTH`** / **`VX_M5_MTP_KV`** | `1` / `f16` | Acceptance-aware adaptive MTP depth (`0`=fixed) and single-layer MTP MQA KV precision (`f16`\|`i8`). |
| **`VX_M5_EP_AUX`** / **`VX_M5_EP_AUX_EXPS`** | `auto` / `auto` | Asymmetric `TP(N)-NVLink + EP(N+K)-Asym` hybrid mode and PCIe auxiliary expert count override. |
| **`VX_M5_REMOTE_AUX`** / **`VX_M5_RDMA`** | *(unset)* / `1` | 2-server RemoteAux `host:port` endpoint (`--remote-aux`) and zero-copy RoCEv2 `ibverbs` RDMA (`0`=TCP). |
| **`VX_M5_REMOTE_AUX_FP32`** / **`VX_M5_RA_BALANCE`** | `0` / `1` | Force FP32 RemoteAux wire transport (`0`=FP16) and NVLink-first post-placement VRAM rebalancing. |
| **`VX_M5_REMOTE_AUX_SPIN_MS`** / **`VX_M5_REMOTE_AUX_TIMEOUT_MS`** | `25` / `60000` | RemoteAux client I/O busy-spin window (`0..500` ms) and per-RPC socket timeout (`1..3600000` ms). |
| **`VX_M5_PP`** / **`VX_M5_PP_PEER`** / **`VX_M5_PP_HYBRID`** | `0` / *(unset)* / `0` | Multi-stage Hybrid `TP x PP` (`1`\|`pure`\|`0`), 2-node PP `host:port` (`--pp-peer`), and legacy `1+(W-1)` PP. |
| **`VX_M5_PP_MB`** / **`VX_M5_PP_FP32`** | `512` / `0` | Multi-stage PP prefill micro-batch rows (`[64..2048]`) and FP32 inter-stage wire transport (`0`=FP16). |
| **`VX_M5_PP_STAGES`** / **`VX_M5_PP_REMOTE_STAGES`** / **`VX_M5_PP_CUTS`** | *(auto)* | Explicit local/remote GPU stage groupings (e.g. `0,5\|1,2,3,4`) and ascending layer cut boundaries. |
| **`VX_M5_SEG_GRAPHS`** / **`VX_M5_PROFILE`** | `1` / `0` | Per-layer segmented CUDA Graphs for 2-server All-VRAM decode (`R<16`) and per-phase microsecond profiler. |
| **`VX_M5_VISION_RESERVE_MB`** / **`VX_M5_DENSE_SHARE`** | `640` / *(unset)* | Rank-0 vision scratch reserve (MiB) and colon-separated per-rank dense TP weights (`1..16`, e.g. `2:1`). |
| **`VX_M5_SPLIT_USER_CHARS`** | `0` | Opt-in: splits one user message above this size (bytes, `> 44000`) near its end and repeats its start there (`800000` suits 500K prompts). |
| **`VX_ALLOW_EMPTY_ANSWER`** | `0` | `1` allows an end token as first token after prompts of `200,000`+ tokens (all models). |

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

#### Gemma 4 26B-A4B MoE (`gemma4`) Controls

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

#### Hopper (`sm_90a`, `HopperXceed` / `HopperXceed-Dense`) Runtime Controls

| Variable | Default | Description |
|---|---|---|
| **`VX_HOPPER_ENABLE`** | `auto` | Master switch for Hopper `sm_90a` native architecture pack (`auto`=enabled on `sm_90a`; `0`=force Ampere/portable fallback; `1`=force on). |
| **`VX_HOPPER_PDL`** | `auto` | Programmatic Dependent Launch (`griddepcontrol`) kernel launch overlap on `sm_90a` (`auto`\|`0`\|`1`). |
| **`VX_HOPPER_TMA`** | `auto` | Tensor Memory Accelerator 2D bulk async transfers via dynamic driver entry point (`auto`\|`0`\|`1`). |
| **`VX_HOPPER_WGMMA`** | `auto` | Warpgroup MMA (`wgmma.mma_async` FP8/INT8/FP16) kernels on `sm_90a` (`auto`\|`0`\|`1`). |
| **`VX_HOPPER_L2_PERSIST`** / **`VX_HOPPER_L2_FRAC`** | `auto` / *(unset)* | Hopper 50 MiB L2 persistence planner (`auto`\|`0`\|`1`) and optional window fraction override in `[0.0, 0.85]` (leave unset/empty for workload-adaptive auto). |
| **`VX_HOPPER_FA3_MLA`** | `auto` | Policy & synthetic verification switch for Hopper 228 KiB SMEM FlashAttention-3 / MLA WGMMA kernels (`auto`\|`0`\|`1`; `vx gpu-kcheck --synthetic` / policy path, not wired to general serving dispatch). |
| **`VX_HOPPER_MOE_GROUPED`** | `auto` | Hopper grouped MoE WGMMA kernels (live Mistral 5 MXFP4 MoE dispatch plus synthetic FP8/W4A8 verification; `auto`\|`0`\|`1`). |
| **`VX_HOPPER_W4A8_FP8`** | `auto` | Native Hopper `W4A8-FP8` (`NVFP4`/`MXFP4` -> E4M3 WGMMA) prefill, HBM3 decode, and Mistral 5 MoE paths (`auto`\|`0`\|`1`). |
| **`VX_HOPPER_FP8_KV`** | `auto` | Policy & synthetic verification switch for Hopper native FP8 E4M3 KV cache FlashAttention-3 / MLA QGMMA path (`auto`\|`0`\|`1`; `vx gpu-kcheck --synthetic` / policy path, not wired to general serving dispatch). |
| **`VX_HOPPER_MXFP8_WGMMA`** | `1` *(on `sm_90a`)* | Native Hopper `sm_90a` `128×128` / `128×256` FP8 E4M3 WGMMA (`TMA + PDL`, `667.0 TFLOPS` H100 / `695.9–700.8 TFLOPS` H200) for `GgmlType::MXFP8` (`33 B / 32 elems` -> exact exponent-shift Block-128 E4M3 strip; `0`=disable). |
| **`VX_HOPPER_SKIP_F16_CAST`** | `0` | Optional (`1`) skip of `F32 -> F16` activation cast before Hopper direct-from-FP32 FP8 WGMMA (`0` default reuses L2-resident FP16 activations, which measured faster on H100 SXM5; preserves FP16 activations for `M=1..64` `NVFP4-SP`). |
| **`VX_HOPPER_FA3`** / **`VX_HOPPER_FA3_SPLITKV`** | `auto` / *(unset)* | Native Hopper `D=128` FlashAttention-3 Ping-Pong WGMMA prefill in Dense attention dispatch (`auto`=on on `sm_90a`; `0`=sm_86 fallback) and optional Split-KV factor override in `[1, 16]` (unset=auto 132-SM saturation). |
| **`VX_HOPPER_PERSISTENT`** / **`VX_HOPPER_CLUSTER`** | `auto` / `auto` | 132-CTA persistent tile scheduler and `2×1` thread-block cluster TMA multicast for Hopper FITQ 2.0 and NVFP4-SP WGMMA prefill (`auto`\|`0`\|`1`). |
| **`VX_HOPPER_NVFP4_M1_V2`** / **`VX_HOPPER_NVFP4_TC_V2`** | `1` / `1` | Hopper HBM3-saturated `NVFP4-SP` `M=1` decode (`1`) and full-rate FP32-acc `mma.m16n8k16` `M=2..32` small-batch kernel (`1`; `0`=legacy fallback). |
| **`VX_HOPPER_FITQ2_M1_V2`** | `1` *(on `sm_90a`)* | Hopper 256-thread in-CTA Split-K `FITQ 2.0` `M=1` decode kernel (`1`=on on `cc==90`, `0`=off, `2`=force on `cc>=70`). |
| **`VX_HOPPER_NVFP4_TMA_REDUCE`** / **`VX_HOPPER_FITQ2_TMA_REDUCE`** | `0` / `0` | Optional (`1`) 1D TMA Reduce-Add Split-K epilogue for Hopper `NVFP4-SP` `M=1` and `FITQ 2.0` `M<=16` decode (`0`=deterministic L2 Split-K default). |
| **`VX_HOPPER_PF_QSA_WGMMA`** / **`VX_HOPPER_PF_FITQ_WGMMA`** | `1` / `1` | Qwen4 MoE Hopper 2-WG FP16 WGMMA QSA `D=256` prefill (`1`; includes `br4`/`br8` ITS deadlock fix) and 2-WG INT8 WGMMA single-pass Gate+Up+SwiGLU + persistent Down `FITQ-128` prefill (`1`). |
| **`VX_HOPPER_PF_HC_CUBLAS`** / **`VX_HOPPER_SEL_ROWS`** | `1` / `1024` | Hopper runtime `cuBLAS` WGMMA routing for Qwen4 HC Q8S prefill (`1`) and QSA prefill selection batch size (`1024`, reducing QSA launch count `4×`). |
| **`VX_HOPPER_Q8_GEMV`** / **`VX_HOPPER_FITQ_HC3`** | `1` / `1` | Hopper streaming `dp4a` `Q8_0` dense GEMV (`1`) and 2-kernel PDL zero-atomic `FITQ-128` HC3 MoE decode pipeline (`1`). |
| **`VX_HOPPER_W3_Q8_V2`** | `1` *(on `sm_90a`)* | Cycle 11b V2 coalesced 128-bit `L1::no_allocate.L2::256B` `Q8_0` GEMV + Hopper `sm_90a` Q8S Hyper-Connection `R=1` FP32 streaming & `R=2..16` INT8 IMMA (`1`=default on `cc==90`, `0`=V1 fallback; fine-grained overrides: `VX_HOPPER_HC_Q8S`, `VX_HOPPER_HC_IMMA`, `VX_HOPPER_Q8_PDL`). |
| **`VX_HOPPER_M5_MOE_2WG`** / **`VX_HOPPER_M5_MOE_BATCH`** | `1` / `1` | Mistral 5 Hopper 2-WG (`256T`, 2 CTAs/SM) MXFP4 MoE QGMMA prefill (`1`) and batched MXFP4 MoE Hopper `C=16` kernel (`1`). |
| **`VX_HOPPER_M5_GDP_WY8`** / **`VX_HOPPER_M5_GDP_WY_PIPE`** | `1` / `1` | Mistral 5 Hopper 192-CTA `dvsplit=8` GDP WY sweep (`1`) and pipelined `dvsplit=4` WY sweep (`1`) for prefill. |
| **`VX_HOPPER_M5_Q8_GEMV`** / **`VX_HOPPER_M5_FUSE_Q8`** | `1` / `1` | Mistral 5 Hopper streaming `Q8_0` GEMV + 924-CTA LM-head argmax (`1`) and fused norm/activation-to-Q8 decode kernels (`1`). |
| **`VX_HOPPER_M5_MOE_R1`** / **`VX_HOPPER_M5_MOE_ATOMIC_R1`** | `0` / `1` | Optional (`1`) SMEM-staged `R=1` MXFP4 MoE Up+ReLU2+Q8 and Down PDL decode kernels (`0` default keeps direct streaming MoE for faster `MTP`/mixed steps; `1` reached `213.30 tok/s` on `M=1` RAW); `VX_HOPPER_M5_MOE_ATOMIC_R1` selects atomic (`1`) vs deterministic serial (`0`) reduction when active. |
| **`VX_HOPPER_M5_PDL`** / **`VX_HOPPER_M5_M1_PDL`** | `1` / `0` | Mistral 5 Hopper PDL (`griddepcontrol`) chaining across `C>=8` / prefill (`1`); `VX_HOPPER_M5_M1_PDL` defaults to `0` (optional `1`) to avoid PDL launch-attribute overhead on short `R=1..7` `M=1`/MTP kernels. |
| **`VX_M5_HOPPER_DENSE_F16`** | `1` *(on `sm_90a`)* | Mistral 5 Hopper pre-dequantized FP16 dense weight shadow pool (`d_dense_f16_pool`) + CUDA-Graph-safe `x_f16_graph` staging for `R>=8` Tensor Core GEMM (`0`=disable; off in `--exact`/deterministic mode; requires `>= 6 GiB` free VRAM headroom; `R<=7` retains compact `Q8_0`). |
| **`VX_M5_HOPPER_Q8_CUBLAS_MIN_R`** / **`VX_M5_HOPPER_R16_CUBLAS`** | `32` / `0` | Minimum batch rows (`>= 16`, default `32`) for Hopper `Q8_0` FP16 dequant Tensor Core prefill when shadow pool is inactive; `VX_M5_HOPPER_R16_CUBLAS=1` opts into FP16 Tensor Core GEMM at `R<=16`. |
| **`VX_HOPPER_DS41_WGMMA`** / **`VX_HOPPER_DS41_LINEAR_WGMMA`** | `1` / `1` | DeepSeek-V4.1 Hopper double-buffered SMEM 2-WG INT8 WGMMA VTQ MoE + `P4B` `coop4` small-M kernels (`1`) and custom WGMMA linear path (`0`=off, `1`=auto, `2`=force custom WGMMA over FP16 GEMM for `M>=64`). |
| **`VX_HOPPER_DS41_CSA2`** / **`VX_HOPPER_DS41_DECODE_V2`** | `1` / `1` | DeepSeek-V4.1 Hopper 227 KiB SMEM `BM=64×BN=128` 2-WG FP16 RS WGMMA CSA2 indexer + sparse attention (`1`) and Hopper V2 decode path (`1`). |
| **`VX_HOPPER_DS41_MHC_TF32`** | `0` | Opt-in (`1`) Hopper TF32 (`mma.m16n8k8`) mHC mix projection for `ds41` prefill (`0` default keeps exact FP32 1-pass for 100% `next=` token parity and higher 16K/32K H200 throughput). |
| **`VX_HOPPER_DS41_L2_PERSIST`** / **`VX_HOPPER_DS41_PDL`** | `1` / `auto` | Graph-safe Hopper `ds41` L2 persistence capped `<= 24 MiB` below H100's 25 MiB half-L2 cliff (`1`), and Hopper `ds41` PDL (`auto`=ON on CUDA Graph capture or `R>=8`, OFF for tiny eager `R==1`; `0`/`1` override). |
| **`VXDS_LAMPORT`** / **`VXDS_PF_SUPER_CHUNK`** | `1` / `auto` | DeepSeek-V4.1 2-rank / 4-rank 128-bit Lamport Zero-Barrier NVLink AllReduce (`lamport2=0ULP` when `VXDS_LL16=1`, `0`=off) and super-chunk prefill size (`auto`: `6144` on H100 `80 GB`, auto-promoted to `16384` on H200 `141 GB` `sm_90` with `>= 120 GiB` total / `>= 16 GiB` free VRAM; `<=0` disables, clamped to `[max_chunk, 32768]`). |
| **`VXDS_RESIDENT_KV_SLOTS`** | `auto` | DeepSeek-V4.1 GPU-resident per-slot CSA2 KV slot count for true `M = B` continuous batching (`auto` via `ds41_select_resident_kv_slots()`, up to `kDs41MaxSlots = 16` without starving `GpuExpertPool`; `1` forces single-resident-slot KV swap path). |

#### Blackwell (`sm_100a` / `sm_103a` / `sm_120a`) Wave 4 & Dense Runtime Controls

| Variable | Default | Description |
|---|---|---|
| **`VX_BW_TMA_REDUCE_ADD`** | *(unset)* | Hardware 1D TMA Reduce-Add Split-K epilogue (`cp.reduce.async.bulk.add`) on `sm_90a/100a/103a/120a` (unset/empty=auto; `0`=off, `1`=on; live FITQ 2.0/NVFP4/MoE dispatch with fail-closed deterministic fallback in strict modes). |
| **`VX_BW_TCGEN05`** | *(unset)* | Policy & synthetic verification switch for datacenter Blackwell `sm_100a`/`sm_103a` `tcgen05`/TMEM GEMM & attention kernels (unset/empty=auto; `0`=off, `1`=on; `kcheck`/policy path, not wired to general serving dispatch). |
| **`VX_BW_PDL`** | *(unset)* | Policy & synthetic verification switch for datacenter Blackwell Programmatic Dependent Launch overlap (unset/empty=auto; `0`=off, `1`=on; `kcheck`/policy path, not wired to general serving dispatch). |
| **`VX_BW_CLC`** | *(unset)* | Policy & synthetic verification switch for Blackwell Cluster Launch Control persistent tile scheduling on `sm_103a` (unset/empty=auto; `0`=off, `1`=on; `kcheck`/policy path, not wired to general serving dispatch). |
| **`VX_BW_ULTRA_K96`** | *(unset)* | Policy & synthetic verification switch for Blackwell Ultra `sm_103a` `K=96` FP4 `tcgen05` MMA path on CUDA 12.9+ / PTX ISA 8.8+ (unset/empty=auto; `0`=off, `1`=on; `kcheck`/policy path, not wired to general serving dispatch). |
| **`BXD_MXFP8_NATIVE`** | `1` | Consumer GeForce `sm_120a` unit-scale UE8M0 (`0x7F7F7F7F`) `MXFP8` `2.00x` GEMM path (`1`=on, `0`=fallback). |
| **`BXD_MXFP8_VTQ_PREFILL`** / **`BXD_MXFP8_VTQ_MIN_M`** | `1` / `257` | Enable `VTQ -> MXFP8` unit-scale prefill bridge on `sm_120a` (`0`=off) and minimum row threshold `M >= 32` (`257` default). |

#### Universal Dense & VLM (`vx dense` / `*-Dense` Forks) Controls

| Variable | Default | Description |
|---|---|---|
| **`VX_PERSISTENT_DECODE`** | `auto` | SM-level single-launch persistent megakernel for VRAM-resident `M=1` `ATXQ`/`VXQ` FFN decode (`auto`=enabled on `sm_80+` for compact `<=T3.0` tiers, `1`=force all tiers, `det`=deterministic down, `0`=legacy multi-kernel; honors `VX_MODE` and Green Context SM partition). |
| **`AXD_ADAPTIVE_DRAFT_K`** | `0` | Opt-in adaptive draft `K` for Dense DFlash2 (`0` default keeps full `B=16` since Dense weight transfer is `B`-invariant for `B<=16`; `1`=opt-in). |
| **`AXD_VOLTA_Q4K_TC_INT8`** | `0` | Opt-in (`1`) Volta `sm_70` `Q4_K` Tensor Core decode path when using INT8 KV cache (`0` keeps parity-safe path with INT8 KV). |
| **`AXD_VOLTA_Q4K_MMQ_INT8`** | `0` | Opt-in (`1`) Volta `sm_70` `Q4_K` MMQ prompt reduction order when using INT8 KV cache (`0` keeps default prompt reduction order). |
| **`AXD_VOLTA_Q4K_DRAFT_TC`** | `1` | Volta `sm_70` `Q4_K` Tensor Core drafter path (`1`=enabled; `0`=keeps FP32 drafter path). |

### 4.8 Platform, Diagnostics & Windows WDDM

| Variable | Default | Description |
|---|---|---|
| **`VX_GREEN_CTX`** | `0` | Opt-in CUDA 12.5+ Green Contexts SM partitioning for auxiliary H2D/promotion/overlap streams via zero-`libcuda` dynamic Driver API (`0`=off, `1`=on, `auto`=enable when supported; fail-safe fallback). |
| **`VX_GREEN_CTX_AUX_SMS`** | `0` | Optional SM count reserved for the auxiliary Green Context partition when `VX_GREEN_CTX` is enabled (`0`=arch minimum quantum: `2` on `sm_7x`, `4` on `sm_8x`, `8` on `sm_90+`). |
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
