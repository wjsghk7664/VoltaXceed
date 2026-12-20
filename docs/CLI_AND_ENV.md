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
| **`vx plan`** | Computes the 3-tier memory ledger (`V`/`VR`/`VRS`), dynamic VRAM budget plan (Rung 1–5), expert residency, hit rate, and startup notice for local or hypothetical hardware.<br>`./build-volta/vx plan <model.gguf> [--ctx 8192] [--slots 8] [--kv f16\|k32\|f32\|k16v8\|i8\|k8v4\|q4] [--notice]`<br>`./build-volta/vx plan <model.gguf> --cards 16,16,32 --ram 128 --ctx 8192` |
| **`vx sim`** | Runs the deterministic planner & budget invariant suite (`CUDA` and `-DVX_CUDA=OFF`).<br>`./build-volta/vx sim` |
| **`vx env`** | Lists all 106 supported public `VX_*` environment variables, defaults, categories, and live values (`VX_API_KEY` redacted), in table or JSON format.<br>`./build-volta/vx env [--json env.json\|-]` |
| **`vx chat`** | Interactive terminal chat directly on V100 GPU(s) or attached to a running `vx serve` daemon.<br>`./build-volta/vx chat <model.gguf> [--drafter mtp.vxd\|@embedded] [--stages auto] [--lang-guard auto] [--no-relax] [--max-tokens 1024] [--no-think]`<br>`./build-volta/vx chat --url http://127.0.0.1:8080/v1` |
| **`vx serve`** | Starts the OpenAI, Anthropic & Ollama-compatible HTTP server (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/v1/models/:id`, `/v1/models/swap`, `/v1/lora`, `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps`, `/`, `/health`, `/metrics`, `/v1/status`).<br>`./build-volta/vx serve <model.gguf> [--drafter mtp.vxd\|@embedded] [--lang-guard auto] [--lora adapter.gguf[:scale]] [--prefix-cache-dir DIR] [--host 127.0.0.1] [--port 8080] [--api-key SECRET] [--stages auto] [--ctx 8192]` |
| **`vx bench`** | Runs single- or multi-request serving benchmarks (`--no-relax` for strict lossless greedy; `--each-item` sweeps each prompt individually with optional per-item `"temperature"` overrides; semicolon-separated `--set "a.json@1;b.json@2,4,8,16" --out "a_out.json;b_out.json"` sweeps multiple prompt sets and concurrency lists on a single loaded server instance; supports `json_schema` / `grammar` / `json_object` items, Best-of-N GOLD peak/median summaries excluding warmup, and up to `--rows 512 --max-save 64` on all-VRAM multi-GPU `TP-EP` setups such as `--stages 0,1,2,3 --parallel tp_ep`; `--backend mock` for GPU-free tests).<br>`./build-volta/vx bench <model.gguf> [--drafter mtp.vxd\|@embedded] --set prompts.json [--each-item] [--n 1,2,4,8] [--slots 16 --rows 64] [--reps 4] [--max-tokens 128] [--no-relax]` |
| **`vx-prefill prefill`** | Standalone TTFT-separated pure prefill benchmark across `1×` GPU or multi-GPU `--stages` (`tp_ep`, `hybrid`, `pp`) with default `hi+lo` or `--opt-in pf_hi`.<br>`./build-volta/vx-prefill prefill <model.gguf> [--stages 0,1,2,3 --parallel auto\|tp_ep\|hybrid\|pp] --prompts p4k.tok,p16k.tok,p32k.tok --max-context 33792 --bench 4` |
| **`vx run`** | Low-level token-ID runner (ASCII comma-separated `.tok` files), reference KL evaluation (`--kl-ref`), and batch-invariance testing.<br>`./build-volta/vx run <model.gguf> --prompts p1.tok [--gen 64] [--bench 128] [--check-invariance]` |
| **`vx gpu-kcheck`** | Verifies dequantization, all 7 KV modes (`f16`, `k32`, `f32`, `k16v8`, `i8`, `k8v4`, `q4` + QJL), GDN, router sync, and GEMV/MoE accuracy across all 44 formats against CPU FP32/FP64 references.<br>`./build-volta/vx gpu-kcheck <model.gguf> [--device 0] [--rows 64] [--timing]` |
| **`vx stage-plan`** / **`vx stage-trial`** | Inspects or benchmarks multi-GPU pipeline layer-split candidates.<br>`./build-volta/vx stage-plan <model.gguf> (--cards 0,1 \| --what-if 16x8,32x8)` |
| **`vx inspect`** | Validates GGUF shard layout, tensor bindings, layer pattern, and byte breakdown.<br>`./build-volta/vx inspect <model.gguf> [--json inspect.json]` |
| **`vx ctl`** | Controls a running `vx serve` daemon (`status`, `sleep`, `wake`, `cancel <id>`, `swap <model.gguf>`, `lora [name scale]`).<br>`./build-volta/vx ctl status [--url http://127.0.0.1:8080]` |
| **`vx pull`** | Pulls curated VoltaXceed GGUF models or DFlash2/DMTP drafters (or any Hugging Face `owner/repo`) with resumable downloads and SHA-256 verification.<br>`./build-volta/vx pull --list`<br>`./build-volta/vx pull qwen4-vtq-5.1bpw --dir ./models/qwen4-vtq51 [--yes] [--check] [--conns 4]` |
| **`vx fetch-mtp`** | Downloads the 31 BF16 MTP drafter tensors (`~5.21 GB`, SHA-256 verified) for `vx-spec convert`.<br>`./build-volta/vx fetch-mtp ./mtp_raw [--yes] [--conns 4]` |

### HTTP Loopback Security (`403` / `415`)
When bound to `127.0.0.1` without `--api-key`, `vx serve` rejects non-loopback `Host` headers (`403`), cross-origin browser `Origin` headers (`403`), and non-JSON `POST` `Content-Type` headers (`415`) to block DNS rebinding and CSRF. Behind Docker UIs (e.g., Open WebUI) or reverse proxies, pass `--api-key <secret>` (or `VX_API_KEY`); for browser apps, also set `--cors-allow-origin <origin>`.

---

## 3. Key CLI Flags

- **`--stages auto`** (or `--stages 0,1,...`, `--split auto|B1,B2,...|CUTS@G0+G1+...`, `--parallel auto|pp|tp_ep|hybrid`, `--stage-link auto|p2p|host`, `--replicas auto|N`): plans single-GPU offloading, full-VRAM `TP+EP` (NVLink or Pure-PCIe Host-L3), `Dual TP+EP` / `Auto-Hybrid` chains, headroom-aware `PP` (with 2-lane concurrent serving), or DP replicas.
- **`--kv f16|k32|f32|k16v8|i8|k8v4|q4|auto`**: runtime KV cache precision (`f16` default on Tier 0 surplus GPUs; `f32` enforced in `--mode exact` / `--mode lossless`; explicit manual `--kv k16v8|i8|k8v4|q4` requires `--mode default` with matching `--opt-in kv_k16v8` / `--opt-in kv_int8` / `--opt-in kv_k8v4` / `--opt-in kv_q4`; `q4` uses pure `sm_70`-safe Hadamard NVFP4 + default-on TurboQuant 1-bit QJL K-cache sidecar; on VRAM-squeezed `--mode default` GPUs, `VX_AUTO_VRAM_PLAN=1` may auto-select `i8`/`q4` at Rung 3–4 unless `--kv f16`, `VX_AUTO_VRAM_PLAN=lossless` / `0`, or `--disable kv_int8` / `--disable kv_q4` is set).
- **`--api-key <key>`** & **`--cors-allow-origin <origin>`**: Bearer/API-key auth and CORS origin allowlist.
- **`--expert-ram-gb <GB>`** & **`--expert-vram-gb <GB>`**: caps pinned host RAM pool or GPU VRAM expert cache (`-1` = auto).
- **`--max-context <tokens>`** (or `--ctx <tokens>`): per-slot max context (`VX_AUTO_MAX_CONTEXT=1` clamps automatically to VRAM).
- **`--mode default|exact|lossless|reproducible|fast`** (or `VX_MODE`): selects a runtime precision/acceleration bundle (`lossless` enforces `f32` KV with zero lossy kernels while admitting lossless `VTQ`/`FITQ` `dense2` + strict `DFlash2`; `fast` bundles `pf_hi`, `pf_far`, `pf_lastdead`, and `relax 0.30/0.10` while keeping every individual flag overridable).
- **`--no-relax`**, **`--relax <R>`**, **`--relax-prose <R>`**, **`--route-tau <T>`**, **`--pf-far-topk <K>`**, **`--pf-far-near <N>`**, **`--pf-lastdead 0|1`**, **`--disable <name>`**, **`--opt-in <feature>`**: fine-grained individual controls over precision/lossy entries (including `--opt-in hobbit` for mixed-precision Q4_0 shadow expert offloading on high-bit >5 bpw models; see [PRECISION_MODES.md](PRECISION_MODES.md)).
- **`--temperature <T>`** (`0.7`), **`--top-p <P>`** (`0.95`), **`--top-k <K>`** (`20`), **`--min-p <P>`** (`0.05`), **`--top-nsigma <S>`**, **`--xtc-probability <P>`**, **`--xtc-threshold <T>`**, **`--repeat-penalty <R>`**, **`--dry-multiplier <M>`**, **`--no-async-overlap`**: default sampling parameters for `vx serve`/`vx chat`, Top-N-Sigma / exact lossless XTC samplers, repetition/DRY penalties, and async CPU delivery overlap control.
- **`--lang-guard off|auto|force|auto-ko-only|force-ko-only|auto-en|force-en|auto-latin|force-latin`**, **`--lang-profile ko-en|ko|en|latin`**, **`--ban-mask <file>`**, & **`--ko-en-penalty off|auto|<val>`**: prompt-aware script guard that masks foreign-script tokens across both target and speculative drafter heads (`ko-en` default: keeps Korean Hangul + English/Latin + code/math/emoji while banning CJK/Kana/Cyrillic/Arabic/Thai/Indic/Hebrew/Vietnamese; `ko` / `ko-only`: opt-in pure Korean chat mode that also bans English/Latin letters — in `auto` mode, chat-template role headers `system`/`user`/`assistant`/`tool` after `<|im_start|>` are ignored and prompts containing English/code automatically disarm the guard; `latin`: bans Hangul + CJK/non-Latin while allowing Western European accents; `en`: strict English/code/math, also banning Hangul and European accented Latin letters). `--ko-en-penalty` adds a soft logit penalty (default `1.5` when `auto`/`on`, or any `[0, 10]` float; also per-request `vx_ko_en_penalty`) on generic English prose words strictly during Korean conversations without banning acronyms/technical terms, cleanly unified with `LangGuardProfile`. In `auto` mode, pasted CJK fullwidth punctuation stays banned in output without disarming `auto`. Setting `--lang-profile en|latin` (or `--lang-guard auto-en|force-en`) also automatically prefers the pure-English 64K draft vocabularies (`assets/qwen4_en_vocab64k_ids.txt`, `assets/qwen38fn_en_vocab64k_ids.txt`, `99.86%` EN coverage). Under `--no-relax`, lossless parity is defined against the same guard-masked target distribution.
- **`--prefix-cache-dir <dir>`**, **`--prefix-cache-ram <MB>`**, & **`--prefix-cache-max-gb <GB>`**: enables HiCache L2 Host RAM demotion and L3 NVMe persistent `.vxp` radix prefix checkpoints across server restarts with automatic model/KV compatibility hashing.
- **`--lora <adapter.gguf>[:scale]`** (repeatable) & **`/v1/lora`**: attaches one or more llama.cpp-format GGUF LoRA adapters to dense layers at runtime with zero overhead when unused and graph-safe hot-scaling via `GET`/`POST /v1/lora` or `vx ctl lora`.
- **`--track-opt s3:...`**: offloading policy options (e.g., `s3:auto_policy=2;cpus=0-7;policy=waterfill`).

---

## 4. Public Environment Variables

Run `./build-volta/vx env [--json -]` to inspect this exact 119-variable public registry (`src/core/env_registry.h`) along with live process overrides (`VX_API_KEY` is redacted automatically).

| Variable | Default | Description |
|---|---|---|
| **`VX_MODE`** | `default` | Default runtime precision/acceleration mode preset (`default`, `exact`, `lossless`, `reproducible`, `fast`) when `--mode` is omitted on the CLI. |
| **`VX_DEFAULT_RELAX`** | `1` | `0` disables default-on greedy `relax` (`--no-relax`); non-zero keeps `R=0.30, prose=0.10` in unshaped greedy `default` mode. |
| **`VX_ADAPTIVE_RELAX`** | `1` | Per-request adaptive variable relaxed acceptance in unshaped greedy relaxed mode (auto-bypasses to `0.0` at `>= 0.76` exact hit, tightens over `[0.68, 0.76)`, backs off on persistent post-relax next-window collapse `>= 0.68` / `0.85` across `>= 4` samples, probes every 8 bypass windows; never looser than `base_r`; `0` keeps static `base_r`). |
| **`VX_ROUTE_TAU`** | `0` | Dynamic MoE routing gate weight threshold (`w_k < tau * sum(w)`, top-1 preserved, no renormalisation; `0` = off; rejected in `exact`/`lossless`/`reproducible`; overridden by `--route-tau`). |
| **`VX_PF_FAR_TOPK`** / **`VX_PF_FAR_KEEP`** | *(auto)* | Far-context prefill MoE top-k and protected near-tail token count when `pf_far` is active (`0` disables far pruning; overridden by `--pf-far-topk` / `--pf-far-near`). |
| **`VX_PF_LASTDEAD`** | `1` | Skips unused non-logit rows on the terminal prefill layer (`1` enabled by default in `default`/`fast` mode; `0` disables or override via `--pf-lastdead 0`). |
| **`VX_LANG_GUARD`** / **`VX_LANG_PROFILE`** / **`VX_BAN_MASK`** / **`VX_KO_EN_PENALTY`** | `off` / `ko-en` / *(unset)* / `0` | Environment equivalents of `--lang-guard off\|auto\|force\|auto-ko-only\|force-ko-only\|auto-en\|force-en`, `--lang-profile ko-en\|ko\|en\|latin`, `--ban-mask <file>`, and `--ko-en-penalty off\|auto\|<val>` (applied cleanly to both target and speculative drafter heads; `en`/`latin` also prefers `*_en_vocab64k_ids.txt`). |
| **`VX_KV_DTYPE`** / **`VX_KV_QJL`** | `f16` (`exact`: `f32`) / `1` | Runtime KV cache precision (`f16`, `k32`, `f32`, `k16v8`, `i8`, `k8v4`, `q4`, `auto`) and TurboQuant 1-bit QJL K-cache sidecar for `KvMode::Q4` (`1` default, `0` disables). |
| **`VX_KV_RAM`** / **`VX_KV_RAM_PAGES`** | `1` / `0` | Lossless active `KvTier::Ram` pinned host RAM spillover when pinned `--ctx` exceeds VRAM (`VX_KV_RAM=0` disables; `VX_KV_RAM_PAGES` sets an explicit RAM page pool size, `0` = auto; zero overhead when `n_ram_pages == 0`). |
| **`VX_API_KEY`** | *(unset)* | Bearer / `x-api-key` authentication token for `vx serve` HTTP endpoints (redacted in `vx env` output). |
| **`VX_AUTO_TP_EP`** | `1` | Automatic `TP+EP`, `Dual TP+EP`, and `Hybrid` selection under `--stages auto --parallel auto` (`0` = stay on `PP`). |
| **`VX_PARALLEL_MODE`** | `auto` | Default multi-GPU parallel mode override (`auto`, `pp`, `tp_ep`, `hybrid`). |
| **`VX_PP_LANES`** | `1` *(auto-probed)* | Async 2-lane `PP` concurrent serving (`0` = disable; OFF in `reproducible`/`exact`). |
| **`VX_L1_PW`** | `auto` | Multi-GPU L1 Pipeline Wavefront overlap (`0` = serialized stages, `1` = overlapped wavefront). |
| **`VX_TP_LL16`** | `1` | Verified-NVLink LL16 low-latency AllReduce for `TP+EP` decode windows (`0` falls back to the legacy AllReduce path). |
| **`VX_VTQ_LL16_EAGER`** / **`VX_VTQ_LL16_3PEER`** | `1` / `1` | Enables eager peer-read (`256`-thread) and dedicated 3-peer-warp (`288`-thread, requires `VX_VTQ_LL16_EAGER=1`) NVLink2 `LL16` `SS4` AllReduce on verified 4-GPU full-mesh `TP+EP` cliques (`H = 2048`; `VX_VTQ_LL16_3PEER=0` selects `256`-thread eager `LL16`, `VX_VTQ_LL16_EAGER=0` selects baseline `LL16`). |
| **`VX_LL16_RSAG`** / **`VX_LL16_RSAG_CTAS`** | `1` / `128` | Fence-free 2-phase FP16 Reduce-Scatter + AllGather NVLink2 `LL16` `SS4` AllReduce for high-batch `R >= 64` windows on verified 4-GPU `TP+EP` cliques in `default` mode (`VX_LL16_RSAG=0` falls back to 3-peer `LL16`; `VX_LL16_RSAG_CTAS` caps active CTAs across `R = 64..512`). |
| **`VX_TP_HOST_FP16`** | `auto` | Pure-PCIe Host-L3 AllReduce wire precision (`auto` = `1` [FP16 D2H/H2D wire with F16C FP32 host accumulation] in `default` mode, `0` [FP32 wire] in `exact`/`reproducible`/batch-invariant/verify modes; `0` = force FP32 wire; `1` = force FP16 wire; `2` = FP16 D2H / FP32 H2D). |
| **`VX_DENSE_Q8S`** | `1` (`sm_70`) | Enables Volta `sm_70` global dense `Q8S` lane-repacked GEMV weights (`0` keeps raw `Q8_0` layout). |
| **`VX_FITQ_SP`** | `1` (`sm_70`) | Enables Volta `sm_70` `FITQ-SP` split-plane zero-SMEM MoE routed-expert kernels (`0` falls back to canonical SMEM kernels). |
| **`VX_VTQ_DIRECT_GU`** / **`VX_VTQ_DIRECT_DN`** | `2` / `2` (`sm_70`) | Enables Volta `sm_70` direct `VTQ_T2..T5` MoE `gate`/`up` and `down` kernels across 128-column / 8-row geometries (`H % 128 == 0`, `n_ff % 8 == 0`) and `R = 1..512` (`kMaxCells = 5120`; `2` = register codebook LUT default, `1` = shared-memory LUT, `0` = fall back to generic `VTQ` quadpair kernels). |
| **`VX_VTQ_PREP_ONCE`** | `1` (`sm_70`) | Enables single-pass `float4` HiLo activation packing (`vtq_q8_prep_kernel`) for `Q8_0`/`Q8S` `L1X` decode GEMV (`K` in `{512, 1024, 2048}`, `1 <= R <= 16`; `0` falls back to generic `prep_x_packed`). |
| **`VX_VTQ_HC_REDUCE`** | `4` (`sm_70`) | Bitmask (`1\|2\|4` for `NP = 1, 2, 4`) enabling fused non-atomic HC workspace reduction + HiLo `t320` packing at `H == 2048` (`4` enables `NP = 4` for `9 <= R <= 16`; `0` disables). |
| **`VX_VTQ_HC_MT`** / **`VX_HC_MT_HI`** | `1` / `1` (`sm_70`) | Multi-token `8`-tokens-per-MMA L2-resident Volta Tensor Core Hyper-Connection kernel for `R > 16` (`VX_VTQ_HC_MT=0` falls back to legacy HC; `VX_HC_MT_HI=1` uses 1-pass `Hi`-only FP16 Tensor Core accumulation in `default` mode, while `0` or `exact`/`reproducible` uses 2-pass `HiLo`). |
| **`VX_PF_HI_DENSE64`** | `1` (`sm_70`) | Automatically enables 1-pass `pf_gemm_hi` on dense projections (`nrows < 32768`) for high-batch `R >= 64` decode windows in `default` mode (`0` keeps 2-pass `HiLo`). |
| **`VX_BUCKETS_POW2`** | `0` | Uses power-of-2 CUDA Graph decode window buckets above `R = 16` (`32, 64, 128, 256, 512`) to accelerate startup graph capture for high-slot serving (`0` keeps fine-grained `16`/`32`-step buckets). |
| **`VX_VTQ_LOCAL_SPLIT`** | `3` (`sm_70`) | Bitmask (`1` = `Q8S`, `2` = `Q8_0`, `3` = both, `0` = off) enabling intra-CTA 4-warp `K`-split Volta Tensor Core decode GEMV when `S == 4`. |
| **`VX_VTQ_GDN_STAGE4`** | `1` | Enables 4-row `float4` warp-staged GDN tree recurrence step for single- and multi-request `kd = vd = 128` windows (`0` falls back to 1-row `w8`). |
| **`VX_CUBLAS_LIB`** | *(auto-detect)* | Explicit path to `libcublas.so.12` for dense prefill GEMM. |
| **`VX_DRAFTER`** / **`VX_POPULARITY`** / **`VX_POP_AUTOCACHE`** / **`VX_ASSETS_DIR`** | *(auto-detect)* / *(auto)* / `1` / *(auto)* | Override paths to `.vxd` / `@embedded` MTP drafter, expert popularity profile, auto-persisted popularity disk cache (`0` disables), or relocated `assets/` directory. |
| **`VX_GRAMMAR_JUMP`** | `1` | Lossless multi-token DFA grammar/tool-call jump-forward across DFlash2, DMTP, and `--no-drafter` (`0` = disable). |
| **`VX_SUFFIX_DRAFT`** / **`VX_SUFFIX_CROSS_REQ`** | `1` / `1` | Lossless Suffix Decoding 2.0 history continuation drafting and 256K O(1) cross-request shared suffix pool (`0` = disable or isolate per-request). |
| **`VX_DFLASH2_MODEL`** / **`VX_DFLASH2_VOCAB`** / **`VX_DFLASH2_DEVICE`** / **`VX_DFLASH2_DEVICE2`** | *(unset)* | Auxiliary DFlash2/DMTP model directory, compact 64K–128K vocab file (auto-discovers bundled `128K` `qwen4_enko_vocab128k_ids.txt` / `qwen38fn_enko_vocab128k_ids.txt` relative to `assets/` or the executable install prefix when unset), primary V100 device index (or comma-separated multi-replica device pool) for `4+1` / `4+0` / `2×[2+1]` drafting, and optional secondary V100 device index for dual-drafter (`4+2`) asynchronous `DFlash2` bonus-token lookahead. |
| **`VX_DFLASH2_BLOCK`** | `16` *(or `config.json`)* | Overrides the `DFlash2`/`DMTP` speculative draft block size `B` in `[2, 16]` (defaults to `config.json` `block_size` when present, or `16` for `DFlash2` and `8` for legacy unannotated `DMTP`). |
| **`VX_DFLASH2_SOLO_LOOKAHEAD`** | `auto` | Speculative `worker0` bonus-token lookahead (`auto`: automatically enabled when `VX_DFLASH2_DEVICE2` is active and `slots == 1`; `1` = force on, `0` = explicitly disable). |
| **`VX_DFLASH2_WORKER_CPU`** / **`VX_DFLASH2_WORKER2_CPU`** | *(auto-NUMA)* | Optional physical CPU core IDs pinning `DFlash2`/`DMTP` `worker0` and `worker2` threads (auto-binds to each draft GPU's local NUMA node when unset). |
| **`VX_DFLASH2_S4_PREFILL`** | `1` | Captures 5-layer DFlash2/DMTP taps (`L5/15/25/35/45` Flash-Next; `L20/24/28/32/36` Qwen4-35B-A3B) directly inside S4 chunked prefill. |
| **`VX_DFLASH2_TAP_MODE`** / **`VX_DFLASH2_TAP_LAYERS`** | *(auto)* | Override DFlash2/DMTP tap extraction mode (`attn_mix`\|`mixed`\|`1` vs `hc4_mean`\|`hc4`\|`0`; default auto from drafter `config.json`, or `attn_mix` for `H=2048` Qwen4 and `hc4_mean`/`wide_res_readout` for `H=2560` Flash-Next and `H=3072` Mistral 5) and exact 5 comma-separated, strictly ascending 0-based target body layer indices in `[0, n_layer)` (e.g., `20,24,28,32,36` for Qwen4 `attn_mix`, `5,15,25,35,45` for Flash-Next `hc4_mean`, or `4,12,20,28,36` for Mistral 5 `H=3072`; trailing `nextn` indices are rejected). |
| **`VX_DFLASH2_ZFULL`** | `0` | Opt-in exact compact-vocab (64K–128K) partition logsumexp normalization in DFlash2/DMTP top-k (`0` keeps fast top-16 normalization). |
| **`VX_DFLASH2_Q8`** / **`VX_DFLASH2_Q4`** | `1` / `auto` | Runtime `Q8_0` and `Q4_1` quantization modes for `DFlash2`/`DMTP` drafter weights (`VX_DFLASH2_Q4=auto` enables `Q4=2` on squeezed single-GPU offload cards when `VX_DFLASH2_Q8!=0`; `0` = off, `1` = head, `2` = all, `3` = head+mlp, `4` = mlp, `5` = mlp+attn+fc). |
| **`VX_DFLASH2_HOST_EMB`** / **`VX_DFLASH2_HOST_CB`** | `auto` / `auto` | Keep `DFlash2`/`DMTP` `token_embd` table and selector codebooks in zero-copy pinned host RAM to save ~`720 MB` VRAM (`auto` enables when model+overhead exceeds card VRAM; `0` = VRAM, `1` = host). |
| **`VX_DFLASH2_OFFLOAD_ADAPT`** / **`VX_DMTP_BUCKET_COST`** | `1` / *(auto)* | Offload-aware `DmtpBucketEwma` verify-bucket latency scaling when expert VRAM residency `< 0.99` (always bypassed on All-VRAM; `0` disables) and optional comma-separated manual bucket latency priors (`R=2,3,4,8,12,16`, ms). |
| **`VX_DFLASH2_PRE_SUFFIX`** | `1` | Pre-`DFlash2` lossless Suffix Decoding 2.0 fast bypass before invoking the drafter (`0` = off, `1` = intra-request history only, `2` = intra-request + cross-request shared pool). |
| **`VX_DMTP_BATCH_MIN_CAP`** | `4` (`3` Qwen4) | Per-request draft budget below which multi-slot DMTP automatically falls back to Native MTP with zero overhead (`4` for Flash-Next `N >= 4`; `3` for Qwen4 `H=2048` so `N = 4` enters batched `DMTP-v4` / `DMTP-v3` at `R = 16`). |
| **`VX_DMTP_MIN_T1_P`** / **`VX_DMTP_MIN_T1_P_RELAX`** | `0.55` (`0.45` Qwen4) / `0.40` | Native MTP `T1` confidence threshold below which DMTP defers to sequential MTP passes. |
| **`VX_DMTP_TREE`** | `1` | Free-slot Top-2 sibling branching inside unused verify-bucket slots (`0` = off, `1` = all modes, `2` = strict only). |
| **`VX_DMTP_EWMA`** | `1` | Online spike-winsorized verify-bucket latency EWMA tracker for `R = 2/3/4/8/12/16` (`0` = static cost priors). |
| **`VX_DMTP_D2D`** | `1` | Direct HBM2 device-to-device tap staging for `4+0` co-resident DMTP (`0` forces pinned host staging). |
| **`VX_P15_L1X_Q8`** / **`VX_P15_L1X_Q8_MIN_R`** | `1` (`sm_70`) / `9` | Enables coalesced `Q8_0` 22-bit Volta Tensor Core decode GEMV (`l1x_q8_tc2_kernel`) when a single kernel launch carries `min_r <= R <= 16` rows (`128 <= K <= 6144` multiple of `128`, `M >= 256` multiple of `32`). In default decode, the shape-matching `R = 12` / `R = 16` buckets qualify (larger batched windows `R >= 17` such as `C=4..C=16` dispatch to single-read HMMA `pf_gemm_hilo` via `VX_DENSE_R_GEMM=1` when `>= 512 MiB` VRAM is free). Requires `--mode default`, `!sel.verify` (`vx-spec check` / `exact` / `reproducible` bypass automatically), and non-batch-invariant execution. |
| **`VX_FUSED_HEAD_ARGMAX`** | `1` (`sm_70`) | Fuses `lm_head` Volta `sm_70` `m8n8k4` GEMV with per-CTA partial argmax across `R = 2..16` (eliminates separate HBM2 logits readback pass in both single-GPU and 4-GPU TP+EP distributed argmax; `0` disables; automatically bypassed in `exact`/`lossless`/`reproducible`/`verify`, with active `--lang-guard`/`--ban-mask`, padded vocab masking, or LoRA on `lm_head`). |
| **`VX_P15_RTBF16`** / **`VX_P15_RTBF16_MIN_R`** / **`VX_P15_RTBF16_ALL`** | `1` (`sm_70`) / `9` / `0` | Enables `BF16` 22-bit Volta Tensor Core decode GEMV (`router_fp16_hilo_kernel<IS_BF16=true>`) when a single kernel launch carries `min_r <= R <= 16` rows (default decode hits `R = 12` / `R = 16`; `R >= 17` uses HMMA `pf_gemm_hilo` when `VX_DENSE_R_GEMM=1`), with `K == 2048` and `512 <= M0 <= 640` (`M0 % 32 == 0`) by default to avoid concurrent `sh_st` contention (`VX_P15_RTBF16_ALL=1` lifts the `M0 >= 512` lower bound while keeping `K == 2048` and `M0 <= 640`). Requires `--mode default`, `!sel.verify`, and non-batch-invariant execution. |
| **`VX_CPU_ISA`** | `auto` (`avx2`) | Host CPU expert kernel ISA (`avx2`, `scalar`, or opt-in `avxvnni`, `avx512vnni`, `avx512`). |
| **`VX_FITQ_CPU_I8`** | `0` | Opt-in AVX2 INT8 (`VPSIGNB`+`VPMADDUBSW`+`VPMADDWD`) CPU expert lane for `FITQ` (`58..63`) and `VTQ` (`64..69`, canonical and Quadpair) MoE offload models in `--mode default` (`0` default uses exact FP32 activations, which measured faster and higher-`E[τ]` on non-VNNI AVX2 offload; automatically disabled in `exact`/`lossless`/`reproducible`, with `cpu_act=f32`, or `--disable cpu-act-q8`). |
| **`VX_S3`** / **`VX_S3_CROSS_NUMA`** | *(empty)* / `0` | Offloading track options and NUMA worker locality (`0` = primary local NUMA node). |
| **`VX_S3_EVICT`** / **`VX_S3_LRFU_LAMBDA`** / **`VX_S3_PF_REUSE`** / **`VX_S3_AUTO_GROW`** / **`VX_S3_SLOT_LEND`** | `s3fifo` / `0.02` / `1` / `1` / `1` | S3 VRAM L1 expert cache eviction policy (`s3fifo`\|`lrfu`\|`lfu`\|`clock`), LRFU exponential decay constant, S4 prefill cache reuse (`warm_from_prefill`), dynamic post-capture `grow=64` expansion, and idle request-slot / KV-tail VRAM lending (`0` disables each). |
| **`VX_PF_SHORT_MAX`** | *(auto)* | Prompt length threshold switching from `CertainChain` decode-graph prefill to S4 chunked prefill in `default` mode. |
| **`VX_PAGED_KV`** / **`VX_RADIX_CACHE`** | `1` | 64-token physical KV paging and Copy-on-Write radix prefix caching (`0` = disable). |
| **`VX_PREFIX_CACHE_DIR`** / **`VX_PREFIX_CACHE_RAM_MB`** / **`VX_HICACHE_RAM_MB`** / **`VX_PREFIX_CACHE_MAX_GB`** | *(unset)* / `auto` / `auto` / `16` | HiCache L2 Host RAM demotion budget (`MB`, `auto` = `min(4 GiB, avail/4)`, `0` = off; `VX_HICACHE_RAM_MB` is an alias) and L3 NVMe persistent `.vxp` prefix cache directory & disk quota (`GB`, LRU file eviction). |
| **`VX_PREFILL_INTERLEAVE`** / **`VX_ASYNC_OVERLAP`** | `1` / `1` | Interleaves long-prompt prefill chunks with active decode requests, and overlaps CPU detokenization & HTTP/SSE streaming delivery asynchronously (`0` = disable; `VX_ASYNC_OVERLAP` OFF in `reproducible`). |
| **`VX_AUTO_KV_BUDGET`** / **`VX_AUTO_VRAM_PLAN`** | `1` / `1` | Sizes default serving slots/context via attention HBM + offloading slope solver (`VX_AUTO_KV_BUDGET=0` = static defaults) and runs the dynamic VRAM Pareto budget planner in `--mode default` (`1` = full Rung 1–5: Tier 0 surplus GPUs untouched at Rung 0 FP16 KV; VRAM-squeezed GPUs step through lossless drafter `host_emb`/`host_cb`/`Q4`/`64K` & 1-buf prefill and, when needed for S3 expert headroom, Rung 3–5 `Int8`/`Q4` KV & `Q5_K`/`Q4_K`/`Q6_K` dense/head requantization reported in the startup notice; `lossless` = lossless levers only, never auto-selecting `Int8`/`Q4` KV or dense/head RQ; `0` = disabled; `--disable kv_int8` / `--disable kv_q4` / `--disable dense_rq` / `--disable head_rq` / `--kv f16` block specific rungs; `--mode exact`, `--mode lossless`, and `--mode reproducible` always stay at Tier 0). |
| **`VX_DENSE_RQ`** / **`VX_HEAD_RQ`** | *(unset)* | Manual opt-in load-time dense projection and output `lm_head` requantization target formats (e.g. `q4_k`, `iq4_nl`, `q5_k`, `q6_k`; requires `--mode default`, rejected in `exact`/`lossless`/`reproducible`; empty = auto via `VX_AUTO_VRAM_PLAN=1` Rung 5 on VRAM-squeezed GPUs, or off on Tier 0 surplus / `VX_AUTO_VRAM_PLAN=lossless` / `0`). |
| **`VX_STARTUP_TRIAL`** / **`VX_ONLINE_REPLAN`** | `auto` / `1` | Cached startup micro-trials and `20%` EWMA drift replanning (OFF in `reproducible`/`exact`). |
| **`VX_FAST_LOAD`** / **`VX_MMAP_PREFETCH`** | `1` | Parallel NUMA shard prefetching and weight upload (`0` = disable). |
| **`VX_PROBE_CACHE_DIR`** | `~/.cache/voltaxceed` | Directory storing hardware probe and autotune caches. |
| **`VX_SIM_VRAM_GB`** / **`VX_SIM_LINK_GBS`** | *(unset)* | Simulated per-card VRAM or PCIe link speed overrides for planner testing. |
| **`VX_M5_EP_AUX`** / **`VX_M5_EP_AUX_EXPS`** / **`VX_M5_PP_HYBRID`** | `auto` / `auto` (`112`/`192`) / `0` | Mistral 5 hybrid `K× PCIe + N× NVLink` topology controls: Asymmetric `TP(N)-NVLink + EP(N+K)-Asym` (`auto` enables on verified cliques such as `5×` `4+1` and `6×` `4+2` when 100% resident trunk experts fit and transparently falls back to standard `TP+EP` S3 offload otherwise; `1` forces, `0` disables), total routed-expert count across PCIe auxiliary co-processor(s) (`112` on `5× 4+1`, `192` on `6× 4+2` for `512E`, auto-rebalanced for tighter or heterogeneous VRAM), and opt-in legacy `1+(W-1)` PP-Hybrid (`VX_M5_PP_HYBRID=1` when `K=1`). |
| **`VX_M5_P2P`** / **`VX_M5_LL128`** / **`VX_M5_GRAPH`** / **`VX_M5_FUSED_MTP`** / **`VX_M5_ROUTER_F32`** | `auto` / `1` / `1` / `1` / `0` | Mistral 5 transport & kernel controls: PCIe P2P override (`auto` disables unsafe PCIe P2P on strict-IOMMU Linux hosts; `0` disables, `1` forces), 4-GPU NVLink2 `LL128_BF16` AllReduce (`0` uses `LL8_BF16`), CUDA Graph capture (`0` disables; OFF in `exact`), 1-Graph GPU-fused MTP draft+verify (`0` disables for fused vs unfused verification), and FP32 router GEMV opt-out (`1` forces FP32). |
| **`VX_M5_CPU_MOE`** / **`VX_M5_CPU_THREADS`** / **`VX_M5_DYN_CACHE`** / **`VX_M5_PREFILL_CPU_PCT`** / **`VX_M5_THP`** | `1` / `auto` / `1` / `auto` / `0` | Mistral 5 S3 offload controls: AVX2+FMA CPU MoE executor (`0` disables), physical-core worker thread count (`auto` spans sockets up to `64`), background async LFU/LRU dynamic VRAM cache (`0` disables; OFF in `exact`/`reproducible`), CPU percentage cap (`0..100`, `auto` scales by topology & CPU cores: `74%` on `1×` / `60%` on `2×+` at `60` cores) during hybrid S3 prefill, and opt-in Linux `MADV_HUGEPAGE` (`0` default avoids compaction stalls). |

> **Note on Internal `VX_*` Knobs**: The variables listed above form the supported public configuration surface. Undocumented `VX_*` diagnostic, ablation, and micro-benchmark variables in the source tree are internal development knobs subject to change or removal without notice.
