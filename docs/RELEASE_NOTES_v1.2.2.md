# CUDAXceed v1.2.2 Release Notes — Native Gemma 4 MoE FITQ 1.0 Serving (`VoltaXceed#83`) & Mistral 5 `vtq_mod` Paged/Hybrid VRAM+RAM KV (`VoltaXceed#84`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.2.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.2.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.2.ja.md">日本語</a>
</p>

**CUDAXceed v1.2.2** is a targeted feature and real-silicon fix patch release addressing **`VoltaXceed #83`** (end-to-end native FITQ 1.0 `.fitq` serving for Gemma 4 MoE 26B-A4B across single-GPU and multi-GPU TP+EP) and **`VoltaXceed #84`** (64-token Paged/Hybrid VRAM+RAM KV cache for Mistral 5 `vtq_mod` long-context serving up to 512K on 16 GB cards without sacrificing short-prompt prefill throughput or expert VRAM residency), backed by new permanent host/GPU regression gates (`163/163` hardening checks) and a 3-round bounded Codex (`gpt-6.3-astra`) review + stream-ordering hardening pass (`P0=0 · P1=0`).

---

## 1. Release Highlights

### 1.1 Native Gemma 4 MoE FITQ 1.0 (`.fitq`) Serving (`VoltaXceed #83`)

- **Accurate MoE vs. Dense FITQ Dispatch (`src/dense/cli/axd_main.cpp`, `src/dense/cli/bundle_hub.cpp`, `src/dense/fitq/fitq_dense_model.cpp`, `src/gguf/gguf.cpp`)**:
  - Updated `is_dense_model_path()` and `bind_dense_fitq()` to inspect `meta.model` (including nested `config.text_config`), `moe=true`, `num_experts > 1`, and expert tensor roles/names so Gemma 4 MoE `.fitq` containers always route to the MoE engine instead of silently misrouting to the Dense backend.
  - Updated `ModelFiles::open()` to unwrap nested `meta.model.config.text_config` cleanly into canonical `general.architecture=gemma4` hyperparameters.
- **Full Gemma 4 MoE FITQ 1.0 Model Binding & Byte Accounting (`src/model/gemma4.cpp`)**:
  - Implemented `bind_gemma4_fitq()` with untied `lm_head.weight` detection, ignored vision-tower byte accounting (excluded from dense weight budget while preserved in total container bytes for `0` spurious `vx inspect` warnings), and required-tensor validation (permitting `v_proj` omission strictly when `!is_swa && hp.attention_k_eq_v`).
- **Native Single-GPU & Multi-GPU TP+EP FITQ 1.0 Execution (`src/gemma4/gemma4_engine.cu`, `src/gemma4/gemma4_kernels.{cuh,cu}`, `src/mistral5/mistral5_fitq1.cu`)**:
  - Added GPU `launch_g4_embed_lookup_fitq1_int8row()` for `Int8Row` embeddings (supporting `Exact`, `Int8Row`, and unrotated `Plain8` embeddings while failing closed on unsupported embedding kinds).
  - Replaced the unconditional routed-expert `vx::fail(...)` placeholder and single-GPU restriction with full FITQ 1.0 routed-expert execution (both fused `gate_up` and split `gate`+`up`, plus `down`, with Tier 1 Static VRAM, Tier 2 LRU cache, and Tier 3 CPU fallback) and load-time rotation bounds validation (`rot_out <= 128`, `rot_in <= 4096`).
  - Added `launch_g4_row_amax_f32()`, `launch_g4_quantize_a8_with_amax()`, and `run_linear_tp_ksharded()` with stream-ordered `cudaMemcpyAsync(..., rc.stream)` + event sync so multi-GPU TP K-sharded FITQ 1.0 A8 linears (`o_proj`, `mlp.down_proj`) MAX-AllReduce per-row `amax` across ranks and match single-GPU A8 quantization scaling identically.

### 1.2 Mistral 5 `vtq_mod` 64-Token Paged/Hybrid VRAM+RAM KV Cache (`VoltaXceed #84`)

- **Hot VRAM Pages + Zero-Copy Mapped Pinned Host RAM Overflow (`src/mistral5/vtq_mod/{mistral5_engine.h,mistral5_engine_impl.cuh,mistral5_engine_load.cu,mistral5_engine_decode.cu,mistral5_engine_spec.cu,mistral5_engine.cu,mistral5_kernels.{cuh,cu},mistral5_backend.cpp,mistral5_pp_plan.h,mistral5_pp_worker.cu}`)**:
  - Implemented 64-token paged KV pooling across VRAM hot pages and `cudaHostAlloc(Portable|Mapped)` zero-copy host RAM overflow pages for both trunk MQA layers and Native MTP (`d_kv_k`, `d_kv_v`, scales, `d_idx_k`, and MTP KV views), keeping hot/recent pages in VRAM so short/medium prompts run at full VRAM speed while long contexts (256K/512K) spill losslessly to pinned RAM and return freed VRAM directly to automatic expert residency.
  - Added full CLI and environment variable parity matching the generic engine:
    - `--kv-ram[=auto|0|1]` / `VX_KV_RAM` (`auto` enables hybrid VRAM+RAM when needed; `0` forces monolithic VRAM; `1` forces hybrid with lean hot VRAM ring)
    - `VX_KV_POOL_PAGES` (explicit VRAM page count; `0` selects pure `[KV-RAM]`)
    - `VX_KV_RAM_PAGES` (explicit pinned host RAM page count)
    - `VX_KV_BUDGET_MB` (explicit VRAM KV budget in MiB)
  - Capped transient DSA score table allocation (`d_idx_scores`) at `64.0 MiB` via row slicing (`slice=64` at 256K, `slice=32` at 512K) to avoid multi-gigabyte scratch spikes at long context.
- **Concurrency, Speculative Rollback, Remote PP & Capacity Safety**:
  - Added `std::mutex kv_pool_mu` serializing `ensure_kv_pages()` and `release_kv_pages()`, RAII-safe `h_bt`/`d_bt` registration prior to `kv_pool.init()`, immediate speculative-rollback release of rejected tail KV pages past `ceil(sm.pos / 64)` across local and remote PP commits, `EngineInfo::has_remote_pp` gating of snapshots/radix cache under remote PP, strict `end_pos <= cfg.max_context` rejection in `ensure_kv_pages()`, and strict init-time failure whenever allocated VRAM+RAM pages cannot satisfy an explicit `--ctx` or remote PP assignment.

### 1.3 Permanent Regression Tests & 12-Fork Ecosystem Alignment

- Added Suites #10 (`#83` Gemma 4 MoE FITQ 1.0 routing, genuine Dense FITQ 1.0 binding, `Int8Row`/untied head, SWA vs. global `k_eq_v` `v_proj` validation, and vision byte accounting) and #11 (`#84` `--kv-ram` CLI/env parsing and hybrid KV VRAM planner invariants) to `tests/realworld_hardening_fixture.cpp` (**`163/163` checks PASS**).
- Added synthetic GPU verification for `PagedHybridKV` F16 & Int8 (`VRAM+RAM`, `idx=VRAM/Hybrid`) to `vx gpu-kcheck --synthetic` (**`max_rel=0.000e+00`, `0 failure(s)`**).
- Synchronized version `1.2.2` across `CMakeLists.txt`, `src/core/version.h`, `scripts/vx_pull.py`, `scripts/export_fork.py`, `.github/workflows/docker-ghcr.yml`, all 12 `fork/profiles/*.cmake`, and `tests/test_export_fork.py` (`12/12` forks PASS).

---

## 2. Live Tesla V100-SXM2-16GB (`sm_70`) Verification

All live measurements below were executed on **`Tesla V100-SXM2-16GB`** (`sm_70`, PCIe Gen3 x16 `PIX`, Linux GCC 13 + CUDA 12.9, `-DVX_WERROR=ON`) across both dedicated `1× V100` and dual-GPU `2× V100 PCIe` (no NVLink, `TP+EP`).

### 2.1 `#83` — `karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw/model.fitq` (FITQ 1.0)

| Command / Mode | Conditions | Measured Result |
| :--- | :--- | :--- |
| `vx inspect model.fitq` | 1× V100 16GB | `12,625` tensors, `0` unknown, `0` missing, `15.906 GB`, **`0` warnings** |
| `vx serve` (`default`) | 1× V100, `--slots 1 --ctx 32768 --mode default --no-relax --opt-in pf_hi` | Load `11.68 s`, expert VRAM residency **`92.3%`**, TTFT `520.5 ms`, decode **`42.78 tok/s`** |
| `vx serve` (`exact`) | 1× V100, `--slots 1 --ctx 32768 --mode exact` | Decode **`14.76 tok/s`** — **bit-identical** greedy output vs. `default` |
| `vx serve` (`100% LRU`) | 1× V100, `VX_G4_RESIDENT_PCT=0`, `--slots 1 --ctx 32768` | Decode **`6.79 tok/s`** — **bit-identical** greedy output vs. `default` & `exact` |
| `vx run` | 1× V100, `--gen 32 --ctx 4096` | Expert VRAM residency **`93.8%`**, **`56.81 tok/s`** (`32 tok` in `0.563 s`) |
| `vx-prefill prefill` (4K) | 1× V100, 4K prompt, best-of-2 | **`417.8 tok/s`**, `0 failure(s)` |
| `vx serve` (**2× V100 PCIe `TP+EP`**) | 2× V100 `PIX` (`--stages 0,1`, `--slots 1 --ctx 32768`, `VX_G4_RESIDENT_PCT=65` on shared host GPUs) | `default` (`63.3%` residency, shared-`amax` A8) & `exact` (`63.2%`, `kv=f32`): **`2gpu_default == 1gpu_default` & `2gpu_default == 2gpu_exact`** (**100% bit-identical** greedy output) |

### 2.2 `#84` — `VX-NemoChonk-Nano-95B-VTQ-3.4bpw` + Native MTP (`vtq_mod`, 1× & 2× V100 16GB)

Controlled serving comparison (`--kv i8 --chunk 4096 --slots 1 --mode default --no-relax --opt-in pf_hi,kv_int8`):

| Rig, Context & KV Mode | Expert VRAM Residency | KV Allocation (per rank) | ~4K Prompt TTFT | ~10K–11K Prompt TTFT | Decode (`tok/s`) | Greedy / Exact Parity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1× V100 · 256K** `--kv-ram=0` (monolithic VRAM) | `15.9%` `[6.27 / 39.41 GB]` | Monolithic VRAM | `2.251 s` (`3,949 tok`) | `5.77 s` (`9,983 tok`) | `71.8` | Baseline |
| **1× V100 · 256K** `auto` (**Paged Hybrid**) | **`20.4%`** `[8.04 / 39.41 GB]` (**`+1.77 GB`**) | `128` VRAM pages (`8,192` tok, `55.6 MiB`) + `3,968` RAM (`1,708.9 MiB`), `d_idx_scores=64.0 MiB` | **`2.228 s`** (`3,949 tok`) | `5.989 s` (`9,983 tok`, RAM-spill) | **`72.05`** | **100% identical** (both prompts) |
| **1× V100 · 256K** `VX_KV_POOL_PAGES=0` (`[KV-RAM]`) | `20.6%` `[8.11 / 39.41 GB]` | `0` VRAM pages + RAM only | `6.376 s` (`2.86×` slower than Hybrid) | — | — | — |
| **1× V100 · 512K** `auto` (**Paged Hybrid**) | **`20.3%`** `[8.01 / 39.41 GB]` | `128` VRAM (`55.6 MiB`) + `8,064` RAM (`3,472.9 MiB`), `d_idx_scores=64.0 MiB (slice=32)` | `2.344 s` | `6.208 s` | `59.16` (4K) / `70.61` (10K) | **100% identical** (both prompts) |
| **2× V100 PCIe (`PIX`, `--stages 0,1 --parallel tp_ep`, `--vram-margin-gb 2.5` on shared GPUs) · 256K** `--kv-ram=0` | `0.0%` `[0.00 / 39.41 GB]` | Monolithic VRAM (`p2p=pcie`) | `4.292 s` (`4,395 tok`) | `6.984 s` (`11,145 tok`, `4,096` radix cached) | `28.56` (4K) / `33.28` (11K) | 2× Baseline |
| **2× V100 PCIe (`PIX`) · 256K** `auto` (**Paged Hybrid**) | **`8.1%`** `[3.19 / 39.41 GB]` (**`+3.19 GB`**) | `128` VRAM (`55.6 MiB/rank`) + `3,968` RAM (`1,708.9 MiB/rank`), `d_idx_scores=64.0 MiB` | **`4.250 s`** (`4,395 tok`) | `7.080 s` (`11,145 tok`, RAM-spill + radix) | **`30.26`** (4K) / **`34.87`** (11K) | `--mode exact` verified below |
| **2× V100 PCIe (`PIX`) · 256K** `VX_KV_POOL_PAGES=0` (`[KV-RAM]`) | `8.0%` `[3.17 / 39.41 GB]` | `0` VRAM + `4,096` RAM (`1,764.4 MiB/rank`) | `13.660 s` (`3.21×` slower than Hybrid) | — | `20.70` | — |
| **2× V100 PCIe (`PIX`) · 512K** `auto` (**Paged Hybrid**) | **`7.1%`** `[2.79 / 39.41 GB]` | `128` VRAM (`55.6 MiB/rank`) + `8,064` RAM (`3,472.9 MiB/rank`), `d_idx_scores=64.0 MiB (slice=32)` | `3.995 s` (`4,395 tok`) | `6.916 s` (`11,145 tok`, radix) | `24.92` (4K) / `29.90` (11K) | `--mode exact` verified below |

- **Exact Kernel & Prefix-Reuse Parity (1× and 2× V100 PCIe)**:
  - Real-model 1× V100 `vx gpu-kcheck "$M5" --device 0 --mode exact`: `bit_diffs=0`, `max_abs_diff=0.0000e+00`, `kl=0.0000e+00` (both `auto` Hybrid and `--kv-ram=0`).
  - Deterministic `--mode exact` (`kv=f32`, `--ctx 8192 --chunk 1024 --no-drafter`) crossing both the `p32=2,048` VRAM→RAM spill boundary and DSA `topk=2,048` boundary + `snapshot_slot`/`restore_slot` radix prefix reuse:
    - **1× V100**: `exact_p32 == exact_vram0` (**True**) and `exact_p0 == exact_vram0` (**True**) on both fresh (3,949-tok) and prefix-reuse (3,955-tok) runs.
    - **2× V100 PCIe (`PIX`, `--stages 0,1 --parallel tp_ep`)**: `exact_2gpu_p32 == exact_2gpu_vram0` (**True**) on both fresh (4,395-tok) and 4,096-tok radix-reused runs.

---

## 3. Verified Build, Audit & Codex Review Gate Matrix

| Verification Target | Hardware / Toolchain | Verified Result |
| :--- | :--- | :--- |
| **Codex Merge-Gate Review (`gpt-6.3-astra`, read-only)** | Bounded 3 rounds (`R1 max` `0d70c89`: 9 P1s → `ad3a25e`; `R2 high` `resume`: 3 P1s → `9bd04c7`; `R3 high` clean: 1 stream-order H2D fix → `c40ff49`) | **All findings resolved (`P0=0 · P1=0`)** across `c40ff49` |
| **Linux GCC 13 Host (`-DVX_CUDA=OFF -DVX_WERROR=ON`)** | `epyc-server` GCC 13 | `0` warnings, **CTest `41/41` PASS**, `vx-realworld-hardening-fixture` **`163/163` PASS**, `test_export_fork.py` **`12/12` forks PASS** |
| **E2E Real-World Lane A (`tests/e2e_realworld/run_ci_mock.sh`)** | `epyc-server` | **`39 passed, 0 failed`** (`36.50 s`) |
| **Linux Multi-Arch CUDA 12.9 (`70-real;75-real;90a-real`, `-DVX_WERROR=ON`)** | `epyc-server` GCC 13 + CUDA 12.9 + V100 `sm_70` | `0` warnings / `0` errors (`c40ff49`), `ldd` zero static `libcuda.so`/`libcublas`, `vx-kernel-stack-ratchet` PASS, `vx-audit-ptxas-spills` **`0 B`** PASS, `vx-realworld-hardening-fixture` **`163/163`**, V100 `vx gpu-kcheck --synthetic` **`0 failure(s)`** |
| **Windows MSVC `/W4 /WX` + CUDA 12.9 (`sm_86`)** | VS 2022 BuildTools | All modified `.cu`/`.cpp` objects compiled cleanly (`0` errors), Windows host `vx-realworld-hardening-fixture` & `axd-host-tests` **`0 failures`** |

---

## 4. Clean-Room & License Notice

All changes in `v1.2.2` are original implementations; zero third-party source code was copied. Upstream licenses and attributions remain intact in [LICENSE](../LICENSE) and [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
