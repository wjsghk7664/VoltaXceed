# CUDAXceed v1.2.3 Release Notes — Low-RAM Partial PLE Head Pinning, Shared TP+EP `PleTier`, TP+EP `KvTier::Ram` Decoupling (`VoltaXceed#73`), & Community PRs (`#40`, `#41`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.3.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.3.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.3.ja.md">日本語</a>
</p>

**CUDAXceed v1.2.3** addresses **`VoltaXceed #73`** for low-RAM multi-GPU hosts running 120B Engram/PLE models (such as `VX-P6-Uncensored-VTQ-3.4bpw` with a `28.80 GB` 16-head PLE table on `4× V100-16GB` + `31 GiB` host RAM), integrates community fixes from **`CUDAXceed #40`** and **`CUDAXceed #41`**, and resolves an intermittent Windows CI test flake in `tests/close_fixture.cpp`.

---

## 1. Release Highlights

### 1.1 Partial Flat RAM PLE Head Pinning & Compact Flat-Hashed CLOCK Cache (`VoltaXceed #73`)

- **Shared Partial PLE Budget Planner (`src/tier/ple_budget.h`)**:
  - Added `--ple-ram-gb <GB|auto>` (`VX_PLE_RAM_GB`) and `--ple-pin-heads <auto|trigram|bigram|none|h0,h1,...>` (`VX_PLE_PIN_HEADS`) across `vx serve`, `vx run`, and `vx-spec` (`src/serve/cli.cpp`, `src/serve/gpu_backend.cpp`, `src/cli/vx_main.cpp`, `src/cli/vx_gpu_cmd.cpp`, `src/spec/vx_spec_gpu.cpp`, `src/core/env_registry.h`, `docs/CLI_AND_ENV.md`).
  - Partitions a partial host RAM budget (`<` full PLE table size) into **zero-overhead flat pinned head partitions** (bulk-loaded sequentially in aligned `2 MiB` `O_DIRECT` chunks with zero OS page-cache pollution) plus a **compact CLOCK row cache** for the remaining unpinned heads.
  - Default `auto` policy prioritizes **trigram heads first** (highest cold compulsory miss rate, lowest temporal reuse), leaving bigram heads to the compact CLOCK cache where temporal reuse is much higher, and returns any sub-head remainder back to the CLOCK cache so no RAM budget is wasted.
- **Compact Open-Addressed Flat Hash Table (`src/tier/ple_tier.{h,cpp}`)**:
  - Replaced `std::unordered_map<int64_t, uint32_t>` (high per-node heap overhead on 90-byte PLE rows) with a contiguous power-of-2 open-addressed linear-probing hash table (`ht_key_` + `ht_val_`, Knuth Algorithm R tombstone-free backward-shift erase), and added exact budget accounting (`ple_clock_slots_for_budget`) covering row data, metadata, and hash table buckets.
  - Added 100% lock-free `gather()` and `prefetch()` fast paths for pinned head rows (`pinned_hits` tracked separately in `io_report()`), bumped the default `--ple-qd` from `16` to `32`, and enforced strict explicit `--ple-cache-gb` capping when `--ple-pin-heads none` is selected without `--ple-ram-gb`.
- **1× Shared `PleTier` Across TP+EP Ranks (`src/gpu/engine.{h,api.cuh,impl.cuh}`, `src/multi/multi_engine.{h,cpp}`, `src/tier/engine_track.cuh`, `src/spec/engine_track.cuh`)**:
  - Changed `Engine::Impl::ple_reader` to `std::shared_ptr<tier::PleTier>` so rank 0 owns the single pinned + CLOCK `PleTier` instance and TP+EP peer ranks reuse it (`PLE mode=shared(rank0)`), eliminating `K×` duplicate host RAM consumption and `K×` redundant SSD reads per decode window, while deduplicating `SpecEngine::ple_prefetch_all()` by raw `PleTier*` pointer.

### 1.2 TP+EP + `KvTier::Ram` Expert VRAM Budget Decoupling (`VoltaXceed #73`)

- **Preserving 100% Per-Rank Expert VRAM Residency (`src/multi/split_plan.{h,cpp}`, `src/multi/multi_engine.{h,cpp}`, `src/plan/ledger.cpp`, `src/gpu/engine_impl.cuh`, `src/serve/gpu_backend.cpp`)**:
  - Added `--kv-ram-gb <GB|auto|0>` (`VX_KV_RAM_GB`) to bound total pinned mapped `KvTier::Ram` across ranks (`0` disables `KvTier::Ram`).
  - Decoupled `KvTier::Ram` from per-rank `expert_vram` in `plan_tp_ep_range()` so `--parallel tp_ep` with `Auto` (on real hosts) or explicit `--kv-ram=1` / `--kv-ram-gb` assigns lockstep `(kv_vram_pages, kv_ram_pages)` across all `K` ranks instead of draining per-rank expert VRAM when `--slots >= 3` at `28K–32K` context.
  - Deducted `kv_ram_peer_reserve_bytes` for unconstructed peer ranks (`!prepare_pipeline` direct-load TP+EP only, avoiding double deduction in Hybrid prepared load), reserved common lockstep KV VRAM pages before asymmetric `--gpu-share` expert water-filling, enforced fail-closed single-GPU pinned `--ctx` `KvTier::Ram` shortfall detection (`kv_ram_overflow_shortfall()`), enforced host-RAM bounds for explicit `--ple-pin-heads` lists and `[0, 1e6]` GB bounds in `stage-plan`, summed `placement.kv_ram` in `evaluate_startup_budget()` (with `tp_dense_supported()` `kv_div` parity), marked `c.kv_ram > 0` as `execution_supported` in `ledger.cpp::evaluate()`, and prevented `gpu_backend.cpp::resolve_kv_budget()` from clamping an unsharded `kv_pool_pages` on `planned_tp_ep` when `KvTier::Ram` is active.

### 1.3 Metadata Noise Cleanup, Community PRs & CI Flake Fix

- **Silenced Spurious QSA/GDN Metadata Notes (`src/model/qwen4exp.cpp`)**:
  - Checked `has_nonzero_cr` so GGUF files whose `compress_ratios` metadata array is empty or all-zero (such as `VX-P6-Uncensored-VTQ-3.4bpw` and `VX-P6-Uncensored-NL4`) no longer emit false-positive `note: layer N: metadata says GDN, tensors say QSA` messages, while real non-zero metadata mismatches still warn.
- **Integrated Community PRs (`wjsghk7664/CUDAXceed`)**:
  - **PR `#40` (`@USSUERNAME`)**: Honored `--chunk` in the standalone `hy4` prefill benchmark (`993efac`).
  - **PR `#41` (`@USSUERNAME`)**: Separated Volta QP HC3 prefix caches by VTQ Direct modes (`4033849`).
- **Deterministic CI Fix (`tests/close_fixture.cpp`)**:
  - Set `ac_no_share.temperature = 0.0f` for `TypedFaultBackend` so the decode-fault check (`check 1002`) deterministically executes `decode()` instead of intermittently sampling EOS on token 1 under default `temperature=1.0`.

---

## 2. Live Tesla V100-SXM2-16GB (`sm_70`) Verification

All live measurements below were executed on **`1× Tesla V100-SXM2-16GB`** (`sm_70`, GPU 0, Linux GCC 13 + CUDA 12.9, `-DVX_WERROR=ON`) against **`VX-P6-Uncensored-VTQ-3.4bpw`** (`83.845 GB`, `49.703 GB` routed experts, `28.80 GB` 16-head PLE table stored on `/dev/sdc4` SSD via `O_DIRECT`).

### 2.1 Controlled 6-Way PLE Partial Residency A/B (`sparkDash` `structured` + `code` + `prose`, `256` gen tokens/prompt)

Conditions: `vx run --device 0 --gen 256 --kv f16 --max-context 1024 --max-requests 4 --expert-vram-gb 8.0 --vram-margin-gb 2.0 --load-threads 8` (`909` windows, `14,608` PLE row lookups, `0` spurious QSA notes across all configs):

| Config | PLE RAM (`total_ram`) | Pinned Heads (`0 SSD`) | CLOCK Cache | SSD QD | Total PLE Hit % | Direct SSD Reads (Bytes) | PLE Gather / Window | Process RSS (`anon` + `file`) | Decode (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A. Baseline** (`--ple-cache-gb 2.0 --ple-pin-heads none --ple-qd 16`) | `2.00 GB` | `0/16` | `1,438 MB` (`16.0M` rows) | `16` | `31.5%` | `11,440` (`47.90 MB`) | `725.4 µs` (`690.2 µs/read`) | `53.04 GB` (`52.89 + 0.14`) | `13.04` |
| **B. QD=32** (`--ple-cache-gb 2.0 --ple-pin-heads none --ple-qd 32`) | `2.00 GB` | `0/16` | `1,438 MB` (`16.0M` rows) | `32` | `36.1%` | `10,744` (`44.97 MB`) | `500.3 µs` (`-31.0%`) | `53.04 GB` (`52.89 + 0.14`) | `17.80` |
| **E. 14 GB Pure CLOCK** (`--ple-ram-gb 14 --ple-pin-heads none --ple-qd 32`) | `14.00 GB` | `0/16` | `9,701 MB` (`107.8M` rows) | `32` | `31.7%` | `11,383` (`47.69 MB`) | `477.3 µs` (`-34.2%`) | `65.04 GB` (`64.89 + 0.14`) | `24.78` |
| **D. 14 GB Bigram-First** (`--ple-ram-gb 14 --ple-pin-heads bigram --ple-qd 32`) | `14.00 GB` | `6/16` (`10.80 GB`) | `2,155 MB` (`23.9M` rows) | `32` | `52.3%` (`37.5%` pin + `14.8%` CLOCK) | `7,903` (`-30.9%`, `33.11 MB`) | `403.0 µs` (`-44.4%`) | `65.04 GB` (`64.89 + 0.14`) | `25.33` |
| **C. 14 GB Trigram-First (`auto` default)** (`--ple-ram-gb 14 --ple-pin-heads trigram --ple-qd 32`) | **`14.00 GB`** | **`6/16` (`10.80 GB`)** | **`2,155 MB` (`23.9M` rows)** | **`32`** | **`62.0%`** (`37.5%` pin + `24.5%` CLOCK) | **`6,352`** (`-44.5%`, `26.57 MB`) | **`268.1 µs`** (**`-63.0%` / `2.71×`**) | **`65.04 GB`** (`64.89 + 0.14`) | **`25.53`** |
| **F. Full Mapped Reference** (`--ple-map`) | `28.80 GB` (OS page cache) | Mapped | `0 MB` | — | Page cache | — | Mapped | `79.83 GB` (`50.89 + 28.93`) | `23.74` |

- At an identical `14.00 GB` PLE RAM budget (`65.04 GB` RSS, exact `+12.00 GB` delta vs. `2.00 GB`), **trigram-first (`C`, `auto` default)** cuts PLE gather latency by **`63.0%` (`2.71×`)** vs. baseline `A` and **`43.8%` (`1.78×`)** vs. a `14.00 GB` pure CLOCK cache `E`, cuts direct SSD reads by **`44.5%`**, and saves **`14.79 GB` RSS** relative to `--ple-map` (`F`).

### 2.2 Live Bit-Exact Reproducibility, `vx serve` HTTP & `vx inspect` Checks

- **100% Bit-Exact Greedy Parity (`--mode reproducible`)**: Executed `vx run --device 0 --mode reproducible --gen 16` on `sparkDash` `code_c1.json` (`83` windows / `1,392` PLE rows) across `--ple-map`, `--ple-ram-gb 14 --ple-pin-heads trigram`, `--ple-ram-gb 14 --ple-pin-heads bigram`, and `--ple-cache-gb 2.0 --ple-pin-heads none`: all 4 outputs were **100% bit-identical**.
- **Live `vx serve` HTTP Serving (1× V100 GPU 0)**: `vx serve --device 0 --storage ssd --no-drafter --slots 3 --ctx 28672 --kv f16 --kv-ram-gb 8 --expert-vram-gb 8.0 --vram-margin-gb 2.0 --ple-direct 1 --ple-ram-gb 14 --ple-pin-heads trigram` initialized `[KV-RAM]` (`12` VRAM pages `18.0 MB` + `756` pinned mapped RAM pages `1,134.0 MB`), `PLE mode=partial-ram` (`6/16` pinned `10.80 GB` + `2,155 MB` CLOCK = `14.00 GB`, `self-check 64/64`), `0` spurious QSA notes, and returned `HTTP 200` (`17.72 tok/s`).
- **`vx inspect`**: `VX-P6-Uncensored-VTQ-3.4bpw` (`1,224` tensors, `0` unknown, `0` missing, `0` spurious QSA notes) and `VX-P6-Uncensored-NL4` (`0` spurious QSA notes).
- **4× V100 TP+EP Verification Scope**: Lockstep 4× V100-16GB + `31 GiB` host RAM TP+EP `KvTier::Ram` decoupling (`ForceOff`, `Auto`, `--kv-ram-gb 12`, `--kv-ram-gb 0.1`) and shared `PleTier` rank-0 reuse are verified via `tests/realworld_hardening_fixture.cpp` Suite #12; live 4-GPU serving on `epyc-server` was not executed during this release pass because GPUs 1–5 were occupied by concurrent workloads.

---

## 3. Verified Build & Regression Gate Matrix

| Verification Target | Hardware / Toolchain | Verified Result |
| :--- | :--- | :--- |
| **Linux GCC 13 Host (`-DVX_CUDA=OFF -DVX_WERROR=ON`)** | `epyc-server` GCC 13 | `0` warnings, **CTest `41/41` PASS**, `vx-realworld-hardening-fixture` Suite #12 (**`197/197`** checks) PASS, `test_export_fork.py` **`12/12` forks PASS** |
| **Windows MSVC 19.44 Host (`-DVX_CUDA=OFF -DVX_WERROR=ON`)** | Windows x64 MSVC 19.44 `/W4 /WX` | `0` warnings, `vx-realworld-hardening-fixture` (**`197/197`** checks, Windows `NO_BUFFERING`/IOCP `PleTier` pinned + CLOCK stress), `vx-plan-fixture`, `vx-close-fixture` (`1,803/1,803`) PASS |
| **Volta CUDA 12.9 (`-DVX_CUDA=ON -DVX_WERROR=ON -DCMAKE_CUDA_ARCHITECTURES=70`)** | `epyc-server` CUDA 12.9 + 1× V100-SXM2-16GB | Clean build (`0` warnings), `vx-realworld-hardening-fixture` (`197/197`), live `VX-P6` 6-way PLE A/B + 4-mode `--mode reproducible` bit-exact + live `vx serve` HTTP PASS |
| **Bounded 3-Round Codex Review Gate** | `gpt-6.3-astra` (`read-only`, R1 `max` + R2 `resume` + R3 clean session) | Resolved all 7 R1 findings (`P0=1, P1=6`), 2 R2 residual findings, and 5 R3 clean-session boundary findings with dedicated Suite #12 anti-regression checks (`197/197`) |
| **12-Fork Version Alignment** | `scripts/export_fork.py` + `tests/test_export_fork.py` | Synchronized `1.2.3` across `CMakeLists.txt`, `src/core/version.h`, `scripts/{vx_pull,export_fork}.py`, `docker-ghcr.yml`, all 12 `fork/profiles/*.cmake` |
