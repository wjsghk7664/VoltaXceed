# VoltaXceed Verified Benchmarks (NVIDIA Volta `sm_70`)

This document strictly separates **100% stock HBM2 clock (`877.5 MHz`)** direct measurements from **non-stock HBM2 overclock (`1,053 MHz`)** and **mixed-clock** measurements, and reports **strict lossless speculative decoding (`--no-relax`)** side-by-side with **quality-gated relaxed greedy acceptance (`--relax 0.30`)**.

All measurements were collected on physical Tesla V100 hardware with `PCIe AER = 0`, `Xid = 0`, and `ECC DBE = 0`. Every benchmark prompt file used below is committed under [`benchmarks/prompts/`](../benchmarks/prompts/README.md) with SHA-256 verification ([`SHA256SUMS.txt`](../benchmarks/prompts/SHA256SUMS.txt)).

---

## 1. Test Hardware & Methodology

| Test Server | CPU / NUMA / RAM | Installed V100 GPUs | Interconnect | Topologies Measured |
|---|---|---|---|---|
| **Server A (Pure PCIe 3.0)** | AMD EPYC 7302P 16C/32T · 1-NUMA (NPS1), `14c` offload workers (2 cores reserved for OS/driver) · 503 GiB RAM | `2× V100-SXM2-16GB` (PCIe carriers) + `1× V100-PCIE-32GB` | PCIe 3.0 x16 (`H2D 13.1 GB/s`, no NVLink) | `1×16G`, `1×32G`, `2×16G`, `16+32G`, `16+16+32G` (`877.5 MHz` stock) |
| **Server B (NVLink 2.0 + Aux)** | Dual-Socket AMD EPYC 128T · 8-NUMA (NPS4), `6c` local workers per NUMA node · 1 TiB RAM | `4× V100-SXM2-16GB` (NVLink 2.0 full mesh) + `2× V100-SXM2-16GB` (PCIe PIX) | NVLink 2.0 (`24/24` links) + PCIe x8/x16 | `1×..6× V100`, `4+1` DFlash2/DMTP, pure stock `877.5 MHz` & separated `1,053 MHz` OC, Flash-Next & Qwen4 FITQ-128 ladders |

### Committed Prompt Suites (`benchmarks/prompts/`)
- **Qwen3.8-Flash-Next (`benchmarks/prompts/qwen38_flash_next/`)**:
  - **4-Domain Decode (`256t` / `512t`, 4 prompts)**: baseline subset `prose_en_c19.tok`, `prose_ko_c47.tok`, `code_en_c00.tok`, `struct_en_c66.tok` (used in [Section 2](#2-stock-clock-8775-mhz--9-topology-matrix-flash-next-nl3-cny256-555-gb-core) and [Section 5.3](#53-stock-8775-mhz-vs-oc-1053-mhz-direct-delta-flash-next-4-nvlink-4-domain-512t-relax-030)) and alternate subset `prose_en_c26.tok`, `prose_ko_c52.tok`, `code_en_c00.tok`, `struct_en_c61.tok` (used for the direct pure-stock Strict vs Relax sweep in [Section 3.1](#31-qwen38-flash-next-4-v100-16gb-nvlink-all-gpus-stock-8775-mhz-0-misses); all 4-domain runs use `temperature = 0`, `KV f16`).
  - **`#120` 12-Prompt Suite**: 12 `.tok` prompts spanning `EN/KO × {prose, code, structured}` run either at fixed `--gen 512` or natural EOS (`--stop-ids 248046,248044`).
  - **Prefill**: `en_4k.tok` (`4,120` tok), `en_16k.tok` (`16,408` tok), `en_32k.tok` (`32,792` tok); `def hi+lo` uses exact FP16 hi+lo GEMM, and `--opt-in pf_hi` uses single-pass FP16 GEMM.
  - **Concurrent Serving (`N=1,2,4,8`)**: `qwen120-serve-mix4.json` (`512t`, steady-state sum `tok/s` and mean `TTFT ms`, zero-flag `--stages auto`). `2L` denotes async 2-lane `PP` serving (`VX_PP_LANES=1`).
- **Qwen4-35B-A3B (`benchmarks/prompts/qwen4_35b/`)**:
  - **`bench12/` (`p00..p11.tok`)** (`--gen 256`, `--lang-guard auto`): 12 Korean/English/code/structured prompts.
  - **`calib4/` (`p00..p03.tok`)** (`--gen 256`, `--lang-guard auto`): 4 Korean/English decode prompts.
  - **`komix15/` (`p00..p14.tok`)**: 15 Korean-heavy mixed prompts for `--lang-guard auto` CJK leak testing and large-sample KL evaluation.
  - **Prefill (`ctx_4k..128k.tok`)**: `ctx_4k.tok` (`4,096` tok) committed directly; `ctx_{16,32,64,128}k.tok` deterministically regenerated bit-for-bit via `benchmarks/prompts/qwen4_35b/gen_long_ctx.py`.

---

## 2. Stock Clock (`877.5 MHz`) — 9-Topology Matrix (`Flash-Next NL3-CNY256`, `55.5 GB` Core)

> **Acceptance Mode Disclosure**: `No-MTP` is strictly autoregressive (`T=1`). `MTP (relax 0.30)` uses default unshaped greedy relaxed acceptance (`--relax 0.30, prose=0.10`), which is **not** strictly lossless. See [Section 3](#3-pure-stock-8775-mhz-direct-strict---no-relax-vs-relax-030) for direct pure-stock `877.5 MHz` Strict (`--no-relax`) vs Relax (`0.30`) measurements.

| ID | Topology (Stock `877.5 MHz`) | Parallelism | No-MTP (`256t` / `512t`) | MTP (`relax 0.30`, `256t` / `512t`) | 4K / 16K / 32K Prefill (`def hi+lo`, exact GEMM) | 4K / 16K / 32K Prefill (`--opt-in pf_hi`) | Concurrent `N=1 / 2 / 4 / 8` (`tok/s`) | `N=1 / 4 / 8` TTFT (`ms`) |
|---|---|---|---:|---:|---:|---:|---|---|
| **T1** | `1×16G` PCIe · 1-NUMA `14c` | Single (`VR`) | `51.17` / `53.31` | `96.10` / `104.68` | `937 / 1,042 / 995` | `1,037 / 1,514 / 1,449` | `89.8 / 95.5 / 83.3 / —` | `498 / 1,044 / —` |
| **T2** | `1×32G` PCIe · 1-NUMA `14c` | Single (`VR`) | `53.72` / `56.42` | `102.40` / `114.03` | `932 / 970 / 973` | `1,323 / 1,434 / 1,436` | `106.7 / 139.8 / 137.3 / 135.3` | `323 / 678 / 1,286` |
| **T3** | `2×16G` PCIe · 1-NUMA `14c` | `PP-2` (`2L`) | `56.72` / `61.84` | `130.72` / `134.44` | `878 / 1,458 / 1,632` | `1,052 / 1,990 / 2,249` | `119.9 / 166.9 / 172.4 / 160.1` | `398 / 855 / 1,493` |
| **T4** | `16+32G` PCIe · 1-NUMA `14c` | `PP-2` (`2L`) | `59.00` / `62.75` | `131.49` / `137.43` | `902 / 1,290 / 1,413` | `1,206 / 1,787 / 1,966` | `123.9 / 185.0 / 216.4 / 211.1` | `327 / 444 / 851` |
| **T5** | `16+16+32G` PCIe · 1-NUMA | `PP-3` (`2L`, `0` miss) | `67.29` / `72.70` | `156.52` / `163.68` | `1,452 / 1,788 / 1,928` | `1,962 / 2,435 / 2,667` | `147.4 / 227.4 / 285.1 / 329.7` | `139 / 368 / 704` |
| **T6** | `1×16G` SXM2 · 8-NUMA `6c` | Single (`VR`) | `49.05` | `84.36` | `928 / 1,052 / 1,058` | `988 / 1,542 / 1,549` | `73.5 / 74.9 / 62.1 / —` | `599 / 1,274 / —` |
| **T7** | `2×16G` NVLink · 8-NUMA `6c` | `PP-2` (`2L`) | `53.30` | `117.94` | `809 / 1,413 / 1,650` | `938 / 1,607 / 1,954` | `105.8 / 130.9 / 130.1 / 111.2` | `498 / 1,002 / 1,707` |
| **T8** | `3×16G` NVLink · 8-NUMA `6c` | `PP-3` | `64.48` | `157.02` | `913 / 1,735 / 2,061` | `1,176 / 1,950 / 2,320` | `135.4 / 153.7 / 157.0 / 156.5` | `381 / 589 / 1,042` |
| **T9** | `4×16G` NVLink Full Mesh | `TP-4+EP-4` (`0` miss) | `106.07` / `114.65` | `250.71` / `281.03` | `3,036 / 3,553 / 3,504` | `4,160 / 5,413 / 5,437` | `239.5 / 365.5 / 458.8 / 527.8` | `62 / 169 / 324` |

- **Additional Stock `877.5 MHz` Compact `IQ3_XXS` (`44.4 GB`) Highlights**: `1×16G` MTP `113.94` / 32K `pf_hi` `1,620`; `1×32G` MTP `122.10`; `2×16G` PCIe MTP `146.09` / 32K `pf_hi` `2,366`; `3×16G` NVLink 32K `def hi+lo` `2,358` / `pf_hi` `3,052` / `N=8` `187.5` (`2L`: `200.0`); `4×16G` NVLink 32K `pf_hi` `5,611 tok/s`.

---

## 3. Pure Stock `877.5 MHz` Direct Strict (`--no-relax`) vs Relax (`0.30`)

Every row below is **directly measured with all participating GPUs metered at stock `877.5 MHz` HBM2 (`817 GB/s` copy)**, with **zero extrapolated estimates** and **zero mixed-clock cards**. (Optional `1,053 MHz` OC numbers are separated into [Section 5](#5-optional-non-stock-hbm2-overclock-1053-mhz-20--full-precision-sweep).)

### 3.1 Qwen3.8-Flash-Next (`4× V100-16GB NVLink`, All GPUs Stock `877.5 MHz`, `0` Misses)

| Model & Prompt Suite | Drafter Setup | No-MTP (`S1 T=1`) | **Pure Stock Strict (`--no-relax`)** (`τ`) | Strict Speedup | **Pure Stock Relax (`--relax 0.30`)** (`τ`) | S4 Prefill `4K / 32K` (`def hi+lo` / `pf_hi`) |
|---|---|---:|---:|---:|---:|---|
| **`NL3-CNY256`** (`#120` Natural EOS) | Native `mtp.vxd` | `108.14` | **`235.82 tok/s`** (`3.952`) | `2.18×` | `256.60 tok/s` (`4.225`) | `3,036 / 3,504` · `4,160 / 5,437` |
| **`NL3-CNY256`** (`#120` Natural EOS) | `4+1` `vx-p6-ko-dmtp` | `108.14` | **`246.60 tok/s`** (`3.784`) | `2.28×` | `272.03 tok/s` (`4.203`) | *(5-layer S4 tap capture enabled)* |
| **`NL3-CNY256`** (`#120` Natural EOS) | `4+1` `vx-p6-ko-dflash2-gen3` | `108.14` | **`243.72 tok/s`** (`3.999`) | `2.25×` | `282.11 tok/s` (`4.500`) | *(5-layer S4 tap capture enabled)* |
| **`NL3-CNY256`** (`4-domain 512t`) | Native `mtp.vxd` | `109.10` | **`259.81 tok/s`** (`4.016`) | `2.38×` | `261.80 tok/s` (`4.129`) | `3,036 / 3,504` · `4,160 / 5,437` |
| **`FITQ-3.4bpw`** (`4-domain 512t`, zero imatrix) | Native `mtp.vxd` | `85.49` | **`142.98 tok/s`** (`2.627`) | `1.67×` | `197.62 tok/s` (`4.562`) | **`2,885 / 2,349`** · **`4,093 / 3,856`** |
| **`FITQ-3.4bpw`** (`4-domain 512t`, zero imatrix) | `4+1` `vx-p6-ko-dmtp` | `85.49` | **`161.98 tok/s`** (`2.744`) | `1.89×` | **`229.55 tok/s`** (`4.368`) | *(`--max-requests 1` on `32K`)* |

- *Measured Stock vs OC Delta (`#120` Natural EOS, `NL3-CNY256`)*: Direct pure-stock `877.5 MHz` Strict is **`235.82 tok/s`** (`mtp.vxd`), **`246.60 tok/s`** (`vx-p6-ko-dmtp`), and **`243.72 tok/s`** (`dflash2-gen3`), which is **`-8.3%` to `-11.8%`** below the `1,053 MHz` OC Strict numbers in [Section 5.1](#51-qwen38-flash-next-1053-mhz-oc-strict-vs-relax--concurrency) (replacing an earlier unmeasured "~5–6%" estimate).
- *Note on `T9` (§2) / §5.3 vs §3.1 `4-domain 512t` Numbers*: Section 2 `T9` (`114.65` No-MTP / `281.03 tok/s` MTP relax `0.30`) and §5.3 (`113.90 / 279.48 tok/s`) were both measured on the **4-prompt baseline 4-domain subset** (`prose_en_c19, prose_ko_c47, code_en_c00, struct_en_c66`, `--gen 512`, default `--relax 0.30 --relax-prose 0.10`), which includes the higher-acceptance structured prompt `struct_en_c66`. Section 3.1's `NL3-CNY256 (4-domain 512t)` row (`109.10` S1 / `259.81` Strict / `261.80 tok/s` Relax) and `FITQ-3.4bpw` rows were measured directly on the **4-prompt alternate 4-domain subset** (`prose_en_c26, prose_ko_c52, code_en_c00, struct_en_c61`) with `--engine-rows 16 --gen 512` on the current branch.

### 3.2 Qwen4-35B-A3B (`4× V100-16GB NVLink` & `1× 16 GB`, All GPUs Stock `877.5 MHz`)

| Model & Hardware (Pure Stock `877.5 MHz`) | Prompt Suite | Drafter Setup | No-MTP (`S1 T=1`) | **Pure Stock Strict (`--no-relax`)** (`τ`) | **Pure Stock Relax (`--relax 0.30`)** (`τ`) | Notes |
|---|---|---|---:|---:|---:|---|
| **`FITQ-4.5bpw`** (`21.86 GB` core `+ 11.52 GB` RAM PLE, `4× NVLink`, `0` miss) | `bench12` (`256t`) | `@embedded` (`64K`) | `141.46` | **`223.38 tok/s`** (`2.025`) | `235.53 tok/s` (`2.149`) | `R=1/2/4/8` steady: `135.8 / 276.3 / 494.9 / 703.3 tok/s` |
| **`FITQ-4.5bpw`** (`21.86 GB` core `+ 11.52 GB` RAM PLE, `4× NVLink`, `0` miss) | `bench12` (`256t`) | `4+1` `DMTP-v3` | `141.46` | **`254.27 tok/s`** (`2.559`, `c0.5`) | **`269.60 tok/s`** (`3.269`, `chain7`) | `1.80×` Strict / `1.91×` Relax over S1; `--lang-guard auto` |
| **`FITQ-4.5bpw`** (`21.86 GB` core `+ 11.52 GB` RAM PLE, `4× NVLink`, `0` miss) | `calib4` (`256t`) | `4+1` `DMTP-v3` | — | **`286.69 tok/s`** (`3.045`, `c0.5`) | **`281.89 tok/s`** (`3.878`, `chain7`) | `chain7` Strict: `281.63 tok/s` (`τ = 3.218`) |
| **`FITQ-3.4bpw`** (`17.16 GB` core `+ 11.52 GB` RAM PLE, `4× NVLink`, `0` miss) | `bench12` (`256t`) | `@embedded` (`64K`) | `134.97` | **`220.94 tok/s`** (`2.028`) | `217.05 tok/s` (`2.059`) | `1.64×` Strict over S1 |
| **`FITQ-3.4bpw`** (`17.16 GB` core `+ 11.52 GB` RAM PLE, `4× NVLink`, `0` miss) | `bench12` (`256t`) | `4+1` `DMTP-v3` | `134.97` | **`257.42 tok/s`** (`2.604`, `c0.5`) | **`262.66 tok/s`** (`2.928`, `c0.5`) | `1.91×` Strict / `1.95×` Relax over S1 |
| **`FITQ-2.2bpw`** (`12.46 GB` core `+ 11.52 GB` RAM PLE, **`1×16G` Core-in-VRAM**) | `bench12` (`256t`) | `@embedded` (`64K`) | `90.44` | **`112.46 tok/s`** (`2.014`) | **`133.31 tok/s`** (`2.100`) | Core fits in 16 GB VRAM (`0` routed-expert misses); `11.52 GB` PLE in host RAM (`23.98 GB` total) |
| **Third-Party `IQ4_XS.gguf`** (`1×16G` Offload, `877.5 MHz`) | `calib4/p00..01` | `mtp-Qwen4-Q8_0` | `31.82` | **`42.49 tok/s`** (`2.190`) | `41.36 tok/s` (`2.330`) | `--no-s1` w/ `grow_after_capture()` backoff: **`106.17 tok/s`** (`24` misses, `0` OOM) |

### 3.3 Qwen4-35B-A3B Pure Stock `877.5 MHz` S4 Chunked Prefill (`4K → 128K`)

| Model & Hardware (Pure Stock `877.5 MHz`) | Mode | `4K` (`4,096t`) | `16K` (`16,384t`) | `32K` (`32,768t`) | `64K` (`65,536t`) | `128K` (`131,072t`) |
|---|---|---:|---:|---:|---:|---:|
| **`FITQ-4.5bpw`** (`4×16G NVLink`, `0` miss) | `def hi+lo` (exact GEMM) | **`4,540.4`** (`0.90 s`) | **`5,203.8`** (`3.15 s`) | **`5,070.2`** (`6.46 s`) | **`4,742.3`** (`13.82 s`) | **`4,272.7 tok/s`** (`30.68 s`) |
| **`FITQ-4.5bpw`** (`4×16G NVLink`, `0` miss) | `--opt-in pf_hi` | **`6,190.0`** (`0.66 s`) | **`7,822.5`** (`2.09 s`) | **`7,938.1`** (`4.13 s`) | **`7,240.5`** (`9.05 s`) | **`6,353.9 tok/s`** (`20.63 s`) |
| **`FITQ-3.4bpw`** (`4×16G NVLink`, `0` miss) | `def hi+lo` / `--opt-in pf_hi` | `4,437.8` / `6,329.7` | — | `5,157.7` / **`8,054.3 tok/s`** | — | — |
| **`FITQ-2.2bpw`** (`1×16G` Core-in-VRAM `+ 11.52 GB` RAM PLE, `0` routed misses) | `def hi+lo` / `--opt-in pf_hi` | **`1,975.2`** / **`2,846.2`** | **`1,633.2`** / **`2,262.1 tok/s`** | — | — | — |

---

## 4. Calibration-Free GGUF-Native FITQ-128 Quality Ladders (Large-Sample KL & 95% Bootstrap CIs)

All 7 tiers in both ladders use **zero calibration dataset (no imatrix)**, retaining dense projections in near-lossless `Q8_0` and routers in `BF16`, while encoding MoE routed experts in GGUF-native `FITQ_T2..FITQ_T5` (`58..63`).

> **Reference & Statistical Disclosure**: All KL divergences below are teacher-forced **against each model family's `Q8_0` GGUF reference (not `BF16`)** (`VX-P6-Uncensored-Q8_0` for Flash-Next, `VX-Qwen4-35B-A3B-KO-Q8_0` for Qwen4-35B-A3B). Greedy continuations were generated directly by each family's `Q8_0` reference via `vx run <Q8_0.gguf> --kv f16 --mode default --batch --gen 128` (`#120`, `N=12` -> `2,017` scored positions) and `--gen 96` (`bench12 + komix15`, `N=27` -> `4,946` scored positions), followed by `--gen 0 --logits-out` and `--kl-ref`/`--kl-dump`. Every 95% confidence interval (`clus95`) and matched paired ratio is computed via **`benchmarks/eval_kl_bootstrap.py`** (`--seed 42 --resamples 10000`, resampling whole prompts to preserve within-prompt token correlation).

### 4.1 Qwen3.8-Flash-Next 10-Model Comparison (`N = 12` `#120` Prompts + `128t` Continuations, `n_pos = 2,017`, vs `Q8_0`)

| Model (Core Size · Total Core bpw) | `KL_mean` (↓) | `95%` Prompt-Cluster CI | `KL_med` (↓) | `p95` KL | `argmax` vs `Q8_0` | Notes |
|---|---:|---|---:|---:|---:|---|
| **`FITQ-2.2bpw`** (`37.43 GB`, `2.38`) | `0.06735` | `[0.05052, 0.08808]` | `0.00321` | `0.36628` | `92.86%` (`1,873/2,017`) | `9 GB` smaller than `NL3-XXS` (paired ratio `1.13× [1.00×, 1.27×]`) |
| **`FITQ-2.8bpw`** (`47.50 GB`, `3.02`) | `0.03017` | `[0.02391, 0.03701]` | `0.00083` | `0.17204` | `95.44%` (`1,925/2,017`) | `8 GB` smaller than `NL3-CNY256`, overlapping KL CI |
| **`FITQ-3.4bpw`** (`55.04 GB`, `3.50`) | **`0.01506`** | **`[0.01118, 0.01961]`** | **`0.00032`** | `0.07188` | **`96.73%`** (`1,951/2,017`) | **`1.84×` `[1.52×, 2.15×]` lower KL than `NL3-CNY256`; `128K f16 KV` on `4×16G`** |
| **`FITQ-3.7bpw`** (`60.08 GB`, `3.82`) | `0.00962` | `[0.00743, 0.01207]` | `0.00018` | `0.05095` | `97.32%` (`1,963/2,017`) | Paired `3.4/3.7 = 1.57× [1.37×, 1.79×]` (strictly monotonic) |
| **`FITQ-4.2bpw`** (`67.63 GB`, `4.30`) | `0.00742` | `[0.00540, 0.00966]` | `0.00010` | `0.03677` | `97.42%` (`1,965/2,017`) | Matches `T4-IQ4XS` (`0.99× [0.82×, 1.23×]`) at `3 GB` smaller size |
| **`FITQ-4.5bpw`** (`72.66 GB`, `4.62`) | `0.00558` | `[0.00396, 0.00733]` | `0.00008` | `0.02605` | `97.87%` (`1,974/2,017`) | `5× V100` (`0` misses) |
| **`FITQ-5.1bpw`** (`82.73 GB`, `5.26`) | **`0.00290`** | **`[0.00213, 0.00381]`** | **`0.00005`** | `0.01409` | **`98.12%`** (`1,979/2,017`) | Paired `4.5/5.1 = 1.92× [1.62×, 2.31×]` (strictly monotonic) |
| *Ref: `NL3-XXS` (300K imatrix, `46.5 GB`)* | `0.07636` | `[0.05398, 0.10365]` | `0.00275` | `0.41298` | `92.71%` (`1,870/2,017`) | 48 GB baseline |
| *Ref: `NL3-CNY256` (300K imatrix, `55.5 GB`)* | `0.02763` | `[0.02030, 0.03604]` | `0.00071` | `0.14553` | `95.64%` (`1,929/2,017`) | 64 GB baseline |
| *Ref: `T4-IQ4XS` (standard GGUF, `70.6 GB`)* | `0.00737` | `[0.00561, 0.00928]` | `0.00011` | `0.03279` | `97.72%` (`1,971/2,017`) | 80 GB baseline |

- *Correction of Earlier `n = 307` Table*: Expanding from `n = 307` positions to `n = 2,017` positions resolved both small-sample rank inversions (`3.4` vs `3.7` and `4.5` vs `5.1` are now strictly monotonic with paired ratios `1.57×` and `1.92×`, both 95% CIs cleanly `> 1.0×`), and tightened `NL3-CNY256 / FITQ-3.4bpw` from the preliminary `2.48×` point estimate to **`1.84×` (`95% CI [1.52×, 2.15×]`)**.

### 4.2 Qwen4-35B-A3B 7-Tier FITQ-128 Ladder (`N = 27` `bench12 + komix15` Prompts + `96t` Continuations, `n_pos = 4,946`, vs `KO-Q8_0`)

| Model (Core Size · `+ 11.52 GB` RAM PLE) | `KL_mean` (↓) | `95%` Prompt-Cluster CI | `KL_med` (↓) | `p95` KL | `argmax` vs `KO-Q8_0` | `R=8` Batch Speed (`4× NVLink`) |
|---|---:|---|---:|---:|---:|---:|
| **`FITQ-2.2bpw`** (`12.46 GB`) | `0.51530` | `[0.46087, 0.56769]` | `0.20507` | `2.13036` | `74.20%` (`3,670/4,946`) | `518.16 tok/s` |
| **`FITQ-2.8bpw`** (`15.15 GB`) | `0.28141` | `[0.24375, 0.32689]` | `0.08513` | `1.16722` | `81.58%` (`4,035/4,946`) | `490.73 tok/s` |
| **`FITQ-3.4bpw`** (`17.16 GB`) | `0.17944` | `[0.15663, 0.20616]` | `0.04414` | `0.68834` | `85.83%` (`4,245/4,946`) | `499.79 tok/s` |
| **`FITQ-3.7bpw`** (`18.50 GB`) | `0.12514` | `[0.11045, 0.14002]` | `0.02938` | `0.50508` | `88.52%` (`4,378/4,946`) | `474.09 tok/s` |
| **`FITQ-4.2bpw`** (`20.52 GB`) | `0.08303` | `[0.06795, 0.09974]` | `0.01742` | `0.31039` | `90.50%` (`4,476/4,946`) | `507.63 tok/s` |
| **`FITQ-4.5bpw`** (`21.86 GB`) | **`0.07574`** | **`[0.06263, 0.08989]`** | **`0.01422`** | `0.29241` | `90.17%` (`4,460/4,946`) | `509.25 tok/s` |
| **`FITQ-5.1bpw`** (`24.54 GB`) | **`0.04593`** | **`[0.03646, 0.05676]`** | **`0.00822`** | `0.18318` | **`92.82%`** (`4,591/4,946`) | `519.94 tok/s` |

- *CI Overlap Note*: All 7 Qwen4 tiers are strictly monotonic in both `KL_mean` and `KL_med`. Unpaired marginal CIs of `FITQ-4.2` and `FITQ-4.5` overlap (`[0.0680, 0.0997]` vs `[0.0626, 0.0899]`), while the matched paired prompt-cluster ratio is `1.096× [1.015×, 1.175×]` (and median KL drops `0.01742 → 0.01422`). `R=8` batch speeds above were collected via `vx run --batch 8 --bench 16` across the 7 tiers on Server B (`GPU 2 877.5 MHz / GPUs 3–5 1,053 MHz`, `0` misses); pure-stock `877.5 MHz` `4.5bpw` `R=8` steady throughput is **`703.30 tok/s`** (`512` generated tokens, `0` misses).

### 4.3 Live `vx serve` & `--lang-guard auto` Verification (Qwen4-35B-A3B `FITQ-4.5bpw`)
- OpenAI `/v1/models` auto-reports `"qwen4-35b-a3b"` (`H = 2048, L = 40`); `/v1/chat/completions` renders Qwen4's official `chat_template` including Jinja2 `| sort(attribute='position')`.
- `--lang-guard auto` verified live over HTTP: **`0/15` CJK token leaks** across `komix15`, Korean prompt Han count `0`, Chinese pass-through (`han = 58`), Japanese pass-through (`kana = 49, han = 44`).

---

## 5. Optional Non-Stock HBM2 Overclock (`1,053 MHz`, `+20%`) & Full Precision Sweep

> **Non-Stock Warning**: Standard Tesla V100 HBM2 memory runs at **`877.5 MHz`**. The numbers in this section used an external HBM2 PLL memory clock override (`1,053.0 MHz`, raising measured HBM copy bandwidth from `817 GB/s` to `976–978 GB/s`) on Server B (`ECC SBE=0 / DBE=0`, `34–39°C`), or Server B's mixed host clock (`GPU 2: 877.5 MHz`, `GPUs 1,3,4,5: 1,053.0 MHz`, labeled explicitly). Expect the pure-stock figures in [Sections 2 and 3](#3-pure-stock-8775-mhz-direct-strict---no-relax-vs-relax-030) on unmodified V100 cards.

### 5.1 Qwen3.8-Flash-Next `1,053 MHz` OC Strict vs Relax & Concurrency

*`NL3-CNY256`, `#120` Natural EOS, `S1 = 98.03 tok/s`.*

| Drafter Setup (`4× NVLink @ 1,053 MHz` OC) | **OC Strict (`--no-relax`)** (`τ`) | Strict Speedup | **OC Relax (`--relax 0.30`)** (`τ`) | Relax Speedup |
|---|---:|---:|---:|---:|
| **Native MTP Only** (`mtp.vxd`) | `261.00 tok/s` (`3.548`) | `2.66×` | `285.56 tok/s` (`3.832`) | `2.91×` |
| **`4+1` DFlash2 Gen3** (`B=16`, Aux V100) | `276.21 tok/s` (`3.850`) | `2.82×` | `301.09 tok/s` (`4.116`) | `3.07×` |
| **`4+1` `vx-p6-ko-dmtp`** (`B=8`, Aux V100) | `268.95 tok/s` (`3.759`) | `2.74×` | `299.32 tok/s` (`4.294`) | `3.05×` |

- **Concurrent Scaling (`vx-p6-ko-dmtp`, `4+1`, `1,053 MHz` OC)**:
  - `N=2`: No-MTP `202.13` · **Strict `398.57 tok/s`** · Relax `410.88 tok/s`
  - `N=4` (auto-fallback to Native MTP via `VX_DMTP_BATCH_MIN_CAP=4`): No-MTP `337.91` · **Strict `459.86 tok/s`** (MTP `470.45`) · Relax `500.40 tok/s` (MTP `500.67`)
  - `N=8` (fixed-batch `vx-spec` `cap=1`): No-MTP `429.08` · **Strict `514.25 tok/s`** · Relax `514.95 tok/s` *(full HTTP serving `vx bench` reaches `551.89 tok/s` via continuous batching & Radix/slot overlap)*
- **Long-Context S4 Tap Capture (`VX_DFLASH2_S4_PREFILL=1`, `12K` TTFT)**: cut from `26.25 s` (`CertainChain`) to `5.89 s` (`4.46×` faster, `+3.0%` vs Native MTP S4 `5.72 s`), with `64/64` exact token parity after `2K` S4 prefill.

### 5.2 Qwen4-35B-A3B Host Mixed-Clock (`GPU 2: 877.5 MHz`, `GPUs 1,3,4,5: 1,053 MHz`) Reference Runs

| Model (`4×16G NVLink`, `0` Miss) | Suite | `No-MTP (S1)` | Strict (`--no-relax`) | Relax (`--relax 0.30`) | Notes |
|---|---|---:|---:|---:|---|
| **`FITQ-4.5bpw`** (`@embedded`) | `bench12` | `153.86` | `215.71 tok/s` | `241.64 tok/s` | `R=1/2/4/8`: `152.3 / 284.8 / 507.8 / 720.0 tok/s` |
| **`FITQ-4.5bpw`** (`4+1 DMTP-v3`) | `bench12` | `153.86` | `263.71 tok/s` (`c0.5`) | `294.98 tok/s` (`chain7`) | `c0.5` Relax: `279.61`; `calib4`: Strict `291.10` / Relax `312.26`; `komix15`: `215.53 / 240.27`; `N=1/2/4` Strict: `245.7 / 345.4 / 403.0` |
| **`FITQ-3.4bpw`** (`4+1 DMTP-v3`) | `bench12` | `128.69` | `258.28 tok/s` (`c0.5`) | `272.33 tok/s` (`c0.5`) | `R=8` steady: `719.37 tok/s`; `@emb`: `207.61 / 214.42` |
| **Third-Party `IQ4_XS.gguf`** (`mtp-Q8_0`) | `bench12` | `127.15` | `201.65 tok/s` (`τ=2.000`) | `185.33 tok/s` (`τ=2.082`) | Standard community GGUF drop-in (`0` misses) |

- **Post-PR #8 (`fe1dae9`) + Official Dec 7 MTP (`Qwen/Qwen4-35B-A3B@e45bb95`) Verification** *(Server B mixed clocks: `GPU 1: 1,026 MHz`, `GPU 2: 877.5 MHz`, `GPUs 3–4: 1,053 MHz`, `GPU 5: 1,080 MHz`, `ECC SBE=0 / DBE=0`, `--lang-guard auto`, `64K` draft vocab)*:
  - **`FITQ-4.5bpw` `@embedded` (`bench12`, `256t`)**: Upgrading embedded `blk.40` to official Dec 7 MTP (`e45bb95`) raised mean acceptance length by **`+26.7%` Strict (`τ: 2.025 → 2.565`)** and **`+26.6%` Relax (`τ: 2.149 → 2.720`, `255.83 tok/s`, peak `p02: 354.86 tok/s`, vs `241.64 tok/s` pre-Dec-7)**.
  - **`FITQ-4.5bpw` `4+1 DMTP-v3` Concurrent Serving** (`qwen4-bench12-serve.json`, `N=1,2,4`, `--max-tokens 128`, `--lang-guard auto --no-relax`; see the full `4+1` `vx bench` command in [Section 6 `#5`](#6-reproducing-benchmarks--verification-gates)): With PR #8's `dmtp_batch_min_cap = 3` and calibrated Qwen4 bucket costs (`6.65 / 7.55 / 10.20 / 13.90 ms`), Strict serving scaled to **`N=2: 353.89 tok/s`** (`TTFT 113 ms`) and **`N=4: 421.60 tok/s` steady-sum (`446.04 tok/s` overlap-dec, `TTFT 228 ms`)** (up from `345.4` / `403.0 tok/s`; `N=1: 212.63 tok/s`, `TTFT 84 ms`).
  - **`FITQ-3.4bpw` `4+1 DMTP-v3` (`bench12`, `--no-relax`)**: `τ = 2.569` (`233.93 tok/s`, peak `p02: 295.95 tok/s`). *(Note: these post-PR #8 `bench12` runs were collected concurrently with background disk I/O; pure-stock `877.5 MHz` uncontended rows in [Section 3.2](#32-qwen4-35b-a3b-4-v100-16gb-nvlink--1-16-gb-all-gpus-stock-8775-mhz) remain unchanged.)*
- **Uncontended `DMTP-v4` vs `DMTP-v3` A/B on Official Dec 7 MTP (`e45bb95`)** *(Server B uncontended mixed clocks: target `GPUs 2,3,5 @ 877.5 MHz` stock, `GPU 4 @ 1,053 MHz`, aux `GPU 1 @ 1,026 MHz`, mapped via `CUDA_VISIBLE_DEVICES=2,3,4,5,1` to `--stages 0,1,2,3` + `VX_DFLASH2_DEVICE=4`, `0` misses, `ECC DBE = 0`, `--lang-guard auto`, `64K` draft vocab; see [Section 6 `#2`/`#4`/`#5`](#6-reproducing-benchmarks--verification-gates))*:
  - **Lossless Parity Gates (`FITQ-5.1bpw` + `DMTP-v4`)**:
    - *Live `DMTP-v4` proposals (`--mode default`)*: `vx-spec check --mode default --lang-guard force` on `parity.tok` (`d2_dmtp_on` active) passed with **`S2 check: all passed (0 failures)`** (`chain3` `48/48` tokens identical vs S1 `T=1`, `0` banned emitted, `MTP KV vs T=1 max_abs 0.00e+00`, `tree8d4b3`/`tree16d6b4`/snapshot/device-vs-host sampler all passed); additionally, `VX_BENCH_GEN_HASH=1` `vx-spec bench --mode default --no-relax --lang-guard auto --policies none,chain7c0.5 --gen 64 --no-s1` across `parity,p00,p01,p02` verified **`dmtp_drafts = 81`** (`dmtp_avg_ext = 3.38`) with **`4/4` prompts (`256/256` tokens) bit-identical** to `none` (`T=1`, `0` drafts).
    - *Reproducible-mode embedded MTP (`--mode reproducible --lang-guard force`, where `d2_dmtp_strict` disables DMTP proposals by design)*: **`S2 check: all passed (0 failures)`** (`48/48` tokens identical vs S1 `T=1`, `0` banned emitted, byte-identical MTP KV `532,480 B`).
  - **`FITQ-5.1bpw` `bench12` (`256t`, `3,060` decode tokens)**:
    - **Strict (`--no-relax`, `chain7c0.5`)**: `@embedded` (4-GPU only) `τ = 2.531` / `252.55 tok/s` (`3,738` MTP head passes) · `DMTP-v3` `τ = 2.546` / `246.22 tok/s` (`1,214` passes) · **`DMTP-v4` `τ = 2.546` / `247.38 tok/s`** (`+1.16 tok/s` vs `v3`; won `5/6` Korean prompts including `KO_Math` `280.7 → 300.8` and `KO_Code` `304.8 → 319.1 tok/s`).
    - **Relax (`--relax 0.30`, `chain7c0.5`)**: `DMTP-v3` `τ = 2.802` / `266.18 tok/s` (`1,092` windows, `200` relaxed accepts) → **`DMTP-v4` `τ = 2.977` / `279.45 tok/s`** (**`+0.175 τ / +6.2%`**, **`+13.27 tok/s / +5.0%`**, `1,028` windows, `215` relaxed accepts).
    - **Relax (`--relax 0.30`, `chain7`)**: `DMTP-v3` `τ = 3.197` / `265.92 tok/s` (`293` relaxed accepts) → **`DMTP-v4` `τ = 3.204` / `269.12 tok/s`** (`+3.20 tok/s`, fewer relaxed accepts `274`).
  - **`FITQ-4.5bpw` Strict (`--no-relax`)**:
    - `bench12` (`chain7c0.5`): `DMTP-v3` `τ = 2.552` / `247.23 tok/s` vs `DMTP-v4` `τ = 2.548` / `247.17 tok/s` (parity).
    - Uncontended `vx bench` (`qwen4-bench12-serve.json`, `N=1,2,4`, `128t`): `DMTP-v3` `N=1: 203.43` / `N=2: 350.45` / `N=4: 450.77` steady (`476.35` overlap-dec, `TTFT 212 ms`) vs `DMTP-v4` `N=1: 202.21` / `N=2: 341.49` (`339.29` overlap) / `N=4: 446.33` steady (`459.76` overlap-dec, `TTFT 211 ms`). *(Observed `N=4` steady-sum differs from the earlier post-PR #8 run above under both uncontended host I/O and the different per-GPU clocks listed here.)*

### 5.3 Stock `877.5 MHz` vs OC `1,053 MHz` Direct Delta (`Flash-Next`, `4× NVLink`, 4-Domain `512t`, Relax `0.30`)

*4-prompt baseline 4-domain subset: `prose_en_c19`, `prose_ko_c47`, `code_en_c00`, `struct_en_c66` (`--gen 512`, default `--relax 0.30 --relax-prose 0.10`).*

| Model (Core Size) | Stock `877.5 MHz` (No-MTP / MTP / `N=8`) | OC `1,053 MHz` (No-MTP / MTP / `N=8`) | MTP Delta |
|---|---|---|---|
| `IQ3_S` (`52.0 GB`) | `113.29` / `282.53` / `538.71` | `121.04` / `301.40` / `563.38` | `+6.7%` |
| `NL3-CNY256` (`55.5 GB`) | `113.90` / `279.48` / `521.52` *(post-patch: `527.8`)* | `121.90` / `294.31` / `552.16` *(post-patch: `559.1`)* | `+5.3%` |
| `NL3-XXS` (`46.5 GB`) | `114.09` / `269.22` / `504.39` | `121.87` / `285.24` / `532.58` | `+6.0%` |

### 5.4 Flash-Next Full Bit-Width Spectrum Sweep (`2.96 → 16.00 bpw`, `#120` `512t`, `KV f16`, Relax `0.30`, `1,053 MHz` OC unless noted)

| Target Model & Bit-Width | Topology (`1,053 MHz` OC unless noted) | Decode (`tok/s`, relax 0.30) | 4K / 16K / 32K S4 Prefill (`--opt-in pf_hi`) | Notes |
|---|---|---:|---|---|
| `FITQ-2.2bpw` (`2.38 bpw`, `37.4 GB`, zero imatrix) | `3× V100 NVLink` (`48 GB`, `PP-3`) + `mtp.vxd` | `139.71` (`Strict: 126.30`) | — | `4-domain 256t`, `0` misses on 48 GB |
| `NL3-XXS` (`2.96 bpw`, `46.5 GB`) | `3× V100 NVLink` (`48 GB`, `PP-3`) + `mtp.vxd` | `187.24` | `1,422 / 2,965 / 3,528` | `97.9%` VRAM (`h = 99.5%`) |
| `NL3-XXS` (`2.96 bpw`, `46.5 GB`) | `4× V100 NVLink` (`64 GB`, `TP-4+EP-4`) + `mtp.vxd` | `272.70` | `4,512 / 5,864 / 5,842` | `0` misses (`chain7c0.5`) |
| `NL3-CNY256` (`3.55 bpw`, `55.5 GB`) | `4× NVLink` + `mtp.vxd` / + `vx-p6-ko-dflash2-gen3` | `297.48` / `315.47` | `4,529 / 5,884 / 5,850` | Base: `295.50` / `318.64`; `N=8` `559.13` |
| `T4-IQ4XS-IQ4NL` (`4.36 bpw`, `70.6 GB`) | `5× V100` (`80 GB`, `Hybrid 1+4` / `PP-5`, `0` miss) | `183.22` / `165.92` | `2,532 / 4,094 / 4,140` | `2.08×` vs `88.11` No-MTP |
| `NL4` (`4.36 bpw`, `71.3 GB`) | `5× V100` (`80 GB`, `PP-5` / `Hybrid 1+4`, `0` miss) | `173.58` / `164.59` | `2,162 / 3,526 / 3,680` | `+7.7 tok/s` vs `T4` in `PP-5` |
| `T5-Q5K-Q51` (`5.72 bpw`, `90.8 GB`) | `6× V100` (`96 GB`, `99.1%` VRAM) / `4×` offload | `151.89` / `65.50` | `481 / 986 / 1,186` (`4×`: `830`) | `2.32×` scaling `4× -> 6×` |
| `T6-Q6K-Q80` (`7.21 bpw`, `114.2 GB`) | `4× NVLink` / `6×` RAM offload | `95.02` / `87.28` | `6×`: `274 / 560 / 660` | AVX2 `Q6_K` `11.96×` offload |
| `Q8_0` (`8.50 bpw`, `133.7 GB` core / `176 GiB` w/ `Q8_0` PLE) | `4×` multi-root (`877.5 MHz` stock) / `4×` single-PLX (`1,053`) | `88.14` / `78.69` | 32K stock: `742.3` | `1×32G`: `49.93` · `1×16G`: `30.60` (stock) |
| `BF16` (`16.00 bpw`, `251.5 GB`) | `4× V100 NVLink` (`64 GB` VRAM + RAM offload) | `32.29` | `172 / 272 / 334` | Full 16-bit (`DN4<T_BF16>`, AVX2 `8.58 GB/s/core`) |

- **AVX2 High-Bit Offload Microbenchmark (Single EPYC Core, Bit-Exact `max_abs = 0.000e+00`)**: `Q4_K` `365.3 → 49.0 μs` (`7.46×`), `Q5_K` `387.3 → 70.7 μs` (`5.48×`), `Q6_K` `704.5 → 58.9 μs` (`11.96×`); `Q8_0` `85.8 μs` (`4.06 GB/s/core`); `BF16` `76.4 μs` (`8.58 GB/s/core`).

### 5.5 `v0.2.0` Volta `sm_70` Kernel Roofline & Throughput Progression

`v0.2.0` combines four Volta `sm_70` optimization waves — global dense `Q8S` lane-repacked GEMV (`VX_DENSE_Q8S=1`), zero-spill `L1X TC2` / single-wave `HC R=1` / fused `gdn_step_w8_norm`, split-plane zero-SMEM `FITQ-SP` routed MoE (`STACK:0 SHARED:0 LOCAL:0`, `VX_FITQ_SP=1`) + `nb=5` down (`ff=640`) + inline `w.shg` fusion + verified-NVLink `LL16` AllReduce (`VX_TP_LL16=1`), and `HALF_M` Q8_0 MMA64 + 16-slot async DMTP + Free-Slot Top-2 sibling branching (`VX_DMTP_TREE=1`) + online spike-winsorized `DmtpBucketEwma` (`VX_DMTP_EWMA=1`) + joint shared-bucket batched DMTP + `4+0` co-resident direct HBM2 D2D (`VX_DMTP_D2D=1`).

#### A. Measured Hardware Physical-Limit Efficiency (Stock `877.5 MHz` V100-SXM2 Baseline: `900 GB/s` Theoretical Peak · `886 GB/s` Pure `LDG.E.128` RO · `815–817 GB/s` Probed STREAM)

| Scope & Kernel / Regime | Clock & Hardware | Measured Effective BW / Latency | `%` of `900 GB/s` Theoretical Peak | `%` of `815–817 GB/s` STREAM | Exactness / Limiting Physics |
|---|---|---:|---:|---:|---|
| **Global Dense `Q8S` GEMV (`Dec<T_Q8S>`)** | **100% Pure Stock `877.5 MHz`** (GPU 2) | **`892 GB/s`** (`STACK:0 LOCAL:0`) | **`99.1%`** | **`109.2%`** (`100.7%` of `886 GB/s` RO) | `0/0` bit diffs vs `Q8_0`; pure HBM2 read-only saturation |
| **Live 48-Layer `FITQ-SP` Routed MoE (`P6 3.4bpw R=8`)** | Server B `4×16G` NVLink (3× stock `877.5` barrier) | **`~549 GB/s/rank`** (`~1,650 MB/rank` in `3.004 ms`) | **`61.0%`** | **`67.2%`** | `0.00e+00` bit-exact; includes FWHT-128 decode, SwiGLU, routing & 96 launches |
| **Full-Model `R=1` Decode (`Qwen4 FITQ-2.2bpw`, `1×16G`)** | **100% Pure Stock `877.5 MHz`** (GPU 2) | **`393 GB/s`** (`3.225 GB/tok` in `8.205 ms`; `121.88 tok/s`) | **`43.7%`** | **`48.2%`** (engine roofline: `44.8%`) | ~560 small-tensor (`0.3–1.1 MB`) launches/tok; amortized by `R=4..8` spec (`216.1 tok/s`) |

#### B. `v0.1.7` → `v0.2.0` Full-Model Progression (`ECC DBE = 0`, `vx gpu-kcheck` `0 failure(s)` Across All 38 Formats)

> **Clock Disclosure**: `Qwen4 FITQ-2.2bpw (1×16G)` rows below were measured on **100% pure stock `877.5 MHz` (GPU 2 alone)**. `4×16G` and `4+1`/`4+0` rows below were measured on Server B's uncontended mixed-clock configuration (synchronizing target barrier ranks `GPUs 2,3,5 @ 877.5 MHz` stock, `GPU 4 @ 1,053 MHz`, aux `GPU 1 @ 1,026 MHz`, `CUDA_VISIBLE_DEVICES=2,3,4,5,1`).

| Model & Topology | Benchmark Workload | `v0.1.7` Baseline | **`v0.2.0` Measured** | Delta |
|---|---|---:|---:|---:|
| **`Qwen4 FITQ-2.2bpw` (`1×16G`, Pure Stock `877.5 MHz`)** | `S1 (T=1)` `--ctx 512 --gen 128` (`--bench 64`) | `90.44 tok/s` | **`121.88 tok/s`** (`122.88`) | **`+34.8%`** |
| **`Qwen4 FITQ-2.2bpw` (`1×16G`, Pure Stock `877.5 MHz`)** | `@embedded` Strict (`--no-relax`, `p00..05` 762t) | `112.46 tok/s` *(bench12)* | **`148.29 tok/s`** (`chain3`) | **`+31.9%`** |
| **`Qwen4 FITQ-2.2bpw` (`1×16G`, Pure Stock `877.5 MHz`)** | `@embedded` Relax `0.30` (`p00..05` 762t) | `133.31 tok/s` *(bench12)* | **`216.10 tok/s`** (`chain4`) | **`+62.1%`** |
| **`Qwen4 FITQ-4.5bpw` (`4×16G NVLink`, Server B)** | `S1 (T=1)` `--ctx 512 --gen 128` (`--bench 64`) | `141.46` *(stock)* / `153.86` *(mixed)* | **`174.07 tok/s`** (`175.81`) | **`+23.1%` / `+13.1%`** |
| **`Qwen4 FITQ-4.5bpw` (`4×16G NVLink`, Server B)** | Steady Batch `R=4` / `R=8` (`--bench 64`) | `448.54` / `549.03` *(PR #12)* | **`576.05`** / **`814.34 tok/s`** | **`+28.4%` / `+48.3%`** |
| **`Qwen4 FITQ-4.5bpw` (`4×16G NVLink`, Server B)** | `@embedded` `bench12` Strict / Relax `0.30` | `223.38` / `255.83 tok/s` | **`237.26`** / **`328.54 tok/s`** | **`+6.2%` / `+28.4%`** |
| **`Qwen4 FITQ-4.5bpw` (`4+1 DMTP-v4`, Server B)** | `bench12` Strict (`chain3`) / Relax `0.30` (`chain3`) | `254.27` / `269.60 tok/s` | **`289.39`** / **`318.25 tok/s`** | **`+13.8%` / `+18.0%`** |
| **`Qwen4 FITQ-4.5bpw` (`4+0 Co-Res DMTP-v4 d2d=1`)** | `p00..05` Relax `0.30` (`chain3` / `chain4`, `0` extra GPU) | *(new in v0.2.0)* | **`317.73`** / **`311.03 tok/s`** | `dmtp_avg 1.010 ms`, `early_mismatch=0` |
| **`Qwen4 FITQ-4.5bpw` (`4+1 DMTP-v4` Batched)** | `N=2 R=8` Relax / `N=2` Repro Strict / `N=4 R=16` Relax | *(batched knapsack new)* | **`488.8`** / **`259.6`** / **`648.4 tok/s`** | `N=2` bit-exact, `N=4 +6.8%` vs W3 |
| **`Flash-Next FITQ-3.4bpw` (`4×16G NVLink`, Server B)** | Steady `R=1` / `R=4` / `R=8` (`--bench 64`) | `109.16` / `345.4` / `429.5` *(PR #13)* | **`121.08`** / **`390.95`** / **`507.18 tok/s`** | **`+10.9%` / `+13.2%` / `+18.1%`** (`experts -31.3%`) |

---

## 6. Reproducing Benchmarks & Verification Gates

### Input Formats (`.tok` and `prompts.json`)
- **`.tok` files** (used by `vx run`, `vx-spec`, and `vx-prefill`): **ASCII comma-separated decimal token IDs** (e.g., `248045,846,198,...`). Verify all committed prompts via:
  ```bash
  (cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
  ```
  Generate a new `.tok` file from a running `vx serve` instance via `/tokenize`:
  ```bash
  curl -s http://127.0.0.1:8080/tokenize -H 'Content-Type: application/json' \
    -d '{"content":"Explain quantum entanglement simply."}' \
    | python3 -c "import sys,json; print(','.join(map(str, json.load(sys.stdin)['tokens'])))" > p1.tok
  ```
- **`vx bench --set` Manifests**: JSON objects with `items[].file` relative `.tok` paths (`benchmarks/prompts/qwen38_flash_next/qwen120-serve-mix4.json`, `benchmarks/prompts/qwen4_35b/qwen4-bench12-serve.json`), or a JSON array of `{"id","kind","p"}` prompt records. (`benchmarks/prompts/qwen4_35b/bench12_prompts.json` stores the human-readable source prompt texts and token arrays used to build `bench12/p*.tok`.)
- **Qwen4 Long-Context S4 Prompts (`16K..128K`)**:
  ```bash
  python3 benchmarks/prompts/qwen4_35b/gen_long_ctx.py --out-dir /tmp/vx_qwen4_ctx
  ```

### Verification & Benchmark Commands
> **Strict Lossless Parity with `--lang-guard`**: When `--lang-guard auto|force` is active, `--no-relax` lossless parity is defined against the **same guard-masked target distribution** (both S1 reference and speculative verification apply the identical ban mask from token 0).

```bash
# 1. Verify kernel accuracy across all 38 formats against CPU FP32/FP64 references
./build-volta/vx gpu-kcheck /path/to/model-00001.gguf --device 0
./build-volta/vx-prefill pf-kcheck /path/to/model-00001.gguf --device 0

# 2. Verify bitwise batch invariance (reproducible mode) & spec parity (including lang-guard parity).
#    Note: --mode reproducible disables DMTP proposals by design (tests embedded @embedded MTP parity).
#    To exercise live 4+1 DMTP-v4 proposals, run vx-spec check with --mode default (and/or VX_BENCH_GEN_HASH=1
#    comparing --policies none,chain7c0.5 under --mode default --no-relax).
#    On Server B (physical target GPUs 2,3,4,5 + aux GPU 1), export CUDA_VISIBLE_DEVICES=2,3,4,5,1 first
#    so logical --stages 0,1,2,3 and VX_DFLASH2_DEVICE=4 match the §5.2 NVLink/mixed-clock layout.
./build-volta/vx bench /path/to/flash-next-00001.gguf --stages auto \
  --set benchmarks/prompts/qwen38_flash_next/qwen120-serve-mix4.json \
  --mode reproducible --check-invariance --cancel-after 8 --turns 2
./build-volta/vx-spec check /path/to/qwen4-00001.gguf --stages 0,1,2,3 --parallel tp_ep \
  --drafter @embedded --prompts benchmarks/prompts/qwen4_35b/parity.tok \
  --engine-rows 24 --mode reproducible --lang-guard force
VX_DFLASH2_MODEL=/path/to/Qwen4-35B-A3B-KO-DMTP-v4 \
VX_DFLASH2_VOCAB=assets/qwen4_ko_vocab64k_ids.txt \
VX_DFLASH2_DEVICE=4 \
  ./build-volta/vx-spec check /path/to/qwen4-fitq-5.1bpw-00001.gguf --stages 0,1,2,3 --parallel tp_ep \
  --drafter @embedded --prompts benchmarks/prompts/qwen4_35b/parity.tok \
  --engine-rows 24 --mode default --lang-guard force
VX_BENCH_GEN_HASH=1 \
VX_DFLASH2_MODEL=/path/to/Qwen4-35B-A3B-KO-DMTP-v4 \
VX_DFLASH2_VOCAB=assets/qwen4_ko_vocab64k_ids.txt \
VX_DFLASH2_DEVICE=4 \
  ./build-volta/vx-spec bench /path/to/qwen4-fitq-5.1bpw-00001.gguf --stages 0,1,2,3 --parallel tp_ep \
  --drafter @embedded \
  --prompts benchmarks/prompts/qwen4_35b/parity.tok,benchmarks/prompts/qwen4_35b/bench12/p00.tok,benchmarks/prompts/qwen4_35b/bench12/p01.tok,benchmarks/prompts/qwen4_35b/bench12/p02.tok \
  --policies none,chain7c0.5 --engine-rows 24 --gen 64 --mode default --lang-guard auto --no-relax --no-s1

# 3. Flash-Next #120 Natural EOS Strict (--no-relax) vs Relax (--relax 0.30)
P120=$(ls benchmarks/prompts/qwen38_flash_next/{prose,code,struct}_*.tok | sort | paste -sd,)
./build-volta/vx-spec bench /path/to/flash-next-00001.gguf --stages 0,1,2,3 --parallel tp_ep \
  --drafter /path/to/mtp.vxd --prompts "$P120" --policies chain7c0.5 --engine-rows 16 \
  --gen 512 --stop-ids 248046,248044 --no-relax --no-s1

# 4. Qwen4-35B-A3B bench12 Strict (--no-relax) & Relax (--relax 0.30) with @embedded MTP or 4+1 DMTP-v4
#    On Server B (physical target GPUs 2,3,4,5 + aux GPU 1), export CUDA_VISIBLE_DEVICES=2,3,4,5,1 first
#    so --stages 0,1,2,3 and VX_DFLASH2_DEVICE=4 reproduce the exact §5.2 layout (same for #5 below).
B12=$(ls benchmarks/prompts/qwen4_35b/bench12/p*.tok | sort | paste -sd,)
./build-volta/vx-spec bench /path/to/qwen4-fitq-5.1bpw-00001.gguf --stages 0,1,2,3 --parallel tp_ep \
  --drafter @embedded --prompts "$B12" --policies chain7c0.5 --engine-rows 24 \
  --gen 256 --lang-guard auto --no-relax --no-s1

# Strict lossless (--no-relax); omit --no-relax and add --relax 0.30 (with --policies chain7c0.5,chain7) for Relax A/B
VX_DFLASH2_MODEL=/path/to/Qwen4-35B-A3B-KO-DMTP-v4 \
VX_DFLASH2_VOCAB=assets/qwen4_ko_vocab64k_ids.txt \
VX_DFLASH2_DEVICE=4 \
  ./build-volta/vx-spec bench /path/to/qwen4-fitq-5.1bpw-00001.gguf --stages 0,1,2,3 --parallel tp_ep \
  --drafter @embedded --prompts "$B12" --policies chain7c0.5 --engine-rows 24 \
  --gen 256 --lang-guard auto --no-relax --no-s1

# 5. Multi-request serving benchmark (strict greedy via --no-relax)
./build-volta/vx bench /path/to/flash-next-00001.gguf --stages auto \
  --set benchmarks/prompts/qwen38_flash_next/qwen120-serve-mix4.json --n 1,2,4,8 --max-tokens 128 --no-relax
./build-volta/vx bench /path/to/qwen4-fitq-4.5bpw-00001.gguf --stages auto \
  --set benchmarks/prompts/qwen4_35b/qwen4-bench12-serve.json --n 1,2,4,8 --max-tokens 128 --lang-guard auto --no-relax

# 4+1 DMTP-v4 (or DMTP-v3) concurrent serving (Qwen4-35B-A3B, 4x target + 1x aux V100;
# on Server B, export CUDA_VISIBLE_DEVICES=2,3,4,5,1 so --stages 0,1,2,3 = GPUs 2,3,4,5 and VX_DFLASH2_DEVICE=4 = GPU 1)
VX_DFLASH2_MODEL=/path/to/Qwen4-35B-A3B-KO-DMTP-v4 \
VX_DFLASH2_VOCAB=assets/qwen4_ko_vocab64k_ids.txt \
VX_DFLASH2_DEVICE=4 \
  ./build-volta/vx bench /path/to/qwen4-fitq-4.5bpw-00001.gguf --stages 0,1,2,3 --parallel tp_ep \
  --drafter @embedded --set benchmarks/prompts/qwen4_35b/qwen4-bench12-serve.json \
  --n 1,2,4 --max-tokens 128 --lang-guard auto --no-relax

# 6. Recompute large-sample KL bootstrap CIs & paired ratios from `vx run --kl-dump` TSVs
python3 benchmarks/eval_kl_bootstrap.py --seed 42 --resamples 10000 \
  --input FITQ-3.4=/path/to/fitq_3.4.tsv --input NL3-CNY256=/path/to/nl3_cny256.tsv \
  --pair NL3-CNY256:FITQ-3.4 --per-prompt
```
