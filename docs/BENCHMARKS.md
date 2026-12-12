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
  - **`sparkdash/` & `sparkdash_ko/` (`v0.3.0+` standard suites)**: `sparkDash` EN (`structured_c1.json`, `code_c1.json`, `prose_c1.json`, `json_c1.json`, `json_guided_c1.json`, `structured_c16.json`, `code_c16.json`, `prose_c16.json`) and matched 1:1 Korean `sparkDash-KO` (`structured_c1.json`, `code_c1.json`, `prose_c1.json`, `json_c1.json`, `json_guided_c1.json`) run via `vx bench --each-item --no-relax --no-think --no-reuse --reps 4 --max-tokens 256` (Best-of-3 excluding warmup).
  - **`bench12/` (`p00..p11.tok`)** (`--gen 256`, `--lang-guard auto`): legacy 12 Korean/English/code/structured prompts.
  - **`calib4/` (`p00..p03.tok`)** (`--gen 256`, `--lang-guard auto`): 4 Korean/English decode prompts.
  - **`komix15/` (`p00..p14.tok`)**: 15 Korean-heavy mixed prompts for `--lang-guard auto` CJK leak testing and large-sample KL evaluation.
  - **Prefill (`ctx_4k..128k.tok`)**: `ctx_4k.tok` (`4,096` tok) committed directly; `ctx_{16,32,64,128}k.tok` deterministically regenerated bit-for-bit via `benchmarks/prompts/qwen4_35b/gen_long_ctx.py`.

---

## 1.5 v0.3.2 Pure Stock (`877.5 MHz`) All-Topology Benchmarks (Baseline `v0.3.2`, 243 Runs)

All measurements in Section 1.5 were collected on **`VoltaXceed v0.3.2`** (`CTest 11/11 PASS` + live Volta GPU `PASS 1..38`, all 6 P1 fixes included) across **both Server A (Pure PCIe 3.0) and Server B (NVLink 2.0 + Aux)** at **100% pure factory-stock `877.5 MHz` HBM2 clock** (`1,530 MHz` SXM2-16GB / `1,380 MHz` PCIe-32GB, `ECC DBE = 0`, `PCIe AER = 0`, `Xid = 0`).
- **Audit Gate**: **`243` runs** parsed across both servers; **`172/172` JSON outputs passed with `invariance_mismatches = 0`**; **`0` FITQ offload runs triggered scalar CPU fallback (`cpu util = 0.00`)**; all `vx-prefill` sweeps passed with `0 failure(s)`.
- **Strict Protocol**: `sparkDash` EN + `sparkDash-KO` KO (`--each-item --reps 4 --max-tokens 256 --no-think --no-reuse`, Best-of-3 excl. warmup); **100% Lossless (`--no-relax`)** separated from **Full-Accel (`--relax 0.30` + `--opt-in pf_hi`, unshaped `T=0.0`, non-lossless)**; **`T=0.0` vs `T=0.7`** with `E[τ]`; **Free JSON vs Grammar-Guided JSON**; and standalone TTFT-separated **`vx-prefill` (`4K / 16K / 32K`)**.

### 1.5.A `Qwen4-35B-A3B` (`FITQ 4.2bpw / 5.1bpw`) — All PCIe & NVLink (`TP 2 / 3 / 4`, `4+1`) Pure Stock `C=1`

| Topology (`877.5 MHz` Stock) | Model & Drafter | Raw (`T=1`) | EN Struct (`T=0.0` / `0.7`, `E[τ]`) | EN Code (`T=0.0` / `0.7`) | EN Prose (`T=0.0` / `0.7`) | EN JSON Free / Guided (`T=0.0`) | KO Struct (`T=0.0` / `0.7`) | KO Code (`T=0.0` / `0.7`) | KO Prose (`T=0.0` / `0.7`) | KO JSON Free / Guided (`T=0.0`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1×16G` SXM2** (offload) | `4.2` `@emb` | `86.50` | `246.26` / `237.00` (`5.80`) | `216.19` / `207.01` | `162.63` / `152.95` | `205.33` / `148.50` | `245.87` / `236.62` | `214.32` / `213.06` | `152.10` / `122.88` | `207.61` / `149.41` |
| **`1×32G` PCIe** (`0` miss) | `4.2` `DFlash2` | `113.41` | **`379.28`** / `354.38` (`7.73`) | `281.80` / `277.08` | `196.53` / `175.43` | `272.90` / `221.05` | `371.45` / `353.53` | `321.02` / `310.88` | `163.62` / `144.05` | `245.71` / `207.80` |
| **`1×32G` PCIe** (`0` miss) | `5.1` `DFlash2` | `111.01` | **`365.80`** / `357.43` (`7.65/7.97`) | `313.95` / `291.46` | `198.32` / `160.35` | `245.79` / `203.49` | **`373.42`** / `356.72` | `303.42` / `290.88` | `173.70` / `137.85` | `280.40` / `209.82` |
| **`2×16G` PCIe** (`PP-2`) | `4.2` `@emb` | `121.88` | **`345.13`** / `326.54` (`5.54`) | `265.81` / `250.97` | `209.25` / `187.97` | `269.33` / `170.36` | `321.01` / `301.56` | `290.14` / `247.61` | `188.95` / `146.88` | `270.13` / `185.14` |
| **`2×16G` PCIe** (`PP-2`, Fix #3) | `5.1` `@emb` | `119.43` | `314.15` / `293.64` (`4.18`) | `260.26` / `258.71` | `204.31` / `199.22` | `264.74` / `168.97` | **`317.21`** / `298.22` | `283.37` / `232.58` | `181.79` / `150.89` | `283.14` / `174.77` |
| **`16+32G` PCIe** (`PP-2`, Fix #3) | `4.2` `@emb` | `117.18` | **`323.44`** / `304.99` (`5.54`) | `251.35` / `234.86` | `199.42` / `177.54` | `253.94` / `163.40` | `300.14` / `280.92` | `273.62` / `232.15` | `180.94` / `139.26` | `255.67` / `177.56` |
| **`2×16G` NVLink** (`TP-2+EP-2`) | `4.2` `DFlash2` | `148.61` | **`562.87`** / **`521.36`** (`7.97`) | `433.59` / `394.20` | `246.90` / `234.37` | `384.40` / `307.14` | **`561.38`** / `520.13` | `480.27` / `439.61` | `228.57` / `163.29` | `358.34` / `276.74` |
| **`2×16G` NVLink** (`TP-2+EP-2`) | `5.1` `DFlash2` | `146.38` | **`551.60`** / **`511.25`** (`7.97`) | `466.46` / `364.68` | `272.00` / `235.01` | `342.14` / `277.85` | **`548.38`** / `509.09` | `431.61` / `421.56` | `236.01` / `163.58` | `405.97` / `323.99` |
| **`3×16G` NVLink** (Pure `EP-3`) | `4.2` `DFlash2` | `117.97` | **`439.27`** / `416.36` (`7.81/7.89`) | `354.69` / `322.40` | `168.22` / `217.26` | `305.83` / `256.66` | `429.72` / `406.52` | `382.50` / `352.56` | `162.62` / `118.15` | `283.73` / `235.81` |
| **`3×16G` NVLink** (Pure `EP-3`) | `5.1` `DFlash2` | `116.73` | **`434.64`** / `412.44` (`7.89/7.97`) | `327.97` / `331.07` | `231.11` / `178.57` | `272.74` / `231.93` | `433.90` / `412.35` | `367.45` / `369.88` | `195.52` / `151.48` | `280.52` / `250.43` |
| **`3×16G` NVLink** (`PP-3`, Fix #3) | `4.2` `@emb` | `121.56` | `370.45` / `343.63` (`4.55`) | `294.99` / `270.37` | `218.77` / `194.62` | `302.78` / `165.68` | **`388.73`** / `362.05` | `308.76` / `287.72` | `195.86` / `149.72` | `289.93` / `179.64` |
| **`4+0` NVLink** (`TP-4+EP-4`) | `4.2` `DFlash2` | **`167.81`** | **`658.92`** / **`606.06`** (`7.97`) | `523.65` / `465.54` | `309.82` / `215.63` | `441.80` / `341.89` | **`659.15`** / **`606.68`** | `552.58` / `490.25` | `274.42` / `182.72` | `378.85` / `332.15` |
| **`4+0` NVLink** (`TP-4+EP-4`) | `4.2` `DMTP-v4` | `167.81` | `589.43` / `543.00` (`7.73`) | `462.24` / `387.31` | **`324.77`** / **`268.00`** | `425.84` / `318.39` | `589.64` / `542.35` | `520.96` / `444.03` | `256.43` / `196.85` | `400.74` / `324.87` |
| **`4+0` NVLink** (`TP-4+EP-4`) | `5.1` `DFlash2` | **`165.04`** | **`647.91`** / **`595.08`** (`7.97`) | `520.58` / **`527.90`** | `297.49` / `258.43` | `412.54` / `304.20` | **`646.74`** / **`594.49`** | `530.49` / `499.74` | `278.75` / `202.23` | **`485.81`** / `308.08` |
| **`4+0` NVLink** (`TP-4+EP-4`) | `5.1` `DMTP-v4` | `165.04` | `562.05` / `517.02` (`7.50`) | `476.56` / `407.31` | `298.77` / `238.57` | `381.24` / `301.49` | `577.71` / `531.92` | `517.63` / `469.12` | **`284.61`** / `209.87` | `477.30` / **`339.03`** |
| **`4+1` NVLink** (+ Aux V100) | `4.2` `DFlash2` | `167.81` | **`663.16`** / **`607.60`** (`7.97`) | **`533.49`** / `469.50` | `315.61` / `254.77` | **`443.34`** / **`349.67`** | **`662.69`** / **`607.16`** | **`556.21`** / **`517.58`** | `277.11` / `189.64` | `382.90` / `326.28` |
| **`4+1` NVLink** (+ Aux V100) | `5.1` `DFlash2` | `165.04` | **`652.79`** / **`598.24`** (`7.97`) | **`526.24`** / **`531.28`** | `302.96` / `260.26` | `410.37` / `306.24` | **`651.75`** / **`597.67`** | **`535.82`** / `502.84` | `278.62` / `204.72` | **`490.93`** / `309.59` |

### 1.5.B `Qwen3.8-Flash-Next` (`P6 FITQ 3.4 / 3.7 / 4.2 / 5.1bpw` + `NL3-CNY256`) — All PCIe & NVLink Pure Stock `C=1`

| Topology (`877.5 MHz` Stock) | Model & Mode | Raw (`T=1`) | EN Struct (`T=0.0` / `0.7`, `E[τ]`) | EN Code (`T=0.0` / `0.7`) | EN Prose (`T=0.0` / `0.7`) | EN JSON Free / Guided (`T=0.0`) | KO Struct (`T=0.0` / `0.7`) | KO Code (`T=0.0` / `0.7`) | KO Prose (`T=0.0` / `0.7`) | KO JSON Free / Guided (`T=0.0`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1×16G` PCIe** (offload) | `FITQ-3.4` | `50.22` | `110.23` / `108.10` (`3.98`) | `79.72` / `70.50` | `67.54` / `62.27` | `87.34` / `81.68` | **`115.35`** / `112.62` | `78.64` / `77.68` | `66.69` / `64.36` | `84.95` / `76.57` |
| **`1×32G` PCIe** (offload) | `FITQ-3.4` | `48.78` | `116.78` / `114.27` (`3.98`) | `107.78` / `102.66` | `93.22` / `83.23` | `106.46` / `95.26` | **`117.20`** / `114.54` | `108.05` / `103.55` | `87.32` / `77.71` | `109.63` / `95.10` |
| **`1×32G` PCIe** (offload) | `FITQ-3.7` | `48.60` | `114.33` / `112.08` (`3.98`) | `102.69` / `98.75` | `84.07` / `73.66` | `103.02` / `91.84` | **`114.65`** / `112.25` | `102.33` / `99.02` | `88.50` / `78.46` | `103.26` / `93.70` |
| **`2×16G` PCIe** (`PP-2`) | `FITQ-3.4` | `54.56` | `190.74` / `186.53` (`3.84/3.88`) | `148.11` / `143.82` | `105.53` / `94.42` | `131.64` / `100.92` | **`193.78`** / `185.49` | `142.65` / `132.10` | `100.01` / `87.18` | `136.48` / `100.87` |
| **`16+32G` PCIe** (`PP-2`, Fix #6) | `FITQ-3.4` | `52.92` | **`182.65`** / **`182.90`** (`3.81`) | `138.96` / `128.92` | `98.80` / `89.99` | `117.07` / `96.46` | `175.37` / `181.29` | `130.19` / `122.90` | `89.10` / `78.12` | `127.13` / `98.94` |
| **`16+32G` PCIe** (`PP-2`, Fix #6) | `FITQ-3.7` | `52.16` | **`174.13`** / `174.02` (`3.81`) | `125.52` / `132.60` | `93.51` / `86.11` | `124.50` / `97.28` | `166.19` / `168.55` | `124.97` / `126.18` | `83.32` / `81.83` | `136.09` / `100.48` |
| **`16+32G` PCIe** (`PP-2`, Fix #6) | `FITQ-4.2` | `53.45` | `170.83` / **`177.56`** (`3.83`) | `128.53` / `127.28` | `88.14` / `91.48` | `129.17` / `99.26` | **`177.30`** / `173.44` | `128.61` / `128.09` | `85.86` / `93.98` | `136.01` / `103.10` |
| **`16+16+32G` PCIe** (`PP-3`, `0` miss) | `FITQ-3.4` | `70.85` | **`249.03`** / **`238.86`** (`6.07`) | `186.41` / `167.39` | `136.10` / `110.50` | `164.83` / `124.52` | **`222.32`** / `213.36` | `179.80` / `169.94` | `129.28` / `107.65` | `169.50` / `133.29` |
| **`16+16+32G` PCIe** (`PP-3`, `98.3%`) | `FITQ-3.7` | `69.73` | `180.32` / `174.64` (`5.80`) | `140.45` / `145.61` | `112.15` / `99.47` | `141.94` / `121.59` | **`183.71`** / `177.90` | `144.61` / `137.57` | `100.83` / `94.75` | `142.07` / `119.11` |
| **`4×16G` NVLink** (`TP-4+EP-4`) | `FITQ-3.4` | **`114.35`** | **`383.01`** / `362.48` (`7.50`) | `314.80` / `315.18` | `224.10` / `184.05` | `305.88` / `208.22` | **`383.87`** / `363.38` | `331.98` / `308.45` | `188.71` / `168.72` | `259.02` / `209.91` |
| **`1+4` Hybrid** (`5×16G`, `0` miss) | `FITQ-4.2` `s2` | `104.53` | **`390.76`** / **`371.90`** (`10.20`) | `263.72` / `239.54` | `193.42` / `174.23` | `251.66` / `174.84` | **`386.92`** / **`368.31`** | `275.73` / `241.77` | `180.96` / `162.00` | `262.29` / `194.85` |
| **`1+4` Hybrid** (`5×16G`, `0` miss) | `FITQ-4.2` `s1` | `104.53` | `333.48` / `313.81` (`6.07`) | **`284.26`** / `262.36` | `192.51` / `174.90` | `251.00` / `176.63` | `368.50` / `346.42` | **`286.52`** / `265.52` | `177.40` / `165.20` | `259.00` / **`198.80`** |
| **`1+4` Hybrid** (`5×16G`, Fix #4) | `FITQ-5.1` | **`87.83`** | **`327.18`** / **`299.29`** (`3.86`) | `217.70` / `202.42` | `156.52` / `164.19` | `246.45` / `144.70` | **`322.74`** / **`298.08`** | `210.65` / `199.52` | `147.87` / `137.05` | `234.24` / `152.13` |
| **`5×16G` PP-5** *(baseline)* | `FITQ-5.1` | `57.24` | `217.74` / `214.03` (`3.83/3.88`) | `168.58` / `161.91` | `118.15` / `103.14` | `153.73` / `101.27` | `219.63` / `207.55` | `164.84` / `157.73` | `105.86` / `96.21` | `158.67` / `102.47` |
| **`1×16G` SXM2** (offload) | `NL3-CNY256` | `58.85` | `132.56` / `128.90` (`3.98`) | `106.49` / `105.53` | `90.45` / `82.09` | `121.16` / `96.97` | **`139.54`** / `134.93` | `105.98` / `101.98` | `86.86` / `78.67` | `107.72` / `93.03` |
| **`1×32G` PCIe** (offload) | `NL3-CNY256` | `59.11` | `147.31` / `143.59` (`3.98`) | `139.67` / `134.27` | `118.54` / `106.18` | `130.84` / `112.21` | **`148.89`** / `144.30` | `139.01` / `134.34` | `109.56` / `100.90` | `134.00` / `117.47` |
| **`2×16G` NVLink** (`PP-2`) | `NL3-CNY256` | `67.96` | `224.17` / `214.92` (`3.79`) | `181.68` / `163.49` | `125.07` / `117.36` | `144.05` / `114.51` | **`230.36`** / `220.02` | `166.90` / `162.84` | `118.21` / `104.89` | `163.34` / `117.94` |
| **`16+32G` PCIe** (`PP-2`, Fix #6) | `NL3-CNY256` | `65.59` | **`230.02`** / `226.41` (`3.84`) | `154.93` / `174.22` | `112.87` / `109.62` | `136.41` / `114.39` | `214.29` / `216.62` | `168.91` / `163.90` | `110.39` / `100.98` | `155.45` / `122.57` |
| **`3×16G` NVLink** (`PP-3`) | `NL3-CNY256` | `71.44` | **`263.81`** / `263.11` (`3.84/3.86`) | `198.84` / `198.95` | `146.94` / `128.66` | `165.41` / `113.48` | `261.75` / `255.24` | `200.19` / `187.80` | `136.25` / `127.83` | `194.10` / `122.21` |
| **`4×16G` NVLink** (`TP-4+EP-4`) | `NL3-CNY256` | **`114.43`** | **`399.49`** / `376.76` (`7.50`) | `341.06` / `345.24` | `228.21` / `189.41` | `268.05` / `183.34` | **`400.10`** / **`377.11`** | `323.38` / `317.27` | `212.59` / `171.22` | `262.02` / `208.92` |

### 1.5.C Pure Stock (`877.5 MHz`) Multi-Request Batch (`C=8 / C=16`, `rows=128`) & V100 HBM2 Roofline

| Model & Topology (`877.5 MHz` Stock) | Workload | Lossless Steady / **Overlap** | **Full-Accel Steady / Overlap** (`--relax 0.30`) | `tok/win` / Min TTFT | `eqBW` -> `%` of Stock `N×900 GB/s` (`STREAM`) |
|---|---|---:|---:|---:|---:|
| **`Qwen4 4.2bpw` `4+0 NVLink`** | `structured_c16` (`rows=128`) | `1,190.81` / **`1,316.88`** | `1,198.23` / **`1,322.13 tok/s`** | `120.47` / `412 ms` | `4,172.6 GB/s` -> **`115.9%`** (`127.7%`) |
| **`Qwen4 4.2bpw` `4+0 NVLink`** | `code_c16` (`rows=128`) | `1,119.04` / **`1,165.91`** | `1,190.01` / **`1,209.79 tok/s`** | `45.51` / `794 ms` | `3,818.1 GB/s` -> **`106.1%`** (`116.8%`) |
| **`Qwen4 4.2bpw` `4+0 NVLink`** | `prose_c16` (`rows=128`) | `763.70` / `761.20` | `828.18` / **`834.19 tok/s`** | `33.30` / `420 ms` | `2,632.7 GB/s` -> **`73.1%`** (`80.6%`) |
| **`Qwen4 5.1bpw` `4+0 NVLink`** | `structured_c16` (`rows=128`) | `1,170.16` / **`1,293.97`** | `1,183.83` / **`1,307.17 tok/s`** | `119.30` / `419 ms` | `4,290.1 GB/s` -> **`119.2%`** (`131.3%`) |
| **`Qwen4 5.1bpw` `4+0 NVLink`** | `code_c16` (`rows=128`) | `1,079.70` / **`1,142.96`** | `1,163.52` / **`1,225.12 tok/s`** | `47.08` / `801 ms` | `4,020.8 GB/s` -> **`111.7%`** (`123.0%`) |
| **`Qwen4 5.1bpw` `4+0 NVLink`** | `prose_c16` (`rows=128`) | `754.20` / `785.21` | `849.92` / **`890.15 tok/s`** | `42.08` / `425 ms` | `2,921.5 GB/s` -> **`81.2%`** (`89.4%`) |
| **`Qwen4 4.2bpw` `2× NVLink`** | `structured_c16` (`rows=128`) | `975.04` / **`1,077.45`** | `998.85` / **`1,102.51 tok/s`** | `120.47` / `491 ms` | `3,479.5 GB/s` -> **`193.3%`** (`212.9%`) |
| **`Qwen4 4.2bpw` `3× NVLink`** | `structured_c16` (`rows=128`) | `865.09` / **`961.12`** | `900.47` / **`995.19 tok/s`** | `120.47` / `556 ms` | `3,140.8 GB/s` -> **`116.3%`** (`128.1%`) |
| **`Qwen4 4.2 / 5.1` `1×32G PCIe`** | `structured_c16` (`rows=128`) | `476.74` / `523.03` · `461.22` / `506.64` | `492.91` / **`539.51`** · `478.85` / **`524.73`** | `31.92` / `850 ms` | `1,702.7 GB/s` -> **`189.2%`** (`213.6%`) |
| **`P6 4.2bpw` `1+4 Hybrid`** (`0` miss) | `struct / code / prose C=16` | `480.0 / 519.4` · `451.3 / 480.8` · `443.3 / 472.5` | **`499.8 / 540.8`** · **`472.3 / 499.1`** · **`473.0 / 508.3`** | `31.8 / 25.7 / 30.1` | `3,163.7 GB/s` -> **`70.3%`** (`77.4%`) |
| **`P6 5.1bpw` `1+4 Hybrid`** (Fix #4) | `structured_c16` (Prefix-S3) | **`351.05`** / **`379.18`** | `346.28` / `372.81 tok/s` | `16.00` / `965 ms` | `2,307.7 GB/s` -> **`51.3%`** (`56.5%`) |
| **`P6 3.4bpw` `4× NVLink`** (Fix #4) | `structured C=8` (`0` miss) | **`554.96`** / **`594.37`** | — | `16.00` / `311 ms` | `100%` VRAM (`6144/6144` per rank) |
| **`P6 NL3-CNY256` `4× NVLink`** | `structured C=8` (`0` miss) | **`564.64`** / **`607.53`** | `557.22` / `596.83 tok/s` | `16.00` / `311 ms` | `100%` VRAM (`6144/6144` per rank) |
| **`P6 3.4bpw` `16+16+32G PCIe`** | `structured C=8` (`0` miss) | **`341.93`** / **`375.24`** | `340.60` / `372.48 tok/s` | `7.99` / `668 ms` | `100%` static VRAM across 3 PCIe cards |

### 1.5.D Pure `vx-prefill` (`4K / 16K / 32K`, TTFT-Separated, Pure Stock `877.5 MHz`, `0 failure(s)`)

| Model & Topology (`877.5 MHz` Stock) | `def hi+lo` (`4K / 16K / 32K`, `tok/s`) | **`--opt-in pf_hi`** (`4K / 16K / 32K`, `tok/s`) | Notes |
|---|---:|---:|---|
| **`Qwen4 4.2bpw` `4× NVLink`** | `5,630.0 / 4,900.8 / 4,280.8` | **`9,649.3 / 7,989.1 / 6,874.0`** | `H2D 0 bytes` |
| **`Qwen4 5.1bpw` `4× NVLink`** | `5,484.6 / 4,784.6 / 4,203.0` | **`9,617.4 / 7,947.8 / 6,793.2`** | `H2D 0 bytes` |
| **`Qwen4 4.2 / 5.1` `3× NVLink` (Pure `EP-3`, Fix #2)** | `2,969.0 / 2,813.3 / 2,775.1` · `2,903.6 / 2,757.3 / 2,720.7` | **`4,738.1 / 4,372.5 / 4,301.1`** · **`4,710.7 / 4,352.6 / 4,276.0`** | `H2D 0 bytes`, `0 failure(s)` |
| **`Qwen4 4.2 / 5.1` `2× NVLink TP-2`** | `3,679.0 / 3,522.2 / 3,479.3` · `3,553.8 / 3,404.1 / 3,363.2` | **`5,771.8 / 5,429.8 / 5,374.0`** · **`5,715.7 / 5,384.4 / 5,333.6`** | `H2D 0 bytes` |
| **`Qwen4 4.2 / 5.1` `2×16G PCIe PP-2`** | `1,800.2 / 2,312.2 / 2,631.7` · `1,762.4 / 2,269.2 / 2,581.9` | **`2,270.5 / 2,886.2 / 3,367.9`** · **`2,218.5 / 2,826.0 / 3,291.8`** | `H2D 0 bytes` |
| **`Qwen4 4.2` `16+32G PCIe` / `1×32G` / `1×16G`** | `1,751 / 2,110 / 2,269` · `1,677 / 1,620 / 1,609` · `1,667 / 1,658 / 1,645` | **`2,204 / 2,631 / 2,863`** · `2,118 / 2,027 / 2,008` · **`3,190 / 3,032 / 2,988`** | `1×16G` Server B SXM2 |
| **`P6 4.2bpw` `1+4 Hybrid`** (`5×16G`) | `2,463.4 / 2,684.9 / 2,468.3` | **`3,317.2 / 3,653.1 / 3,419.0`** | `H2D 0 bytes` |
| **`P6 5.1bpw` `1+4 Hybrid`** (Fix #5) | **`1,142.3 / 1,870.3 / 2,174.6`** (`4.15×` vs pre-fix) | **`1,283.0 / 2,028.8 / 2,510.0`** (`4.79×`, `+18.7%` vs `PP-5`) | `chunk 8192 / 5 passes`, 4× NVLink `H2D 0 B` |
| **`P6 5.1bpw` `5× PP-5`** *(baseline)* | `823.6 / 1,555.5 / 1,916.5` | `976.0 / 1,771.6 / 2,114.5` | — |
| **`P6 3.4bpw` `4× NVLink`** / **`NL3 4× NVLink`** | `3,054.5 / 2,231.9 / 1,967.7` · `3,574.0 / 2,606.7 / 2,277.2` | **`4,341.7 / 3,195.0 / 2,915.7`** · **`5,069.7 / 3,646.0 / 3,348.4`** | `H2D 0 bytes` |
| **`P6 3.4 / 3.7` `16+16+32G PCIe`** | `1,058.8 / 1,217.4 / 1,344.1` · `1,044.8 / 1,205.2 / 1,331.3` | **`1,374.6 / 1,577.1 / 1,744.0`** · **`1,357.2 / 1,562.5 / 1,730.1`** | `H2D 0 bytes` |
| **`P6 3.4 / 3.7 / 4.2` `16+32G PCIe`** | `876.6 / 1,125.6 / 1,209.9` · `880.4 / 1,151.1 / 1,244.0` · `858.6 / 1,149.2 / 1,248.6` | `1,116.9 / 1,441.1 / 1,549.4` · `1,118.7 / 1,469.2 / 1,588.5` · `1,090.0 / 1,471.3 / 1,604.5` | `NL3 16+32G`: `1,250 / 1,611 / 1,733` |
| **`P6 3.4` `2×16G` / `1×32G` / `1×16G` PCIe** | `909 / 1,345 / 1,457` · `922 / 921 / 920` · `992 / 890 / 874` | **`1,154 / 1,762 / 1,898`** · `1,193 / 1,186 / 1,184` · `1,208 / 1,168 / 1,152` | `NL3 1×32G`: `1,363 / 1,358 / 1,357` |

### 1.5.E Full-Acceleration (`--relax 0.30` + `--opt-in pf_hi`, Unshaped `T=0.0`) Selected Highlights

| Model & Topology (`877.5 MHz` Stock) | EN Struct | EN Code | EN Prose | EN JSON Free | KO Struct | KO Code | KO Prose | KO JSON Free |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen4 4.2bpw` `4+1 NVLink` (`DFlash2`)** | **`661.05`** | **`635.09`** (`+19.0%`) | `337.60` | **`456.44`** | **`660.94`** | **`568.66`** | `214.75` | **`529.38`** (`+38.3%`) |
| **`Qwen4 5.1bpw` `4+1 NVLink` (`DFlash2`)** | **`648.21`** | **`580.50`** (`+10.3%`) | `320.28` | `388.18` | **`647.23`** | **`590.41`** (`+10.2%`) | `262.43` | **`547.11`** (`+11.4%`) |
| **`Qwen4 4.2bpw` `2× NVLink` (`DFlash2`)** | `559.74` | **`530.22`** (`+22.3%`) | **`297.63`** | `387.48` | `557.88` | `476.98` | `186.91` | **`454.48`** (`+26.8%`) |
| **`P6 4.2bpw` `1+4 Hybrid` (`s2` / `s1`)** | **`390.52`** / `332.06` | `290.27` / **`297.89`** | `246.86` / **`247.40`** | **`320.70`** / `302.81` | **`386.91`** / `367.01` | `288.26` / **`293.44`** | **`209.22`** / `208.59` | `305.20` / **`318.42`** |
| **`P6 5.1bpw` `1+4 Hybrid` (Fix #4)** | **`328.21`** | `216.56` | **`188.58`** | **`245.69`** | `317.58` | `209.33` | **`163.90`** | **`245.85`** |
| **`P6 3.4bpw` `4× NVLink`** / **`NL3 4× NVLink`** | `381.14` / `396.25` | `328.91` / `338.40` | `254.60` / `255.55` | `334.49` / `365.06` | `381.83` / `396.94` | `349.61` / `368.56` | `228.89` / `234.18` | `317.55` / `352.28` |
| **`P6 3.4 / 3.7 / 4.2` `16+32G PCIe` (Fix #6)** | **`182.66`** / **`176.78`** / `168.97` | `145.42` / `141.23` / `135.33` | `105.44` / `112.26` / `117.21` | `135.03` / `136.19` / `139.13` | `179.97` / `175.49` / **`180.39`** | `138.97` / `133.92` / `137.74` | `99.22` / `97.20` / `94.16` | **`140.66`** / `140.28` / `137.33` |

*(Note on `Qwen4 DFlash2` `--relax 0.30` `ko_prose`: `relax_r_prose=0.10` alters the generated Korean token path so `E[τ]` can shift `2.58 → 1.95` while `en_prose` rises `+4.9%`; use `--no-relax` for strict target-exact Korean prose or `DMTP-v4` for higher prose acceptance.)*

---

## 1.6 v0.3.3 Pure Stock (`877.5 MHz`) Single-Card `1× V100-16GB` Offload Breakthrough (All-6-Format `int8` Dual-Row AVX2 `FITQ`, `qwen4_popularity.txt` & Offload `DFlash2`/`DMTP`)

All measurements below were collected on **`VoltaXceed v0.3.3`** on **`epyc2` `GPU 0` (`1× Tesla V100-SXM2-16GB`, dedicated PCIe Gen3 x16 `13.1 GB/s`, 100% factory stock `877.5 MHz` HBM2, `300 W`, `ECC DBE = 0`)** under the standard `sparkDash` EN + `sparkDash-KO` KO protocol (`--each-item --reps 4 --max-tokens 256 --no-think --no-reuse`, Best-of-3 excl. warmup).

### 1.6.A Single-Core EPYC `FITQ_T2..T5` Full 8-Wide `int8`-Bias Dual-Row AVX2 Microbenchmark (`H=2560, nn=128`, `inv=0`)

| Format | Scalar (`T=1`) | AVX2 v1 (`T=1`) | **AVX2 v2 `int8+dual-row` (`T=1`)** | **Total Speedup vs Scalar** | **AVX2 v2 `T=4` (`per64n/row` · effBW/core)** |
|---|---:|---:|---:|---:|---:|
| **`FITQ_T2`** | `5,224.4 us` | `258.9 us` | **`189.9 us`** (`94.9 us/64n`) | **`27.51×`** | **`44.1 us`** (`2.96 GB/s/core`) |
| **`FITQ_T2P5`** | `4,714.3 us` | `275.8 us` | **`206.3 us`** (`103.2 us/64n`) | **`22.85×`** | **`45.0 us`** (`3.58 GB/s/core`) |
| **`FITQ_T3`** | `4,925.5 us` | `280.8 us` | **`208.9 us`** (`104.5 us/64n`) | **`23.58×`** | **`49.7 us`** (`3.86 GB/s/core`) |
| **`FITQ_T3P5`** *(P6 3.4/3.7)* | `5,644.5 us` | `286.4 us` | **`230.0 us`** (`115.0 us/64n`) | **`24.54×`** | **`51.5 us`** (`4.32 GB/s/core`) |
| **`FITQ_T4`** *(4.2bpw)* | `5,559.2 us` | `303.9 us` | **`237.9 us`** (`118.9 us/64n`) | **`23.37×`** | **`50.4 us`** (`5.03 GB/s/core`) |
| **`FITQ_T5`** *(5.1bpw)* | `5,514.4 us` | `346.4 us` | **`289.0 us`** (`144.5 us/64n`) | **`19.08×`** | **`54.5 us`** (`5.78 GB/s/core`) |

### 1.6.B `Qwen4-35B-A3B` `FITQ-4.2bpw` (`21.6 GB` Offload on `1× V100-SXM2-16GB`, Pure Stock `877.5 MHz`)

| Mode & Drafter (`877.5 MHz` Stock) | Raw (`T=1`) | EN Struct (`T=0.0` / `0.7`, `E[τ]`) | EN Code (`T=0.0` / `0.7`) | EN Prose (`T=0.0` / `0.7`) | EN JSON Free / Guided (`T=0.0`) | KO Struct (`T=0.0` / `0.7`) | KO Code (`T=0.0` / `0.7`) | KO Prose (`T=0.0` / `0.7`) | KO JSON Free / Guided (`T=0.0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v0.3.2` Baseline (`@emb`, lossless)** | `86.50` | `246.26` / `237.00` (`5.80`) | `216.19` / `207.01` | `162.63` / `152.95` | `205.33` / `148.50` | `245.87` / `236.62` | `214.32` / `213.06` | `152.10` / `122.88` | `207.61` / `149.41` |
| **`v0.3.3` `@emb` (lossless)** | **`89.84`** | `258.95` / `250.13` (`5.80`) | `198.15` / `184.97` | **`167.10`** / `143.88` | `196.42` / `150.52` | `238.22` / `231.47` | `203.47` / `192.30` | `153.49` / `124.89` | `195.53` / `154.12` |
| **`v0.3.3` `DMTP-v4` (lossless, `T=0.0`, 0 aux GPU)** | `89.84` | **`320.57`** (`7.50`) | `229.82` (`5.10`) | `149.55` (`2.77`) | `206.83` / `177.92` | **`291.28`** (`7.50`) | `226.58` (`6.12`) | `148.41` (`2.77`) | `202.78` / **`189.37`** (`+26.7%`) |
| **`v0.3.3` `DFlash2` (100% lossless, `chunk 102.5 us`)** | `89.84` | **`361.92`** / **`349.72`** (`7.65/7.81`, **`+47.0%`**) | **`239.91`** / **`226.73`** | `163.41` / `150.84` | **`214.60`** / **`179.96`** (`+21.2%`) | **`332.83`** / **`322.49`** (`7.97`, **`+35.4%`**) | **`268.29`** / **`240.18`** (**`+25.2%`**) | `142.83` / `125.48` | `204.26` (`T=0.7` **`234.51`**) / **`187.54`** (`+25.5%`) |
| **`v0.3.3` `DFlash2` Full-Accel (`--relax 0.30`, `T=0.0`)** | — | **`354.36`** (`7.57`) | **`275.33`** (`6.22`) | **`183.56`** (`3.04`) | **`221.20`** / `178.79` | **`328.38`** (`7.97`) | **`258.07`** (`6.54`) | **`148.28`** (`2.42`) | **`249.61`** / `182.95` |

### 1.6.C `Qwen3.8-Flash-Next` (`P6 FITQ-3.4bpw` `55 GB` & `FITQ-3.7bpw` `60.1 GB` on `1× V100-SXM2-16GB`, Same-GPU A/B, Pure Stock `877.5 MHz`)

| Model & Mode (`877.5 MHz` Stock, `--no-relax` unless noted) | CPU Path (`chunk`, `CPU \|\| PCIe`) | EN Struct (`T=0.0` / `0.7`) | EN Code (`T=0.0` / `0.7`) | EN Prose (`T=0.0` / `0.7`) | EN JSON Free / Guided (`T=0.0`) | KO Struct (`T=0.0` / `0.7`) | KO Code (`T=0.0` / `0.7`) | KO Prose (`T=0.0` / `0.7`) | KO JSON Free / Guided (`T=0.0`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`FITQ-3.4` Default (`slots=8, ctx=8192`) — `scalar` (`v0.3.2`)** | `2610 us` (`0% \|\| 100%`) | `88.26` | `49.11` | `44.63` | `57.87` / `53.03` | `93.06` | `49.43` | `47.64` | `53.53` / `50.45` |
| **`FITQ-3.4` Default (`slots=8, ctx=8192`) — `v0.3.3` AVX2 v2** | **`115.9 us` (`47% \|\| 53%`, `ewma -40%`)** | **`109.41`** (`+24.0%`) | **`79.68`** (**`+62.2%`**) | **`61.02`** (`+36.7%`) | **`81.53`** (`+40.9%`) / **`72.34`** | **`105.18`** (`+13.0%`) | **`76.27`** (**`+54.3%`**) | **`61.16`** (`+28.4%`) | **`77.83`** (`+45.4%`) / **`73.14`** (`+45.0%`) |
| **`FITQ-3.4` `slots=1, ctx=4096` — `scalar` (`v0.3.2`)** | `2615 us` (`0% \|\| 100%`) | `113.68` | `78.75` | `67.16` | `86.98` / `79.24` | `109.62` | `78.78` | `65.73` | `80.71` / `75.57` |
| **`FITQ-3.4` `slots=1, ctx=4096` — `v0.3.3` AVX2 v2 (lossless)** | **`148.0 us` (`46% \|\| 54%`, `split 0 1 2 2`)** | **`120.07`** / `114.60` | **`93.12`** / **`93.19`** (`+18.2%`) | **`78.09`** / `71.01` (`+16.3%`) | **`97.37`** / **`85.76`** (`+11.9%`) | **`113.29`** / `110.63` | **`96.24`** / **`92.76`** (**`+22.2%`**) | **`74.13`** / `71.90` (`+12.8%`) | **`93.69`** / **`86.36`** (`+16.1%`) |
| **`FITQ-3.4` `slots=1, ctx=4096` — `v0.3.3` Full-Accel (`--relax 0.30`)** | `145.9 us` (`46% \|\| 54%`) | **`120.07`** | **`96.44`** | **`87.59`** | **`99.59`** / **`87.16`** | `110.47` | **`97.75`** | **`80.57`** | **`96.55`** / **`85.23`** |
| **`FITQ-3.7` (`60.1 GB`, mixed `T3P5+T4`) `slots=1` — `v0.3.3` AVX2 v2** | **`135.1 us` (`50% \|\| 50%`, `ws_lend 3.91 GB`)** | **`113.93`** | **`86.18`** | **`66.60`** | **`88.82`** / **`84.07`** | **`107.37`** | **`92.70`** | **`74.40`** | **`92.91`** / **`83.94`** |

---

## 2. Stock Clock (`877.5 MHz`) — 9-Topology Matrix (`Flash-Next NL3-CNY256`, `55.5 GB` Core)

> **Historical Note**: Sections 2 and 3 archive earlier `v0.1.7–v0.2.0` pure-stock baselines on legacy `#120` / `4-domain` / `bench12` prompt suites; see [Section 1.5](#15-v032-pure-stock-8775-mhz-all-topology-benchmarks-baseline-v032-243-runs) above for current **`v0.3.2`** pure-stock `sparkDash` / `sparkDash-KO` all-topology results.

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

### 5.6 `v0.3.0` Practical `4.2bpw` & `5.1bpw` `sparkDash` / `sparkDash-KO` Benchmarks & V100 Physical Roofline

`v0.3.0` combines PR #18 (`2× NVLink` `ss4`, single-GPU all-VRAM spec & safety fixes), PR #19 (`R=1` decode fusions, VRAM PLE, `FITQ-SP` cuBLAS MoE prefill, and S4 FP16 glue), PR #20 (`128K` bilingual compact vocab auto-discovery, batched `DFlash2` `T>0` lossless verification, grammar-guided `vx bench` & Best-of-3 GOLD summaries, and sliced top-k), and the `pf_engine.cuh` `sub <= 4096` fix for multi-GPU `--opt-in pf_hi`.

> **Measurement Protocol & Server B Clock Disclosure**: All decode/speculative rows below use the committed `benchmarks/prompts/qwen4_35b/sparkdash/` (EN) and `sparkdash_ko/` (KO) suites (`max_tokens=256`, `--no-relax` **100% lossless**, `--no-think`, `--no-reuse`, Best-of-3 excluding warmup, exact `E[τ]` from `/metrics`, separating `T=0.0` vs `T=0.7` and free JSON vs Grammar-Guided JSON). Hardware: Server B (`Tesla V100-SXM2-16GB`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `ECC DBE = 0`): **GPU 2 (`877.5 MHz` pure stock, `817 GB/s` STREAM — TP-2 / TP-4 barrier rank 0)**, GPU 3/4 (`1,053 MHz`, `976 GB/s`), GPU 5 (`1,080 MHz`, `1,001 GB/s`), GPU 1 (`1,026 MHz`, `953–960 GB/s`, used for `4+1` aux drafter, `1+4 Hybrid` Stage 0, and `1×` `vx-prefill`).

#### A. `Qwen4-35B-A3B` (`4.2bpw` & `5.1bpw`, 100% Lossless `--no-relax`, `sparkDash` EN + `sparkDash-KO` KO)

| Model & V100 NVLink Topology | Spec Mode (`T=0.0` / `T=0.7` Lossless) | EN Struct (`E[τ]`) | EN Code (`E[τ]`) | EN Prose (`E[τ]`) | EN JSON Free / Guided | KO Struct (`E[τ]`) | KO Code (`E[τ]`) | KO JSON Free / Guided |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen4 4.2bpw` `2× NVLink`** | Raw (`--no-drafter`, `T=0.0`) | `152.60` (`1.00`) | `149.58` (`1.00`) | — | — | `146.67` (`1.00`) | — | — |
| **`Qwen4 4.2bpw` `2× NVLink`** | `@embedded` MTP (`T=0.0` / `T=0.7`) | `496.40` (`11.09`) / `408.78` | `299.19` / `316.29` | `234.25` / `251.48` | `310.06` / `186.52` | `453.82` (`11.59`) / `412.17` | `292.41` / `270.05` | `372.90` / `212.53` |
| **`Qwen4 4.2bpw` `2× NVLink`** | `DFlash2 128K` (`T=0.0` / `T=0.7`) | **`587.03`** (`7.97`) / **`498.29`** | `440.75` / `427.55` | `263.84` / `220.68` | `369.73` / `291.87` | **`538.19`** (`7.97`) / `487.81` | `448.29` / `418.67` | `314.89` / `278.93` |
| **`Qwen4 5.1bpw` `2× NVLink`** | Raw (`--no-drafter`, `T=0.0`) | `153.92` (`1.00`) | `154.43` (`1.00`) | — | — | `153.93` (`1.00`) | — | — |
| **`Qwen4 5.1bpw` `2× NVLink`** | `DFlash2 128K` (`T=0.0` / `T=0.7`) | **`585.25`** (`7.97`) / **`543.28`** | `463.45` / **`489.73`** | `289.13` / `270.80` | `363.01` / `255.25` | **`578.73`** (`7.97`) / **`539.90`** | `455.30` / `439.97` | `427.93` / `294.78` |
| **`Qwen4 4.2bpw` `4+0 NVLink`** | Raw (`--no-drafter`, `T=0.0`) | `174.71` (`1.00`) | `174.30` (`1.00`) | — | — | `171.97` (`1.00`) | — | — |
| **`Qwen4 4.2bpw` `4+0 NVLink`** | `DFlash2 128K` (`T=0.0` / `T=0.7`) | **`700.06`** (`7.97`) / **`611.25`** | `511.15` / `560.26` | `239.55` / `299.37` | `453.64` / `346.58` | **`669.87`** (`7.97`) / **`605.90`** | `552.35` / `509.90` | `481.86` / `358.71` |
| **`Qwen4 4.2bpw` `4+0 NVLink`** | `DMTP-v4 128K` (`T=0.0` / `T=0.7`) | `622.88` (`7.73`) / `557.79` | `496.94` / `453.54` | **`334.08`** (`3.45`) / `314.02` | `425.01` / `195.51` | `597.26` (`7.73`) / `545.97` | `492.45` / `464.25` | `480.55` / `216.32` |
| **`Qwen4 5.1bpw` `4+0 NVLink`** | Raw (`--no-drafter`, `T=0.0`) | `172.06` (`1.00`) | `170.22` (`1.00`) | — | — | `167.05` (`1.00`) | — | — |
| **`Qwen4 5.1bpw` `4+0 NVLink`** | `DFlash2 128K` (`T=0.0` / `T=0.7`) | **`686.56`** (`7.97`) / **`596.57`** | **`599.34`** (`6.71`) / `509.97` | `304.60` / `327.99` | `412.39` / `312.56` | **`643.00`** (`7.97`) / `582.02` | `525.18` / `487.67` | `381.84` / `313.17` |
| **`Qwen4 4.2bpw` `4+1 NVLink`** | `DFlash2 128K` (`T=0.0` / `T=0.7`) | **`727.26`** (`7.97`) / `595.86` | `531.40` / **`557.80`** | `241.82` / `266.72` | `428.28` / **`354.07`** | `632.14` (`7.97`) / `579.58` | `521.93` / `487.93` | `457.01` / **`354.78`** |
| **`Qwen4 4.2bpw` `4+1 NVLink`** | `DMTP-v4 128K` (`T=0.0` / `T=0.7`) | `654.10` (`7.73`) / `595.65` | `522.51` / `472.78` | **`359.61`** (`3.35`) / **`357.13`** | **`472.42`** / `210.84` | **`643.40`** (`7.73`) / **`594.00`** | **`550.88`** / `518.11` | **`536.77`** / `232.09` |
| **`Qwen4 5.1bpw` `4+1 NVLink`** | `DFlash2 128K` (`T=0.0` / `T=0.7`) | **`722.17`** (`7.97`) / `596.29` | **`631.08`** (`6.71`) / `507.17` | **`352.23`** (`3.00`) / `258.06` | `438.08` / `328.19` | `631.99` (`7.97`) / `572.91` | `515.31` / `484.32` | `393.77` / `319.84` |
| **`Qwen4 5.1bpw` `4+1 NVLink`** | `DMTP-v4 128K` (`T=0.0` / `T=0.7`) | `636.46` (`7.73`) / `514.22` | `517.03` / `444.85` | `290.59` / `293.54` | `379.48` / `217.57` | `554.22` (`7.50`) / `484.02` | `442.42` / `439.61` | `363.90` / `225.79` |

- **Batched `C=16` (`4+0 NVLink` `DFlash2 128K`, `T=0.0` Lossless)**:
  - **`Qwen4 4.2bpw`**: `structured_c16` **`824.95 tok/s`** overlap-dec (`753.91` steady-sum, `TTFT 597 ms`) · `code_c16` **`810.02 tok/s`** overlap-dec (`717.57` steady-sum)
  - **`Qwen4 5.1bpw`**: `structured_c16` **`811.98 tok/s`** overlap-dec (`740.72` steady-sum, `TTFT 602 ms`) · `code_c16` **`788.23 tok/s`** overlap-dec (`708.39` steady-sum)

#### B. `Qwen3.8-Flash-Next` (`P6-Uncensored` `4.2bpw` & `5.1bpw`, 100% Lossless `--no-relax`)

| Model & V100 Topology | Parallelism & Spec Mode (`T=0.0` / `T=0.7`) | EN Struct (`E[τ]`) | EN Code (`E[τ]`) | EN Prose (`E[τ]`) | EN JSON Free / Guided | KO Struct (`E[τ]`) | KO Code (`E[τ]`) | KO JSON Free / Guided |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`P6 4.2bpw` `1+4 NVLink Hybrid`** (`5×16G`, **100% ALL-VRAM `0` miss**) | Raw (`--no-drafter`, `T=0.0`, `--slots 2`) | **`113.16`** (`1.00`) | `109.15` (`1.00`) | — | — | `108.13` (`1.00`) | — | — |
| **`P6 4.2bpw` `1+4 NVLink Hybrid`** (`5×16G`, **100% ALL-VRAM `0` miss**) | TP-4 Sharded MTP (`T=0.0` / `T=0.7`) | **`434.33`** (`10.62`) / **`342.68`** | **`271.01`** (`7.73`) / `249.42` | **`182.27`** (`2.66`) / `162.40` | `226.14` / `102.92` (`T=0.7`: `189.78`) | **`329.42`** (`9.44`) / `307.98` | **`260.90`** (`7.97`) / `228.67` | **`244.65`** / `139.32` (`T=0.7`: `147.39`) |
| **`P6 4.2bpw` `4× NVLink`** (`4×16G`) | `PP-4` Raw (`T=0.0`) / Native MTP (`T=0.0`) | `60.67` / `236.04` (`3.86`) | `60.72` / `171.49` (`3.40`) | `121.15` (`2.74`) | `168.69` / `125.29` | `60.58` / `224.97` (`3.86`) | `168.50` (`3.40`) | `170.83` / `109.38` |
| **`P6 5.1bpw` `5× V100`** (`5×16G`, `--parallel auto`) | `PP-5` Raw (`T=0.0`) | **`64.41`** (`1.00`) | `64.40` (`1.00`) | — | — | `64.37` (`1.00`) | — | — |
| **`P6 5.1bpw` `5× V100`** (`5×16G`, `--parallel auto`) | `PP-5` Native MTP (`T=0.0` / `T=0.7`) | **`239.29`** (`3.92`) / `227.47` | **`180.71`** (`3.40`) / `178.47` | `126.65` (`2.68`) / `117.73` | `174.62` / `125.90` | **`229.78`** (`3.86`) / `217.96` | `172.78` (`3.35`) / `171.11` | `157.05` / `146.65` |
| **`P6 5.1bpw` `4× NVLink`** (`4×16G`) | `PP-4` Raw (`T=0.0`) | `58.85` (`1.00`) | `58.89` (`1.00`) | — | — | `58.84` (`1.00`) | — | — |

#### C. Pure Prefill (`vx-prefill` `1× V100`) & Multi-GPU S4 Prefill (`4× NVLink` / `1+4 Hybrid`, `4K / 16K / 32K`)

| Model & Topology | Tool & Mode | `4K` (`tok/s`) | `16K` (`tok/s`) | `32K` (`tok/s`) | Notes |
|---|---|---:|---:|---:|---|
| **`Qwen4 4.2bpw` `1× V100`** | `vx-prefill` (`def hi+lo` / `--opt-in pf_hi`) | `1,988.2` / **`3,228.9`** | `1,970.9` / **`3,323.7`** | `1,700.2` / **`2,840.1`** | `GPU waited for experts 0.000–0.001 s` |
| **`Qwen4 5.1bpw` `1× V100`** | `vx-prefill` (`def hi+lo` / `--opt-in pf_hi`) | `2,036.3` / **`2,236.6`** | `2,053.8` / **`3,235.1`** | `1,762.5` / **`2,775.8`** | `GPU waited for experts 0.001 s` (`16K/32K`) |
| **`Qwen4 4.2bpw` `4× NVLink`** | S4 `TP+EP` (`def hi+lo` / `--opt-in pf_hi`) | **`6,163.2`** / **`11,552.9`** | **`4,822.7`** / **`9,359.6`** | **`4,325.1`** / **`8,211.8`** | `4K pf_hi`: `TTFT 352 ms` (**`+86.6%`** vs `v0.2.0` `6,190`) |
| **`Qwen4 5.1bpw` `4× NVLink`** | S4 `TP+EP` (`def hi+lo` / `--opt-in pf_hi`) | **`5,708.1`** / **`11,455.4`** | **`4,482.7`** / **`8,371.4`** | **`4,110.4`** / **`7,628.5`** | `4K pf_hi`: `TTFT 355 ms`, `32K`: `4.29 s` |
| **`P6 4.2bpw` `1× V100`** | `vx-prefill` (`def hi+lo`, 65 GB PCIe stream) | `478.3` | `481.1` | `480.4` | `6.68 GB/s` PCIe link saturated |
| **`P6 5.1bpw` `1× V100`** | `vx-prefill` (`def hi+lo`, 79 GB PCIe stream) | `375.3` | `376.7` | `374.5` | `6.68 GB/s` PCIe link saturated |
| **`P6 4.2bpw` `1+4 Hybrid`** (`5×16G`, `0` miss) | S4 Hybrid (`def hi+lo` / `--opt-in pf_hi`) | `2,512.1` / **`3,577.3`** | `2,732.7` / **`3,852.1`** | `2,596.2` / **`3,745.1`** | **`5.7×`** (`def`) / **`8.0×`** (`pf_hi`) vs `1×` stream |

#### D. V100-SXM2-16GB Physical HBM2 Roofline Efficiency (`v0.3.0` Practical `4.2bpw` & `5.1bpw`)

Reference physical ceilings on stock `877.5 MHz` V100-SXM2 (rank-0 barrier GPU 2): **`900 GB/s`** theoretical HBM2 spec · **`886 GB/s`** pure `LDG.E.128` RO · **`817 GB/s`** probed STREAM.

| Roofline Layer | Practical Model & Topology | Measured Speed / BW | `%` of Physical Limit | Limiting Physics |
|---|---|---|---|---|
| **Kernel Dense GEMV (`Q8S`)** | `Dec<T_Q8S>` (Stock `877.5 MHz` GPU 2) | **`892 GB/s`** (`0/0` bit diffs) | **`99.1%`** of `900 GB/s` peak (`109.2%` STREAM) | Pure HBM2 read-only saturation |
| **Live 48L `FITQ-SP` MoE (`R=8`)** | `4× NVLink` zero-SMEM split-plane | **`~549 GB/s/rank`** | **`61.0%`** of `900 GB/s` (`67.2%` STREAM) | FWHT-128 decode + SwiGLU + 96 launches |
| **Multi-GPU `R=1` Raw Decode** | `P6 4.2bpw` `1+4 Hybrid` (`5×16G`, `0` miss) | **`113.16 tok/s`** (`8.82 ms`, `663 GB/s` agg) | **`102.7%`** of `s7` HW floor (`9.06 ms`) | Small-tensor launches + 48L NVLink barriers |
| **Multi-GPU `R=1` Raw Decode** | `Qwen4 4.2/5.1bpw` `2×` / `4× NVLink` | `152.6–154.4` (`2×`) / `174.7–172.1 tok/s` (`4×`) | `29.6–31.0%` (`2×`) / `16.9–17.3%` (`4×`) STREAM/rank | ~560 small launches + 80 NVLink `LL16` barriers dominate `R=1` |
| **Lossless `R=8` Spec (`DFlash2`)** | `Qwen4 4.2 / 5.1bpw` `2× NVLink` (`T=0.0`) | **`587.0 / 585.3 tok/s`** (`eqBW 1,853 / 1,921 GB/s`) | **`102.9% / 106.7%`** of `2×900 GB/s` R=1 wall | `R=8` verification amortizes launches past `R=1` HBM wall |
| **Lossless `R=8` Spec (`DFlash2`)** | `Qwen4 4.2 / 5.1bpw` `4+1 NVLink` (`T=0.0`) | **`727.3 / 722.2 tok/s`** (`eqBW 2,295 / 2,370 GB/s`) | **`63.8% / 65.8%`** of `4×900 GB/s` (`72.3–74.0%` at `C=16`) | `4.16×–4.20×` over 4G Raw (`C=16`: `825.0 / 812.0 tok/s`) |
| **Lossless `1+4 Hybrid` MTP** | `P6 4.2bpw` `5×16G` (`0` miss, `T=0.0`) | **`434.3 tok/s`** (`eqBW 2,540 GB/s`, `E[τ]=10.62`) | **`56.4%`** of `5×900 GB/s` (`3.84×` vs Hybrid Raw) | 122B MoE 100% ALL-VRAM + TP-4 sharded MTP |

### 5.7 `v0.3.1` TRUE Full-Batch `C=16` (`rows=128`), Prefix-S3 `1+4 Hybrid`, L1 Grammar Fix & Roofline Breakthrough

`v0.3.1` ports all remaining Volta-applicable (`sm_70`) optimizations from AmpereXceed, raises batched `DFlash2` / `spec_step_runtime` multi-request row capacity from `64 → 128` (`C=16 × 8` full-batch), unlocks **Prefix-S3 Offload `1+4 NVLink Hybrid`** for `>80 GB` models on `5× 16 GB` V100s (`src/multi/{split_plan.cpp,multi_engine.cpp}`), fixes the P0 L1 pipeline-overlap GBNF/JSON grammar violation (`src/spec/spec_step_runtime.cuh`), and eliminates phantom multi-GPU `5.48 GB` workspace over-reservation in `vx-prefill --stages` (`src/cli/vx_pf_cmd.cpp`).

> **Measurement Protocol & Exact Server B Clock Disclosure**: **Tables A–E** use the committed `benchmarks/prompts/qwen4_35b/sparkdash/` (EN) and `sparkdash_ko/` (KO) suites (`max_tokens=256`, `--no-relax` **100% lossless**, `0` invariance mismatches, `--no-think`, `--no-reuse`, Best-of-3 excluding warmup, exact `E[τ]` from `items_summary`, separating `T=0.0` vs `T=0.7` and Free JSON vs Grammar-Guided JSON), and standalone multi-GPU `vx-prefill --stages` (`4K / 16K / 32K`, Best-of-3); **Table F** separately reports **quality-gated, non-lossless Full-Acceleration (`--relax 0.30` + `--opt-in pf_hi`)** on unshaped `T=0.0` runs. Hardware: Server B (`Tesla V100-SXM2-16GB`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `ECC DBE = 0`, `CTest 11/11 PASS`): **GPU 2 (`877.5 MHz` pure stock, `817 GB/s` STREAM — TP-2 / TP-4 barrier rank 0)**, GPU 1 (`1,026 MHz`, `953 GB/s`, `4+1` aux / `1+4 Hybrid` Stage 0), GPU 3/4 (`1,053 MHz`, `976 GB/s`), GPU 5 (`1,080 MHz`, `1,001 GB/s`). Note: GPU 2 hits `73°C` (`hw_thermal_slowdown`) during the tail of uninterrupted 20-item `C=1` sweeps, whereas `C=16` runs cool (`~50°C`) and unthrottled.

#### A. `Qwen4-35B-A3B` `C=1` Lossless (`4.2bpw` & `5.1bpw`, `sparkDash` EN + `sparkDash-KO` KO, `--no-relax`)

> Every `T=0.0` / `T=0.7` cell reports `peak tok/s (E[τ])` from Best-of-3 excluding warmup (`0` invariance mismatches).

| Model & NVLink Topology | Spec Mode (`T=0.0` / `T=0.7` Lossless) | EN Struct (`E[τ]`) | EN Code (`E[τ]`) | EN Prose (`E[τ]`) | EN JSON Free / Guided (`E[τ]`) | KO Struct (`E[τ]`) | KO Code (`E[τ]`) | KO JSON Free / Guided (`E[τ]`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen4 4.2bpw` `2× NVLink`** | Raw (`T=0.0`) | `138.86` (`1.00`) | `128.14` (`1.00`) | `153.68` (`1.00`) | — | `152.85` (`1.00`) | — | — |
| **`Qwen4 4.2bpw` `2× NVLink`** | `DFlash2 128K` (`T=0.0` / `T=0.7`) | **`604.08`** (`7.92`) / `481.89` (`8.00`) | `359.32` (`5.19`) / `298.04` (`4.57`) | `223.79` (`2.79`) / `187.23` (`2.56`) | `297.53` (`4.00`) / `252.75` (`4.34`) · `0.7`: `275.49` (`3.98`) / `242.41` (`4.29`) | `451.10` (`8.00`) / `426.76` (`8.00`) | `371.86` (`6.35`) / `349.31` (`6.40`) | `288.10` (`4.09`) / `252.56` (`4.57`) · `0.7`: `306.97` (`5.12`) / `247.54` (`4.39`) |
| **`Qwen4 5.1bpw` `2× NVLink`** | Raw (`T=0.0`) | `137.07` (`1.00`) | `128.33` (`1.00`) | `149.98` (`1.00`) | — | `149.80` (`1.00`) | — | — |
| **`Qwen4 5.1bpw` `2× NVLink`** | `DFlash2 128K` (`T=0.0` / `T=0.7`) | **`580.37`** (`8.00`) / `459.80` (`7.84`) | `399.93` (`6.40`) / `341.34` (`5.45`) | `226.75` (`2.86`) / `189.75` (`2.67`) | `274.42` (`3.76`) / `240.70` (`4.09`) · `0.7`: `251.00` (`3.71`) / `243.09` (`4.60`) | `446.51` (`8.00`) / `422.43` (`8.00`) | `344.11` (`5.73`) / `345.62` (`6.56`) | `321.44` (`5.37`) / `279.32` (`5.82`) · `0.7`: `311.36` (`5.61`) / `242.12` (`5.02`) |
| **`Qwen4 4.2bpw` `4+0 NVLink`** | Raw (`--no-drafter`, `T=0.0`) | **`184.68`** (`1.00`) | `183.69` (`1.00`) | `183.29` (`1.00`) | — | `183.35` (`1.00`) | — | — |
| **`Qwen4 4.2bpw` `4+0 NVLink`** | `DFlash2 128K` (`T=0.0` / `T=0.7`) | **`738.13`** (`8.00`) / **`679.31`** (`8.00`) | **`547.63`** (`5.77`) / `513.40` (`5.82`) | **`331.50`** (`2.81`) / `310.62` (`2.98`) | **`470.05`** (`4.65`) / **`371.50`** (`5.22`) · `0.7`: `423.32` (`4.74`) / `335.90` (`4.65`) | **`703.11`** (`8.00`) / **`653.16`** (`8.00`) | **`584.56`** (`6.56`) / `521.83` (`6.40`) | `400.15` (`4.06`) / **`345.02`** (`4.92`) · `0.7`: **`452.47`** (`5.33`) / `342.95` (`5.02`) |
| **`Qwen4 4.2bpw` `4+0 NVLink`** | `DMTP-v4 128K` (`T=0.0` / `T=0.7`) | `649.25` (`7.76`) / `591.74` (`7.76`) | `441.53` (`5.33`) / `385.83` (`5.12`) | `297.92` (`2.93`) / `250.77` (`2.77`) | `387.24` (`4.99`) / **`307.54`** (`5.09`, **`+57.3%`**) · `0.7`: `344.60` (`4.86`) / `279.33` (`4.65`) | `509.50` (`7.76`) / `483.72` (`7.76`) | `434.82` (`6.24`) / `398.75` (`6.14`) | `352.90` (`4.65`) / **`292.21`** (`5.09`, **`+35.1%`**) · `0.7`: `340.63` (`5.26`) / **`307.54`** (`5.69`) |
| **`Qwen4 5.1bpw` `4+0 NVLink`** | Raw (`--no-drafter`, `T=0.0`) | **`175.72`** (`1.00`) | `170.97` (`1.00`) | `166.05` (`1.00`) | — | `161.63` (`1.00`) | — | — |
| **`Qwen4 5.1bpw` `4+0 NVLink`** | `DFlash2 128K` (`T=0.0` / `T=0.7`) | **`711.95`** (`8.00`) / **`655.01`** (`8.00`) | `509.98` (`5.95`) / `510.37` (`7.11`) | `295.74` (`2.95`) / `236.86` (`2.56`) | `351.07` (`4.11`) / `298.75` (`4.41`) · `0.7`: `359.02` (`4.57`) / `323.34` (`4.77`) | **`581.71`** (`8.00`) / `545.69` (`8.00`) | `481.12` (`6.45`) / `438.93` (`6.51`) | **`418.75`** (`5.61`) / `283.43` (`4.68`) · `0.7`: `395.92` (`5.73`) / `272.62` (`4.36`) |
| **`Qwen4 5.1bpw` `4+0 NVLink`** | `DMTP-v4 128K` (`T=0.0` / `T=0.7`) | `614.85` (`7.53`) / `529.03` (`7.53`) | `436.09` (`5.77`) / `392.03` (`5.69`) | `276.43` (`3.00`) / `243.12` (`2.90`) | `363.36` (`4.57`) / `302.04` (`5.02`) · `0.7`: `328.02` (`4.86`) / `283.37` (`4.83`) | `499.19` (`7.76`) / `468.38` (`7.76`) | `430.25` (`6.24`) / `412.00` (`6.74`) | `397.09` (`5.91`) / `297.93` (`5.57`) · `0.7`: `355.63` (`5.69`) / `290.97` (`5.45`) |
| **`Qwen4 4.2bpw` `4+1 NVLink`** | `DFlash2 128K` (`T=0.0` / `T=0.7`) | **`732.19`** (`8.00`) / `658.81` (`8.00`) | `508.48` (`5.82`) / `447.27` (`5.82`) | `281.39` (`2.77`) / `269.39` (`2.98`) | `382.51` (`4.49`) / `340.89` (`5.15`) · `0.7`: `345.46` (`4.54`) / `305.43` (`4.49`) | `576.05` (`8.00`) / `533.14` (`8.00`) | `474.11` (`6.40`) / `456.45` (`6.74`) | `335.81` (`4.09`) / `291.10` (`4.74`) · `0.7`: `382.83` (`5.45`) / `302.03` (`5.02`) |
| **`Qwen4 4.2bpw` `4+1 NVLink`** | `DMTP-v4 128K` (`T=0.0` / `T=0.7`) | `645.21` (`7.76`) / `567.75` (`7.76`) | `421.87` (`5.45`) / `362.94` (`4.99`) | `262.91` (`2.81`) / `241.67` (`2.87`) | `376.95` (`4.89`) / `296.52` (`4.95`) · `0.7`: `339.14` (`4.83`) / `273.09` (`4.49`) | `503.96` (`7.76`) / `474.54` (`7.76`) | `429.86` (`6.30`) / `396.38` (`6.14`) | `361.38` (`4.60`) / `287.90` (`5.02`) · `0.7`: `336.19` (`5.22`) / `303.85` (`5.69`) |
| **`Qwen4 5.1bpw` `4+1 NVLink`** | `DFlash2 128K` (`T=0.0` / `T=0.7`) | **`718.82`** (`8.00`) / `611.32` (`8.00`) | `477.07` (`5.91`) / `489.68` (`7.11`) | `278.61` (`2.91`) / `224.04` (`2.56`) | `381.19` (`4.24`) / `279.05` (`4.44`) · `0.7`: `338.68` (`4.41`) / `306.02` (`4.74`) | `563.88` (`8.00`) / `535.58` (`8.00`) | `469.31` (`6.14`) / `423.40` (`6.40`) | `408.63` (`5.57`) / `266.66` (`4.63`) · `0.7`: `393.22` (`5.73`) / `261.46` (`4.41`) |
| **`Qwen4 5.1bpw` `4+1 NVLink`** | `DMTP-v4 128K` (`T=0.0` / `T=0.7`) | `614.38` (`7.53`) / `523.41` (`7.53`) | `429.69` (`5.77`) / `390.80` (`5.53`) | `269.35` (`3.05`) / `229.66` (`2.76`) | `342.02` (`4.47`) / `294.33` (`4.86`) · `0.7`: `326.18` (`4.86`) / `276.04` (`4.71`) | `488.58` (`7.76`) / `466.63` (`7.76`) | `418.31` (`6.24`) / `402.98` (`6.62`) | `399.20` (`6.00`) / `296.03` (`5.41`) · `0.7`: `357.99` (`5.69`) / `286.83` (`5.12`) |

#### B. TRUE Full-Batch `C=16` (`rows=128`, `100%` Lossless `--no-relax`, Best-of-3 excl. Warmup)

| Model & NVLink Topology | Workload (`C=16`) | `v0.3.0` (`rows=64`) | **`v0.3.1` Overlap (`rows=128`)** | **`v0.3.1` Steady (`per-req`)** | `tok/win` | Min TTFT | Gain vs `v0.3.0` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Qwen4 4.2bpw` `4+0 NVLink`** | `structured_c16` (`DFlash2 128K`) | `824.95` | **`1,200.97 tok/s`** | **`1,085.26`** (`67.83/req`) | `120.47` | `453 ms` | **`+45.6%`** |
| **`Qwen4 4.2bpw` `4+0 NVLink`** | `code_c16` (`DFlash2 128K`) | `810.02` | **`1,032.92 tok/s`** | **`983.99`** (`61.50/req`) | `51.20` | `917 ms` | **`+27.5%`** |
| **`Qwen4 4.2bpw` `4+0 NVLink`** | `prose_c16` (`DFlash2 128K`) | *(new)* | **`708.81 tok/s`** | **`705.78`** (`44.11/req`) | `33.03` | `490 ms` | — |
| **`Qwen4 5.1bpw` `4+0 NVLink`** | `structured_c16` (`DFlash2 128K`) | `811.98` | **`1,179.03 tok/s`** | **`1,066.42`** (`66.65/req`) | `120.47` | `460 ms` | **`+45.2%`** |
| **`Qwen4 5.1bpw` `4+0 NVLink`** | `code_c16` (`DFlash2 128K`) | `788.23` | **`1,004.64 tok/s`** | **`945.59`** (`59.10/req`) | `49.95` | `925 ms` | **`+27.5%`** |
| **`Qwen4 5.1bpw` `4+0 NVLink`** | `prose_c16` (`DFlash2 128K`) | *(new)* | **`719.94 tok/s`** | **`691.79`** (`43.24/req`) | `36.57` | `485 ms` | — |
| **`Qwen4 4.2bpw` `4+1 NVLink`** | `structured_c16` / `code_c16` | *(new)* | **`1,182.70`** / **`1,026.31`** | `1,072.01` / `979.89` (`67.0` / `61.2`) | `117.0` / `51.2` | `474` / `913 ms` | — |
| **`Qwen4 5.1bpw` `4+1 NVLink`** | `structured_c16` / `code_c16` | *(new)* | **`1,157.95`** / **`1,001.30`** | `1,047.37` / `939.39` (`65.5` / `58.7`) | `120.5` / `50.0` | `476` / `946 ms` | — |
| **`P6 4.2bpw` `1+4 Hybrid`** (`0` miss) | `structured_c16` / `code_c16` / `prose_c16` | *(new)* | **`517.92`** / **`472.88`** / **`454.34`** | `478.30` / `432.66` / `427.06` (`29.9` / `27.0` / `26.7`) | `31.8` / `25.7` / `28.9` | `763` / `1,471` / `781 ms` | — |
| **`P6 5.1bpw` `1+4 Hybrid`** (Prefix-S3) | `structured_c16` / `code_c16` (`82.7 GB` / `80 GB`) | *(new)* | **`408.77`** / `159.00` | `379.03` / `165.28` (`23.7` / `10.3`) | `16.0` / `12.8` | `907` / `3,809 ms` | — |

#### C. `Qwen3.8-Flash-Next` (`P6-Uncensored` `4.2bpw` & `5.1bpw`) — Flagship `1+4 NVLink Hybrid` vs `5× PP-5` Head-to-Head

| Model & V100 Topology | Mode (`T=0.0` / `T=0.7` Lossless) | EN Struct (`E[τ]`) | EN Code (`E[τ]`) | EN Prose (`E[τ]`) | EN JSON Free / Guided (`E[τ]`) | KO Struct (`E[τ]`) | KO Code (`E[τ]`) | KO JSON Free / Guided (`E[τ]`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`P6 4.2bpw` `1+4 Hybrid`** (`0` miss) | Raw (`--no-drafter`, `T=0.0`) | **`113.08`** (`1.00`) | `112.70` (`1.00`) | `112.72` (`1.00`) | — | `109.85` (`1.00`) | — | — |
| **`P6 4.2bpw` `1+4 Hybrid`** (`0` miss) | MTP `--slots 2` (`chain15`, `T=0.0` / `0.7`) | **`423.86`** (`10.24`) / **`357.98`** (`10.24`) | `247.42` (`7.31`) / `224.54` (`7.53`) | `176.83` (`2.67`) / `161.52` (`2.56`) | `219.59` (`6.56`) / `175.78` (`8.00`, **`+70.8%`**) · `0.7`: `182.83` (`5.82`) / `160.39` (`7.53`) | **`329.95`** (`9.85`) / **`317.38`** (`9.85`) | `241.98` (`7.53`) / `214.59` (`6.92`) | `228.55` (`6.56`) / `189.30` (`9.14`, **`+35.9%`**) · `0.7`: `168.02` (`4.65`) / `161.59` (`8.83`) |
| **`P6 4.2bpw` `1+4 Hybrid`** (`0` miss) | MTP `--slots 1` (`chain7`, `T=0.0` / `0.7`) | `360.12` (`6.10`) / `323.40` (`6.10`) | **`276.17`** (`5.69`) / **`255.12`** (`5.57`) | **`183.45`** (`2.64`) / **`169.65`** (`2.51`) | **`227.09`** (`5.02`) / **`184.67`** (`6.24`, `+79.4%` vs `v0.3.0 s2`) · `0.7`: `205.89` (`4.92`) / `173.37` (`5.82`) | `323.84` (`6.56`) / `311.66` (`6.56`) | **`259.87`** (`5.82`) / **`240.05`** (`5.57`) | **`238.35`** (`5.57`) / **`195.13`** (`6.92`, `+40.1%` vs `v0.3.0 s2`) · `0.7`: `201.86` (`4.83`) / `181.34` (`6.56`) |
| **`P6 5.1bpw` `1+4 Hybrid`** *(NEW Prefix-S3)* | Raw (`--no-drafter`, `T=0.0`) | **`96.07`** (**`+55.5%`**) | **`94.88`** (`1.00`) | **`95.42`** (`1.00`) | — | **`95.21`** (`1.00`) | — | — |
| **`P6 5.1bpw` `1+4 Hybrid`** *(NEW Prefix-S3)* | MTP (`chain3`, `T=0.0` / `T=0.7`) | **`332.43`** (`3.86`, **`+39.8%`**) / **`279.39`** (`3.82`) | **`219.68`** (`3.40`, `+22.0%`) / **`207.84`** (`3.41`) | **`179.49`** (`2.66`, `+36.1%`) / **`142.28`** (`2.52`) | **`211.95`** (`3.28`) / **`152.57`** (`3.64`, **`+44.3%`**) · `0.7`: `202.81` (`3.24`) / `148.26` (`3.61`) | **`270.60`** (`3.80`, `+18.4%`) / **`248.83`** (`3.82`) | **`201.64`** (`3.41`, `+19.5%`) / **`196.44`** (`3.37`) | **`209.66`** (`3.11`) / **`152.18`** (`3.82`, **`+45.0%`**) · `0.7`: `195.21` (`3.20`) / `146.05` (`3.71`) |
| **`P6 5.1bpw` `5× PP-5`** *(baseline)* | Raw (`--no-drafter`, `T=0.0`) | `61.80` (`1.00`) | `61.77` (`1.00`) | `61.74` (`1.00`) | — | `61.78` (`1.00`) | — | — |
| **`P6 5.1bpw` `5× PP-5`** *(baseline)* | MTP (`chain3`, `T=0.0` / `T=0.7`) | `237.83` (`3.88`) / `224.74` (`3.82`) | `180.12` (`3.38`) / `168.40` (`3.35`) | `131.90` (`2.63`) / `107.88` (`2.49`) | `163.43` (`3.27`) / `105.76` (`4.74`) · `0.7`: `170.48` (`3.24`) / `103.31` (`4.80`) | `228.63` (`3.80`) / `217.04` (`3.82`) | `168.70` (`3.40`) / `151.20` (`3.22`) | `159.54` (`3.19`) / `104.97` (`4.65`) · `0.7`: `165.83` (`3.27`) / `104.00` (`4.83`) |

> **Why `P6 5.1bpw` `1+4 Hybrid` beats `5× PP-5` on 20/20 decode items**: Under `5× PP-5`, all 5 cards run serially and 3–4 stages incur S3 RAM misses. Prefix-S3 `1+4 Hybrid` (`PP[0,15) -> TP-EP-4[15,48)`) isolates S3 offload to Stage 0 while keeping the 4× NVLink island (`33` layers) **100% ALL-VRAM (`0` misses)** with parallel `TP-4+EP-4` execution.

#### D. Pure Multi-GPU `vx-prefill --stages` (`4K / 16K / 32K`, Best-of-3, TTFT-Separated)

| Model & NVLink Topology | Mode | `4K` (`tok/s`) | `16K` (`tok/s`) | `32K` (`tok/s`) | H2D Spill / Notes |
|---|---|---:|---:|---:|---|
| **`Qwen4 4.2bpw` `4× NVLink`** | `def hi+lo` / `--opt-in pf_hi` | `6,060.4` / **`10,233.5`** | `4,752.3` / **`7,264.2`** | `4,297.5` / **`6,641.8`** | `H2D 0 bytes` (100% ALL-VRAM) |
| **`Qwen4 5.1bpw` `4× NVLink`** | `def hi+lo` / `--opt-in pf_hi` | `5,103.4` / **`9,630.9`** | `4,082.2` / **`6,804.0`** | `3,782.3` / **`6,349.6`** | `H2D 0 bytes` (100% ALL-VRAM) |
| **`Qwen4 4.2bpw` `2× NVLink`** | `def hi+lo` / `--opt-in pf_hi` | `3,005.7` / **`4,851.5`** | `2,498.9` / **`3,818.9`** | `2,376.8` / **`3,637.4`** | `H2D 0 bytes` (100% ALL-VRAM) |
| **`Qwen4 5.1bpw` `2× NVLink`** | `def hi+lo` / `--opt-in pf_hi` | `2,838.9` / **`4,743.0`** | `2,405.4` / **`3,811.7`** | `2,324.9` / **`3,638.1`** | `H2D 0 bytes` (100% ALL-VRAM) |
| **`P6 4.2bpw` `1+4 Hybrid`** (`5×16G`) | `def hi+lo` / `--opt-in pf_hi` | `2,226.1` / **`2,850.9`** | `2,406.8` / **`3,102.5`** | `2,317.2` / **`3,090.6`** | **`H2D 0 bytes`** (fixed `vx_pf_cmd.cpp` over-reserve!) |
| **`P6 5.1bpw` `5× PP-5`** (`5×16G`) | `def hi+lo` / `--opt-in pf_hi` | `675.4` / `774.8` | `1,412.9` / `1,590.8` | `1,810.4` / `1,980.7` | Stage 4 streams on PCIe x16 (`12.6 GB/s`, chunk `4096`) |
| **`P6 5.1bpw` `1+4 Hybrid`** (`5×16G`) | `def hi+lo` (Prefix-S3) | `402.1` | `502.0` | `523.9` | Stage 1–4 `H2D 0B`; Stage 0 streams PCIe x8 (`6.68 GB/s`) |

> **Methodology Note (`§5.6` vs `§5.7` Prefill)**: `§5.6` reported `vx run` internal S4 prefill timing (measured cold per length), whereas `§5.7` uses standalone `vx-prefill prefill --stages` end-to-end host-synchronized wall-clock (`open_request` → `pf_run_*_stages` → `close_request`) back-to-back across 4 consecutive passes (`4K/16K/32K`, during which GPU 2 reaches `73°C` thermal slowdown on `16K/32K`), accounting for the `11–22%` gap in `pf_hi` wall-clock rate rather than a kernel regression.

#### E. `v0.3.1` V100-SXM2-16GB Physical HBM2 Roofline Efficiency (`4.2bpw` & `5.1bpw`)

| Workload & Topology | Measured Peak | Active `B/tok` -> `eqBW` | `%` of Stock `N×900 GB/s` Wall | `%` of Server B STREAM |
|---|---:|---:|---:|---:|
| **Dense `Q8S` GEMV (`Dec<T_Q8S>`)** (Stock GPU 2) | **`892 GB/s`** | `892 GB/s` | **`99.1%`** (`900 GB/s`) | **`109.2%`** (`817 GB/s`) |
| **`Qwen4 4.2bpw` `2× NVLink` `C=1`** (`DFlash2`) | **`604.08 tok/s`** | `3.156 GB` -> **`1,906.5 GB/s`** | **`105.9%`** (`1,800 GB/s`) | **`106.3%`** (`1,793 GB/s`) |
| **`Qwen4 5.1bpw` `2× NVLink` `C=1`** (`DFlash2`) | **`580.37 tok/s`** | `3.282 GB` -> **`1,904.8 GB/s`** | **`105.8%`** (`1,800 GB/s`) | **`106.2%`** (`1,793 GB/s`) |
| **`Qwen4 4.2bpw` `4+0 NVLink` `C=16` Struct** | **`1,200.97 tok/s`** | `3.156 GB` -> **`3,790.3 GB/s`** | **`105.3%`** (`3,600 GB/s`) | **`100.5%`** (`3,770 GB/s`) |
| **`Qwen4 5.1bpw` `4+0 NVLink` `C=16` Struct** | **`1,179.03 tok/s`** | `3.282 GB` -> **`3,869.6 GB/s`** | **`107.5%`** (`3,600 GB/s`) | **`102.6%`** (`3,770 GB/s`) |
| **`Qwen4 4.2bpw` `4+0 NVLink` `C=16` Code** | **`1,032.92 tok/s`** | `3.156 GB` -> **`3,259.9 GB/s`** | **`90.6%`** (`3,600 GB/s`) | **`86.5%`** (`3,770 GB/s`) |
| **`Qwen4 5.1bpw` `4+0 NVLink` `C=16` Code** | **`1,004.64 tok/s`** | `3.282 GB` -> **`3,297.2 GB/s`** | **`91.6%`** (`3,600 GB/s`) | **`87.5%`** (`3,770 GB/s`) |
| **`P6 4.2bpw` `1+4 Hybrid` `C=16` Struct** (`0` miss) | **`517.92 tok/s`** | `5.850 GB` -> **`3,029.8 GB/s`** | **`67.3%`** (`4,500 GB/s`) | **`64.2%`** (`4,723 GB/s`) |
| **`P6 5.1bpw` `1+4 Hybrid` `C=16` Struct** (Prefix-S3) | **`408.77 tok/s`** | `6.086 GB` -> **`2,487.8 GB/s`** | **`55.3%`** (`4,500 GB/s`) | **`52.7%`** (`4,723 GB/s`) |

#### F. `v0.3.1` Full-Acceleration (`--relax 0.30` + `--opt-in pf_hi`, Unshaped `T=0.0`, Best-of-3 excl. Warmup)

> **Full-Acceleration Disclosure**: Combines VoltaXceed's quality-gated default relaxed greedy acceptance (`--relax 0.30, prose=0.10`, passing the 644-item accuracy gate `+0.31 pp` and 640-token drift gate `≤ 0`) with `--opt-in pf_hi` (single-pass FP16 Tensor-Core GEMM for S4 prefill and `R >= 17` batched `C=16` dense verification via `VX_DENSE_R_GEMM=1`). Sampled (`T=0.7`) and grammar-guided JSON runs remain **100% lossless** (Tables A and C above). Same Server B hardware (`ECC DBE = 0`).

##### F1. `C=1` Full-Acceleration (`sparkDash` EN + `sparkDash-KO` KO Unshaped `T=0.0`, `peak tok/s (E[τ])`)

| Model & NVLink Topology | Drafter / Slots | EN Struct (`E[τ]`) | EN Code (`E[τ]`) | EN Prose (`E[τ]`) | EN JSON Free (`E[τ]`) | KO Struct (`E[τ]`) | KO Code (`E[τ]`) | KO Prose (`E[τ]`) | KO JSON Free (`E[τ]`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen4 4.2bpw` `4+0 NVLink`** | `DFlash2 128K` | `713.55` (`7.97`) | **`679.89`** (`7.50`, **`+24.2%`**) | **`352.15`** (`3.04`, `+6.2%`) | **`480.71`** (`5.07`, `+2.3%`) | `667.55` (`7.97`) | `559.57` (`6.71`) | `249.15` (`2.03`) | **`477.77`** (`5.67`, **`+19.4%`**) |
| **`Qwen4 4.2bpw` `4+0 NVLink`** | `DMTP-v4 128K` | `633.21` (`7.73`) | **`528.68`** (`6.17`, **`+19.7%`**) | **`354.07`** (`3.68`, **`+18.8%`**) | `386.06` (`4.69`) | **`542.33`** (`7.73`, `+6.4%`) | **`490.42`** (`7.08`, `+12.8%`) | `248.98` (`2.56`) | **`443.26`** (`5.84`, **`+25.6%`**) |
| **`Qwen4 4.2bpw` `4+1 NVLink`** | `DFlash2 128K` | `719.50` (`7.97`) | **`671.19`** (`7.50`, **`+32.0%`**) | **`390.37`** (`3.33`, **`+38.7%`**) | **`425.62`** (`4.87`, `+11.3%`) | **`621.66`** (`7.97`, `+7.9%`) | **`521.74`** (`6.71`, `+10.0%`) | `199.95` (`1.92`) | **`463.42`** (`5.75`, **`+38.0%`**) |
| **`Qwen4 4.2bpw` `2× NVLink`** | `DFlash2 128K` | `600.26` (`7.97`) | **`455.57`** (`7.02`, **`+26.8%`**) | **`260.12`** (`3.04`, `+16.2%`) | **`336.91`** (`4.90`, `+13.2%`) | **`480.51`** (`7.97`, `+6.5%`) | **`404.55`** (`6.59`, `+8.8%`) | `216.45` (`2.08`) | **`372.97`** (`5.67`, **`+29.5%`**) |
| **`Qwen4 5.1bpw` `4+0 NVLink`** | `DFlash2 128K` | `706.61` (`7.97`) | **`624.39`** (`7.08`, **`+22.4%`**) | **`357.03`** (`3.31`, **`+20.7%`**) | **`396.19`** (`4.42`, `+12.9%`) | **`611.43`** (`7.97`, `+5.1%`) | **`514.76`** (`6.71`, `+7.0%`) | **`275.92`** (`2.68`, `+16.4%`) | **`491.77`** (`6.27`, **`+17.4%`**) |
| **`Qwen4 5.1bpw` `4+0 NVLink`** | `DMTP-v4 128K` | `614.33` (`7.50`) | **`559.46`** (`7.08`, **`+28.3%`**) | **`331.58`** (`3.63`, **`+20.0%`**) | **`393.00`** (`4.94`, `+8.2%`) | **`532.66`** (`7.73`, `+6.7%`) | **`475.57`** (`6.89`, `+10.5%`) | `259.89` (`2.48`) | **`449.26`** (`6.22`, `+13.1%`) |
| **`Qwen4 5.1bpw` `4+1 NVLink`** | `DFlash2 128K` | `713.90` (`7.97`) | **`596.93`** (`7.08`, **`+25.1%`**) | **`371.69`** (`3.45`, **`+33.4%`**) | `366.80` (`4.23`) | **`602.23`** (`7.97`, `+6.8%`) | **`532.22`** (`6.89`, `+13.4%`) | `244.32` (`2.33`) | **`491.42`** (`6.43`, **`+20.3%`**) |
| **`Qwen4 5.1bpw` `2× NVLink`** | `DFlash2 128K` | **`590.68`** (`7.97`, `+1.8%`, `107.7%` of `2×900 GB/s`) | **`439.47`** (`6.54`, `+9.9%`) | **`266.21`** (`3.08`, `+17.4%`) | **`276.70`** (`4.07`, `+0.8%`) | **`460.80`** (`7.97`, `+3.2%`) | **`380.74`** (`6.54`, `+10.6%`) | `187.37` (`2.15`) | **`346.76`** (`5.80`, `+7.9%`) |
| **`P6 4.2bpw` `1+4 Hybrid`** (`0` miss) | MTP `--slots 2` (`chain15`) | **`427.92`** (`10.20`, `+1.0%`) | **`279.73`** (`8.23`, `+13.1%`) | **`230.67`** (`3.40`, **`+30.4%`**) | **`293.00`** (`7.97`, **`+33.4%`**) | **`346.73`** (`9.81`, `+5.1%`) | **`261.78`** (`8.10`, `+8.2%`) | **`190.34`** (`2.87`, **`+21.3%`**) | **`272.86`** (`7.50`, **`+19.4%`**) |
| **`P6 4.2bpw` `1+4 Hybrid`** (`0` miss) | MTP `--slots 1` (`chain7`) | `358.18` (`6.07`) | **`280.04`** (`5.93`, `+1.4%`) | **`226.63`** (`3.40`, **`+23.5%`**) | **`274.12`** (`6.38`, **`+20.7%`**) | **`331.00`** (`6.54`, `+2.2%`) | **`263.68`** (`5.70`, `+1.5%`) | **`187.65`** (`3.11`, **`+19.1%`**) | **`277.44`** (`6.22`, **`+16.4%`**) |
| **`P6 5.1bpw` `1+4 Hybrid`** (Prefix-S3) | MTP `--slots 1` (`chain3`) | **`361.45`** (`3.84`, **`+8.7%`**, `+52.0%` vs `PP-5`) | **`229.59`** (`3.46`, `+4.5%`) | **`199.48`** (`3.06`, `+11.1%`) | **`241.71`** (`3.42`, `+14.0%`) | **`290.77`** (`3.84`, `+7.5%`) | **`205.75`** (`3.47`, `+2.0%`) | **`163.21`** (`2.69`, `+13.3%`) | **`233.11`** (`3.42`, `+11.2%`) |

##### F2. `C=16` Full-Batch Full-Acceleration (`--relax 0.30` + `--opt-in pf_hi`) & V100 HBM2 Roofline

| Model & NVLink Topology | Workload (`C=16`) | Lossless Overlap | **Full-Accel Overlap** (`vs Lossless`) | **Full-Accel Steady** (`per-req`) | `tok/win` / Min TTFT | `eqBW` -> `%` of Stock `N×900 GB/s` (`STREAM`) |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen4 4.2bpw` `4+0 NVLink`** | `structured_c16` (`rows=128`) | `1,200.97` | **`1,210.73 tok/s`** (`+0.8%`) | **`1,098.34`** (`68.65/req`, `+1.2%`) | `120.47` / `442 ms` | `3,821.1 GB/s` -> **`106.1%`** (`101.4%`) |
| **`Qwen4 4.2bpw` `4+0 NVLink`** | `code_c16` (`rows=128`) | `1,032.92` | **`1,083.03 tok/s`** (**`+4.9%`**) | **`1,057.53`** (`66.10/req`, **`+7.5%`**) | `45.51` / `888 ms` | `3,418.0 GB/s` -> **`94.9%`** (`90.7%`) |
| **`Qwen4 4.2bpw` `4+0 NVLink`** | `prose_c16` (`rows=128`) | `708.81` | **`801.81 tok/s`** (**`+13.1%`**) | **`790.32`** (`49.40/req`, **`+12.0%`**) | `33.39` / `458 ms` | `2,530.5 GB/s` -> **`70.3%`** (`67.1%`) |
| **`Qwen4 5.1bpw` `4+0 NVLink`** | `structured_c16` (`rows=128`) | `1,179.03` | **`1,190.02 tok/s`** (`+0.9%`) | **`1,080.00`** (`67.50/req`, `+1.3%`) | `120.47` / `454 ms` | `3,905.6 GB/s` -> **`108.5%`** (`103.6%`) |
| **`Qwen4 5.1bpw` `4+0 NVLink`** | `code_c16` (`rows=128`) | `1,004.64` | **`1,083.69 tok/s`** (**`+7.9%`**) | **`1,032.80`** (`64.55/req`, **`+9.2%`**) | `47.08` / `900 ms` | `3,556.7 GB/s` -> **`98.8%`** (`94.3%`) |
| **`Qwen4 5.1bpw` `4+0 NVLink`** | `prose_c16` (`rows=128`) | `719.94` | **`832.96 tok/s`** (**`+15.7%`**) | **`805.82`** (`50.36/req`, **`+16.5%`**) | `39.38` / `460 ms` | `2,733.8 GB/s` -> **`75.9%`** (`72.5%`) |
| **`P6 4.2bpw` `1+4 Hybrid`** (`0` miss) | `structured_c16` | `517.92` | **`552.13 tok/s`** (**`+6.6%`**) | **`509.27`** (`31.83/req`, **`+6.5%`**) | `31.75` / `725 ms` | `3,229.9 GB/s` -> **`71.8%`** (`68.4%`) |
| **`P6 4.2bpw` `1+4 Hybrid`** (`0` miss) | `code_c16` | `472.88` | **`498.92 tok/s`** (**`+5.5%`**) | **`473.83`** (`29.61/req`, **`+9.5%`**) | `25.69` / `1,299 ms` | `2,918.7 GB/s` -> **`64.9%`** (`61.8%`) |
| **`P6 4.2bpw` `1+4 Hybrid`** (`0` miss) | `prose_c16` | `454.34` | **`505.38 tok/s`** (**`+11.2%`**) | **`470.31`** (`29.39/req`, **`+10.1%`**) | `30.12` / `750 ms` | `2,956.5 GB/s` -> **`65.7%`** (`62.6%`) |
| **`P6 5.1bpw` `1+4 Hybrid`** (Prefix-S3) | `structured_c16` (`82.7/80 GB`) | `408.77` | **`409.30 tok/s`** (`+0.1%`) | **`380.32`** (`23.77/req`, `+0.3%`) | `15.98` / `876 ms` | `2,491.0 GB/s` -> **`55.4%`** (`52.7%`) |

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

# 7. v0.3.1 standard sparkDash / sparkDash-KO lossless C=1, TRUE C=16 (rows=128) & multi-GPU pure vx-prefill
./build-volta/vx bench /path/to/qwen4-fitq-4.2bpw-00001.gguf --stages 0,1,2,3 --parallel tp_ep \
  --set benchmarks/prompts/qwen4_35b/sparkdash/structured_c16.json --n 16 --slots 16 --ctx 2048 \
  --reps 4 --max-tokens 256 --no-think --no-reuse --no-relax
./build-volta/vx bench /path/to/p6-fitq-5.1bpw-00001.gguf --stages 0,1,2,3,4 --parallel hybrid \
  --set benchmarks/prompts/qwen4_35b/sparkdash/structured_c1.json --each-item --n 1 --slots 1 --ctx 4096 \
  --reps 4 --max-tokens 256 --no-think --no-reuse --no-relax
./build-volta/vx-prefill prefill /path/to/p6-fitq-4.2bpw-00001.gguf --stages 0,1,2,3,4 --parallel hybrid \
  --prompts benchmarks/prompts/qwen38_flash_next/en_4k.tok,benchmarks/prompts/qwen38_flash_next/en_16k.tok,benchmarks/prompts/qwen38_flash_next/en_32k.tok \
  --max-context 33792 --max-requests 1 --bench 4 --opt-in pf_hi
```
