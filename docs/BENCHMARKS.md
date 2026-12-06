# VoltaXceed Verified Benchmarks (NVIDIA Volta `sm_70`)

This document separates **stock HBM2 clock (`877.5 MHz`)** measurements from **non-stock HBM2 overclock (`1,053 MHz`)** measurements, and reports **strict lossless speculative decoding (`--no-relax`)** side-by-side with **quality-gated relaxed greedy acceptance (`--relax 0.30`)**.

All measurements were collected on physical Tesla V100 hardware with `PCIe AER = 0`, `Xid = 0`, and `ECC DBE = 0`.

---

## 1. Test Hardware & Methodology

| Test Server | CPU / NUMA / RAM | Installed V100 GPUs | Interconnect | Topologies Measured |
|---|---|---|---|---|
| **Server A (Pure PCIe 3.0)** | AMD EPYC 7302P 16C/32T · 1-NUMA (NPS1), `14c` offload workers (2 cores reserved for OS/driver) · 503 GiB RAM | `2× V100-SXM2-16GB` (PCIe carriers) + `1× V100-PCIE-32GB` | PCIe 3.0 x16 (`H2D 13.1 GB/s`, no NVLink) | `1×16G`, `1×32G`, `2×16G`, `16+32G`, `16+16+32G` (`877.5 MHz` stock) |
| **Server B (NVLink 2.0 + Aux)** | Dual-Socket AMD EPYC 128T · 8-NUMA (NPS4), `6c` local workers per NUMA node · 1 TiB RAM | `4× V100-SXM2-16GB` (NVLink 2.0 full mesh) + `2× V100-SXM2-16GB` (PCIe PIX) | NVLink 2.0 (`24/24` links) + PCIe x8/x16 | `1×..6× V100`, `4+1` DFlash2/DMTP, stock `877.5 MHz` & optional `1,053 MHz` OC, FITQ-128 ladder |

### Prompt Suites & Shorthand Definitions
- **4-Domain Decode (`256t` / `512t`)**: `prose_en_c26`, `prose_ko_c52`, `code_en_c00`, `struct_en_c61` (`temperature = 0`, `KV f16`).
- **`#120` 12-Prompt Suite**: 12 prompts spanning `EN/KO × {prose, code, structured}` run either at fixed `--gen 512` or natural EOS (`--stop-ids 248046,248044`). Natural EOS has shorter variable-length outputs and includes per-prompt prefill in the `vx-spec` S1 `T=1` denominator (`98.03 tok/s`), which is why it differs from fixed-`512t` 4-domain `No-MTP` (`113.90–114.65 tok/s` stock / `121.90 tok/s` at `1,053 MHz`).
- **Prefill (`en_4k` / `en_16k` / `en_32k`)**: `4,120` / `16,408` / `32,792` tokens with `libcublas.so.12` enabled; `def hi+lo` uses exact FP16 hi+lo GEMM (while `default` mode retains `KV f16` and `pf_gdn_gch`), and `--opt-in pf_hi` uses single-pass FP16 GEMM.
- **Concurrent Serving (`N=1,2,4,8`)**: 4-domain mixed JSON set (`512t`, steady-state sum `tok/s` and mean `TTFT ms`, zero-flag `--stages auto`). `2L` denotes async 2-lane `PP` concurrent serving (`VX_PP_LANES=1`).

---

## 2. Stock Clock (`877.5 MHz`) — 9-Topology Matrix (`NL3-CNY256`, `55.5 GB` Core)

> **Acceptance Mode Disclosure**: `No-MTP` is strictly autoregressive (`T=1`). `MTP (relax 0.30)` uses default unshaped greedy relaxed acceptance (`--relax 0.30, prose=0.10`), which is **not** strictly lossless. See [Section 3](#3-strict-lossless---no-relax-vs-relaxed-greedy---relax-030) for side-by-side Strict (`--no-relax`) vs Relax (`0.30`) measurements (~8–10% delta).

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

## 3. Strict Lossless (`--no-relax`) vs Relaxed Greedy (`--relax 0.30`)

The table below reports **No-MTP**, **Strict Lossless (`--no-relax`)**, and **Relaxed Greedy (`--relax 0.30`)** side-by-side on identical prompts and hardware:

### 3.1 `NL3-CNY256` (`4× V100-16GB NVLink @ 1,053 MHz` OC, `#120` 12-Prompt Natural EOS, `S1 No-MTP = 98.03 tok/s`)

| Drafter Setup | **Strict Lossless (`--no-relax`)** | Strict Speedup vs S1 | Strict `τ` (`tok/win`) | **Relax Greedy (`--relax 0.30`)** | Relax Speedup vs S1 | Relax `τ` (`tok/win`) |
|---|---:|---:|---:|---:|---:|---:|
| **Native MTP Only** (`mtp.vxd`, `4× NV2`) | `261.00 tok/s` | `2.66×` | `3.548` | `285.56 tok/s` | `2.91×` | `3.832` |
| **`4+1` DFlash2 Gen3** (`B=16`, Aux V100) | `276.21 tok/s` | `2.82×` | `3.850` | `301.09 tok/s` | `3.07×` | `4.116` |
| **`4+1` `vx-p6-ko-dmtp`** (`B=8`, Aux V100) | `268.95 tok/s` | `2.74×` | `3.759` | `299.32 tok/s` | `3.05×` | `4.294` |

- **Concurrent Scaling (`vx-p6-ko-dmtp`, `4+1`, `1,053 MHz` OC)**:
  - `N=2`: No-MTP `202.13` · **Strict `398.57 tok/s`** · Relax `410.88 tok/s`
  - `N=4` (auto-fallback to Native MTP via `VX_DMTP_BATCH_MIN_CAP=4`): No-MTP `337.91` · **Strict `459.86 tok/s`** (MTP `470.45`) · Relax `500.40 tok/s` (MTP `500.67`)
  - `N=8` (fixed-batch `vx-spec` T1-only cap `cap=1`): No-MTP `429.08` · **Strict `514.25 tok/s`** · Relax `514.95 tok/s` *(full HTTP serving `vx bench` reaches `551.89 tok/s` via continuous batching & Radix/slot overlap)*
- **Long-Context S4 Tap Capture (`VX_DFLASH2_S4_PREFILL=1`, `12K` TTFT)**: cut from `26.25 s` (`CertainChain`) to `5.89 s` (`4.46×` faster, `+3.0%` vs Native MTP S4 `5.72 s`), with `64/64` exact token parity after `2K` S4 prefill.

---

## 4. Calibration-Free GGUF-Native FITQ-128 Ladder (`2.2 → 5.1 bpw`)

All 7 tiers (`VX-P6-Uncensored-FITQ-*`) use **zero calibration dataset (no imatrix)**, retaining the 7 dense projections (`2.8B`) in near-lossless `Q8_0` and routers in `BF16`, while encoding MoE routed experts in GGUF-native `FITQ_T2..FITQ_T5` (`58..63`). Repository names (`FITQ-2.2bpw`..`5.1bpw`) denote MoE routed-expert bitrate; parenthetical `bpw` values (`2.38`..`5.26`) are total effective core bitrates including `Q8_0` dense layers and `BF16` routers.

### 4.1 Quality vs `Q8_0` Reference (`307` Positions Across 8 KO/EN Prose, Code & Structured Prompts)

> `R=8 Batch Speed` is measured by `vx run --batch --bench 16 --kv f16 --mode default` (`8` concurrent requests, `16` steady steps; `4× TP-4+EP-4` on GPU 2 `877.5 MHz` / GPUs 3–5 `1,053 MHz` for `2.2–3.7bpw`; `5× PP-5` on GPUs 1–5 for `4.2–5.1bpw`).

| Model (Core Size · Total Core bpw) | `KL_mean` (↓) | `KL_med` (↓) | `argmax` vs `Q8_0` | `R=8` Batch Speed | Notes |
|---|---:|---:|---:|---:|---|
| **`FITQ-2.2bpw`** (`37.43 GB`, `2.38`) | `0.03682` | `0.00261` | `293/307` (`95.4%`) | `169.35 tok/s` (`4×`) | `9 GB` smaller & `1.55×` lower KL than `NL3-XXS` |
| **`FITQ-2.8bpw`** (`47.50 GB`, `3.02`) | `0.03070` | `0.00053` | `296/307` (`96.4%`) | `163.06 tok/s` (`4×`) | `8 GB` smaller & `2.15×` lower median KL than `NL3-CNY256` |
| **`FITQ-3.4bpw`** (`55.04 GB`, `3.50`) | **`0.01124`** | **`0.00029`** | **`303/307` (`98.7%`)** | `160.19 tok/s` (`4×`) | **`2.48×` lower KL than 300K-imatrix `NL3-CNY256`; `128K f16 KV` on `4×16G`** |
| **`FITQ-3.7bpw`** (`60.08 GB`, `3.82`) | `0.01176` | `0.00021` | `297/307` (`96.7%`) | `158.37 tok/s` (`4×`) | Uniform `FITQ_T3P5` (`19.18 dB`) |
| **`FITQ-4.2bpw`** (`67.63 GB`, `4.30`) | `0.00731` | `0.00011` | `300/307` (`97.7%`) | `95.31 tok/s` (`5× PP`) | `3 GB` smaller & lower KL than standard `T4-IQ4XS` |
| **`FITQ-4.5bpw`** (`72.66 GB`, `4.62`) | `0.00569` | `0.00008` | `301/307` (`98.0%`) | `93.87 tok/s` (`5× PP`) | `5× V100` (`0` misses) |
| **`FITQ-5.1bpw`** (`82.73 GB`, `5.26`) | `0.00623` | `0.00006` | `302/307` (`98.4%`) | `81.09 tok/s` (`5× PP`) | `prose_ko_c47`: `KL_mean 0.000772` (`35/35`) |
| *Ref: `NL3-XXS` (300K imatrix, `46.5 GB`)* | `0.05716` | `0.00166` | `292/307` (`95.1%`) | `189.31 tok/s` (`4×`) | 48 GB baseline |
| *Ref: `NL3-CNY256` (300K imatrix, `55.5 GB`)* | `0.02789` | `0.00114` | `298/307` (`97.1%`) | — | 64 GB baseline |
| *Ref: `T4-IQ4XS` (standard GGUF, `70.6 GB`)* | `0.00743` | `0.00010` | `301/307` (`98.0%`) | — | 80 GB baseline |

### 4.2 Verified FITQ Decode & Prefill (Strict `--no-relax` vs Relax `0.30`)

> **Methodology & Clock Disclosure**: Measured via `vx-spec bench` on the 4-domain suite (`prose_en_c26`, `prose_ko_c52`, `code_en_c00`, `struct_en_c61`), policy `chain7c0.5`, `--engine-rows 16`, `KV f16` (`--gen 256` for `2.2bpw`; `--gen 512` for `3.4bpw` and `3.7bpw`). `3× V100` (`GPUs 3,4,5`) ran at `1,053 MHz` OC; `4× V100` (`GPUs 2,3,4,5` + Aux `GPU 1`) ran with **GPU 2 at stock `877.5 MHz`** and **GPUs 1,3,4,5 at `1,053 MHz`** (bounding `TP-4` step latency to GPU 2's `877.5 MHz`). `FITQ` trades throughput vs `NL3` for `2.48×` lower KL without imatrix due to FWHT-128 + trellis decoding scaling with window width `R` plus `Q8_0` dense layers (`3.7bpw` also incurs tighter 64 GB VRAM headroom and `T3P5` 7-bit pair decode overhead compared to `3.4bpw`).

| Model & Hardware | No-MTP (`S1 T=1`) | Native MTP **Strict (`--no-relax`)** (`τ`) | Native MTP Relax (`0.30`) (`τ`) | `4+1` `vx-p6-ko-dmtp` **Strict (`--no-relax`)** (`τ`) | `4+1` `vx-p6-ko-dmtp` Relax (`0.30`) (`τ`) | S4 Prefill `4K / 32K` (`def hi+lo` / `--opt-in pf_hi`) |
|---|---:|---:|---:|---:|---:|---|
| **`FITQ-2.2bpw`** (`3×16G`, 48 GB, `PP-3`, `0` miss) | `68.39` | `126.30` (`2.82`) | `139.71` (`3.37`) | — | — | — |
| **`FITQ-3.4bpw`** (`4×16G NVLink`, `0` miss) | `103.5` | `156.97` (`3.52`) | `168.99` (`4.32`) | `156.51` (`3.55`) | `180.11` (`4.41`, `struct 215.4`) | `2,440 / 2,180` · `3,342 / 3,557` |
| **`FITQ-3.7bpw`** (`4×16G NVLink`, `0` miss) | `71.24` | `116.92` (`3.89`) | `127.02` (`3.98`) | `123.46` (`3.94`) | `137.21` (`4.29`, `struct 179.4`) | — |

---

## 5. Optional Non-Stock HBM2 Overclock (`1,053 MHz`, `+20%`) & Full Precision Sweep

> **Non-Stock Warning**: Standard Tesla V100 HBM2 memory runs at **`877.5 MHz`**. The numbers below used an external HBM2 PLL memory clock override (`1,053.0 MHz`, raising measured HBM copy bandwidth from `817 GB/s` to `976–978 GB/s`) on Server B (`ECC SBE=0 / DBE=0`, `34–39°C`), improving throughput by **`+4.6%` to `+7.0%`** over stock `877.5 MHz`. Expect the stock figures in [Section 2](#2-stock-clock-8775-mhz--9-topology-matrix-nl3-cny256-555-gb-core) on unmodified V100 cards.

### 5.1 Stock `877.5 MHz` vs OC `1,053 MHz` Direct Delta (`4× V100-SXM2-16GB NVLink`, 4-Domain `512t`, Relax `0.30`)

| Model (Core Size) | Stock `877.5 MHz` (No-MTP / MTP / `N=8`) | OC `1,053 MHz` (No-MTP / MTP / `N=8`) | MTP Delta |
|---|---|---|---|
| `IQ3_S` (`52.0 GB`) | `113.29` / `282.53` / `538.71` | `121.04` / `301.40` / `563.38` | `+6.7%` |
| `NL3-CNY256` (`55.5 GB`) | `113.90` / `279.48` / `521.52` *(post-patch: `527.8`)* | `121.90` / `294.31` / `552.16` *(post-patch: `559.1`)* | `+5.3%` |
| `NL3-XXS` (`46.5 GB`) | `114.09` / `269.22` / `504.39` | `121.87` / `285.24` / `532.58` | `+6.0%` |

### 5.2 Full Bit-Width Spectrum Sweep (`2.96 → 16.00 bpw`, `#120` 12-Prompt `512t`, `KV f16`, Relax `0.30`, `1,053 MHz` OC unless noted)

| Target Model & Bit-Width | Topology (`1,053 MHz` OC unless noted) | Decode (`tok/s`, relax 0.30) | 4K / 16K / 32K S4 Prefill (`--opt-in pf_hi`) | Notes |
|---|---|---:|---|---|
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

---

## 6. Reproducing Benchmarks & Verification Gates

### Input Formats (`.tok` and `prompts.json`)
- **`.tok` files** (used by `vx run` and `vx-spec`): raw little-endian `int32` token IDs. Generate one from a running `vx serve` instance via `/tokenize`:
  ```bash
  curl -s http://127.0.0.1:8080/tokenize -H 'Content-Type: application/json' \
    -d '{"content":"Explain quantum entanglement simply."}' \
    | python3 -c "import sys,json,struct; ids=json.load(sys.stdin)['tokens']; open('p1.tok','wb').write(struct.pack(f'<{len(ids)}i',*ids))"
  ```
- **`prompts.json`** (used by `vx bench`): JSON array of prompt objects (`[{"id":"p1","prompt":"Explain quantum entanglement simply."}]`).

### Commands
```bash
# 1. Verify kernel accuracy across all 38 formats against CPU FP32/FP64 references
./build-volta/vx gpu-kcheck /path/to/model-00001-of-00004.gguf --device 0

# 2. Verify bitwise batch invariance (reproducible mode)
./build-volta/vx bench /path/to/model-00001-of-00004.gguf --stages auto \
  --mode reproducible --check-invariance --cancel-after 8 --turns 2

# 3. Single-stream Strict Lossless (--no-relax) vs Relax (--relax 0.30) decode
./build-volta/vx-spec bench /path/to/model-00001-of-00004.gguf --stages 0,1,2,3 --parallel tp_ep \
  --drafter /path/to/mtp.vxd --prompts p1.tok,p2.tok --policies chain7c0.5 --engine-rows 16 --gen 512 --no-relax

./build-volta/vx-spec bench /path/to/model-00001-of-00004.gguf --stages 0,1,2,3 --parallel tp_ep \
  --drafter /path/to/mtp.vxd --prompts p1.tok,p2.tok --policies chain7c0.5 --engine-rows 16 --gen 512 --relax 0.30

# 4. Optional 4+1 auxiliary drafter (ranks 0..3 = target, dev 4 = auxiliary V100)
VX_DFLASH2_MODEL=/path/to/vx-p6-ko-dmtp \
VX_DFLASH2_VOCAB=/path/to/vx-p6-ko-dflash2-gen3/vocab64k_ko_en.txt \
VX_DFLASH2_DEVICE=4 \
  ./build-volta/vx-spec bench /path/to/model-00001-of-00004.gguf --stages 0,1,2,3 --parallel tp_ep \
  --drafter /path/to/mtp.vxd --prompts p1.tok,p2.tok --policies chain7c0.5 --engine-rows 16 --gen 512 --no-relax

# 5. Multi-request serving benchmark (strict greedy via --no-relax)
./build-volta/vx bench /path/to/model-00001-of-00004.gguf --stages auto \
  --set prompts.json --n 1,2,4,8 --max-tokens 128 --no-relax
```
