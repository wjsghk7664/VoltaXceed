# VoltaXceed Verified Benchmarks (NVIDIA Volta `sm_70`)

[Back to README](../README.md) · [1,000+ tok/s Showcase](SHOWCASE_QWEN4_1000TOK_V100.md) · [Optimal Setup Guide](OPTIMAL_SETUP_GUIDE.md)

VoltaXceed maintains **6 canonical pure factory-stock V100 benchmark configurations** (`1× V100-16GB PCIe`, `2× V100-16GB Pure PCIe`, and `4× V100-16GB NVLink 2.0` across **`Qwen4-35B-A3B-KO VTQ-5.1bpw`** and **`Qwen3.8-Flash-Next 120B VTQ-3.4bpw`**) as its single source of truth across releases. Special multi-drafter and clock-tuned showcase results (`6× V100` `4+2` **`1,002.26 tok/s`**) are strictly separated into **[docs/SHOWCASE_QWEN4_1000TOK_V100.md](SHOWCASE_QWEN4_1000TOK_V100.md)**.

---

## 1. Test Hardware & Standard Measurement Protocol

- **Hardware & Pure Factory-Stock Clock / Power Baseline**:
  - **GPUs**: NVIDIA Tesla V100-SXM2-16GB (`sm_70`, PCIe Gen3 x16 `12.6–13.1 GB/s`, `24/24` NVLink 2.0 full mesh on 4-GPU runs; `--stage-link host` forces host-mailbox PCIe and disables NVLink P2P on 2-GPU Pure-PCIe runs).
  - **Clocks & TDP**: **100% Pure Factory Stock** — **`300.00 W`** factory default V100-SXM2 TDP (`250 W` on V100-PCIe), **`877.5 MHz`** hardware-metered HBM2 (`815–817 GB/s` STREAM copy), **`<= 1,530 MHz`** locked stock maximum SM boost, stock VFE voltage, `ECC DBE = 0`, `PCIe AER = 0`, `Xid = 0`.
  - **Host CPU & Memory (`1×` / `2×` Offload Runs)**: Single local AMD EPYC Zen2 socket (`30` physical AVX2 cores across 8-channel DDR4, `1 TiB` host RAM, warm page cache).
- **Prompt Suites & Measurement Rules**:
  - **Standard 10-Domain Bilingual Suite**: Committed `benchmarks/prompts/qwen4_35b/sparkdash/` (**EN**: `structured_c1.json`, `code_c1.json`, `prose_c1.json`, `json_c1.json` [Free JSON], `json_guided_c1.json` [JSON Schema Grammar-Guided]) and 1:1 difficulty-matched `sparkdash_ko/` (**KO**: 5 matched items), verified by [`SHA256SUMS.txt`](../benchmarks/prompts/SHA256SUMS.txt).
  - **Best-of-3 Protocol**: `vx bench --each-item --n 1 --slots 1 --ctx 4096 --reps 4 --max-tokens 256 --no-think --no-reuse` (1 warmup pass discarded + Best-of-3 `peak_steady_tok_s` and mean accepted tokens per verification round `E[τ]`).
  - **Acceptance Modes**:
    - **100% Strict Lossless (`--no-relax`)**: Measured separately at **`T = 0.0`** (greedy token-for-token exact vs target) and **`T = 0.7`** (exact lossless speculative rejection sampling). Free JSON (`json_c1.json`) and JSON Schema Grammar-Guided (`json_guided_c1.json`) are reported separately.
    - **Default (`T = 0.0`)**: VoltaXceed's default quality-gated relaxed greedy acceptance (`--relax 0.30, prose=0.10`, non-lossless) across the 8 unshaped domains (grammar-guided JSON always runs strictly masked).
  - **TTFT-Separated Pure Prefill**: Standalone `vx-prefill prefill --opt-in pf_hi --max-requests 1 --bench 4` (Best-of-3 excluding warmup #0, `0` failures) at **`4K` / `16K` / `32K`** tokens (`ctx_{4,16,32}k.tok` for `Qwen4-35B`; `en_{4,16,32}k.tok` for `Qwen3.8-Flash-Next`).

---

## 2. Maintained 6-Configuration Pure-Stock (`300 W` / `877.5 MHz`) `VTQ 1.0` Baseline

### 2.1 `Qwen4-35B-A3B-KO` (`35B MoE`, `VTQ-5.1bpw` + `DFlash2-B16`, `--lang-guard auto`)
- **Model & Drafter**: [`karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) (`24.54 GB` core + `11.52 GB` host-RAM `PLE`) + [`karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) (`790 MB`, co-resident on the target card(s) — zero extra drafter GPUs).

#### A. 100% Strict Lossless (`--no-relax`) — `T = 0.0` & `T = 0.7` (`peak tok/s (E[τ])`)

| Topology (Pure Stock `300 W` / `877.5 MHz`) | Parallelism & Drafter | EN Struct (`T=0.0` / `0.7`) | EN Code (`T=0.0` / `0.7`) | EN Prose (`T=0.0` / `0.7`) | EN JSON Free / Guided (`T=0.0` · `0.7`) | KO Struct (`T=0.0` / `0.7`) | KO Code (`T=0.0` / `0.7`) | KO Prose (`T=0.0` / `0.7`) | KO JSON Free / Guided (`T=0.0` · `0.7`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1× V100-16GB` (PCIe)** | Single (`VR` `VTQ-Direct` + AVX2 `int8`, `DFlash2-B16`) | `388.56` (`7.89`) / `259.97` (`7.81`) | `260.12` (`6.12`) / `179.25` (`5.93`) | `119.48` (`2.38`) / `105.67` (`2.52`) | `162.31` / `153.25` (`4.23`/`4.23`)<br>`T=0.7`: `159.18` / `158.62` | `278.12` (`7.65`) / `316.17` (`7.65`) | `207.55` (`6.38`) / `225.22` (`6.22`) | `110.24` (`2.56`) / `110.18` (`2.82`) | `215.67` / `174.96` (`5.03`/`5.07`)<br>`T=0.7`: `206.74` / `185.82` |
| **`2× V100-16GB` (Pure PCIe)** | `TP-EP-2` (`--stage-link host`, `0` miss, `DFlash2-B16`) | `505.94` (`8.69`) / `453.64` (`8.50`) | `488.30` (`8.14`) / `372.21` (`6.95`) | `234.06` (`2.72`) / `197.45` (`2.68`) | `299.43` / `258.11` (`4.81`/`4.23`)<br>`T=0.7`: `234.27` / `241.22` | `483.30` (`9.11`) / `416.36` (`9.00`) | `387.23` (`8.32`) / `350.44` (`7.65`) | `195.85` (`2.58`) / `203.30` (`2.67`) | `302.91` / `304.39` (`5.62`/`5.35`)<br>`T=0.7`: `254.75` / `265.30` |
| **`4× V100-16GB` (NVLink 2.0)** | `TP-EP-4` (`0` miss, `DFlash2-B16`) | `741.64` (`9.11`) / `680.70` (`9.00`) | `729.99` (`9.56`) / `573.00` (`5.93`) | `300.24` (`2.75`) / `258.40` (`2.66`) | `451.26` / `365.87` (`4.64`/`4.45`)<br>`T=0.7`: `342.30` / `327.57` | `738.97` (`9.33`) / `665.88` (`9.33`) | `615.53` (`8.23`) / `573.61` (`8.41`) | `282.50` (`2.54`) / `283.72` (`2.64`) | `465.72` / `413.03` (`5.13`/`5.50`)<br>`T=0.7`: `408.54` / `397.70` |

#### B. Default (`T = 0.0`, `--relax 0.30`, `peak tok/s (E[τ])`) & TTFT-Separated Pure `vx-prefill` (`4K / 16K / 32K`, `tok/s`)

| Topology (Pure Stock `300 W` / `877.5 MHz`) | EN Struct | EN Code | EN Prose | EN JSON Free | KO Struct | KO Code | KO Prose | KO JSON Free | **Pure `vx-prefill` `4K / 16K / 32K`** (`--opt-in pf_hi`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1× V100-16GB` (PCIe)** | `372.48` (`7.50`) | `262.49` (`6.83`) | `146.94` (`3.27`) | `178.62` (`4.47`) | `279.04` (`7.73`) | `209.54` (`6.47`) | `135.56` (`2.94`) | `209.37` (`5.24`) | `2,418.8` / `2,068.1` / `2,246.0` |
| **`2× V100-16GB` (Pure PCIe)** | `511.45` (`8.69`) | `520.76` (`8.90`) | `270.89` (`3.36`) | `287.65` (`4.90`) | `442.73` (`9.11`) | `395.84` (`8.90`) | `227.41` (`3.01`) | `294.54` (`6.22`) | `2,915.4` / `3,315.7` / `3,262.7` |
| **`4× V100-16GB` (NVLink 2.0)** | `721.34` (`9.00`) | `766.53` (`10.20`) | `356.83` (`3.38`) | `440.06` (`4.84`) | `725.94` (`9.22`) | `654.79` (`8.79`) | `318.77` (`3.08`) | `527.43` (`6.43`) | `9,311.3` / `8,031.1` / `6,993.6` |

---

### 2.2 `Qwen3.8-Flash-Next` (`120B MoE`, `VTQ-3.4bpw` + Bundled `mtp.vxd`)
- **Model & Drafter**: [`karwin7664/VX-P6-Uncensored-VTQ-3.4bpw`](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw) (`55.05 GB` core / `3.50` effective bpw + `28.80 GB` host-RAM `PLE`, bundled `mtp.vxd` 1-head MTP drafter). Selected as the canonical `3.x bpw` tier because `55.05 GB` is the highest-precision `VTQ 1.0` tier that fits `4× 16 GB` (`64 GB`) V100 rigs `100%` All-VRAM with `0` expert misses and `~7.4 GB` KV headroom while streaming cleanly over `1×` / `2×` PCIe.

#### A. 100% Strict Lossless (`--no-relax`) — `T = 0.0` & `T = 0.7` (`peak tok/s (E[τ])`)

| Topology (Pure Stock `300 W` / `877.5 MHz`) | Parallelism & Drafter | EN Struct (`T=0.0` / `0.7`) | EN Code (`T=0.0` / `0.7`) | EN Prose (`T=0.0` / `0.7`) | EN JSON Free / Guided (`T=0.0` · `0.7`) | KO Struct (`T=0.0` / `0.7`) | KO Code (`T=0.0` / `0.7`) | KO Prose (`T=0.0` / `0.7`) | KO JSON Free / Guided (`T=0.0` · `0.7`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1× V100-16GB` (PCIe)** | Single (`VR` `VTQ-Direct` + AVX2 `int8`, `mtp.vxd`) | `125.00` (`3.98`) / `103.41` (`3.98`) | `91.66` (`3.85`) / `80.18` (`3.69`) | `74.75` (`2.73`) / `62.07` (`2.71`) | `93.00` / `82.58` (`3.37`/`3.56`)<br>`T=0.7`: `86.26` / `74.85` | `113.16` (`3.98`) / `103.96` (`3.98`) | `87.03` (`3.75`) / `79.11` (`3.70`) | `70.59` (`2.47`) / `60.90` (`2.31`) | `89.04` / `79.46` (`3.77`/`3.73`)<br>`T=0.7`: `83.14` / `72.68` |
| **`2× V100-16GB` (Pure PCIe)** | `PP-2` (`--stage-link host` `VTQ-Direct` + AVX2 `int8`, `mtp.vxd`) | `225.18` (`3.90`) / `197.38` (`3.86`) | `165.25` (`3.58`) / `138.86` (`3.43`) | `107.29` (`2.71`) / `104.05` (`2.59`) | `156.73` / `104.48` (`3.33`/`3.56`)<br>`T=0.7`: `135.07` / `98.39` | `201.66` (`3.83`) / `206.86` (`3.81`) | `147.08` (`3.40`) / `134.84` (`3.30`) | `92.47` (`2.35`) / `86.55` (`2.26`) | `154.61` / `111.96` (`3.31`/`3.77`)<br>`T=0.7`: `136.48` / `104.12` |
| **`4× V100-16GB` (NVLink 2.0)** | `TP-EP-4` (`0` miss, `100%` All-VRAM + `mtp.vxd`) | `398.47` (`7.50`) / `326.36` (`7.50`) | `340.60` (`6.54`) / `279.02` (`7.08`) | `204.30` (`2.83`) / `160.30` (`2.80`) | `227.29` / `185.85` (`4.81`/`5.67`)<br>`T=0.7`: `224.80` / `181.11` | `357.03` (`7.50`) / `307.95` (`7.50`) | `276.96` (`6.22`) / `237.52` (`6.07`) | `158.10` (`2.58`) / `131.91` (`2.38`) | `256.53` / `206.95` (`5.54`/`6.38`)<br>`T=0.7`: `205.39` / `190.63` |

#### B. Default (`T = 0.0`, `--relax 0.30`, `peak tok/s (E[τ])`) & TTFT-Separated Pure `vx-prefill` (`4K / 16K / 32K`, `tok/s`)

| Topology (Pure Stock `300 W` / `877.5 MHz`) | EN Struct | EN Code | EN Prose | EN JSON Free | KO Struct | KO Code | KO Prose | KO JSON Free | **Pure `vx-prefill` `4K / 16K / 32K`** (`--opt-in pf_hi`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1× V100-16GB` (PCIe)** | `122.64` (`3.98`) | `95.35` (`3.96`) | `87.06` (`3.24`) | `94.90` (`3.77`) | `113.93` (`3.98`) | `90.28` (`3.88`) | `77.36` (`3.00`) | `88.89` (`3.84`) | `1,075.6` / `926.9` / `835.7` |
| **`2× V100-16GB` (Pure PCIe)** | `221.04` (`3.84`) | `164.68` (`3.62`) | `137.02` (`3.16`) | `177.53` (`3.70`) | `223.95` (`3.83`) | `158.18` (`3.51`) | `124.02` (`2.95`) | `174.35` (`3.59`) | `880.8` / `1,429.5` / `1,495.9` |
| **`4× V100-16GB` (NVLink 2.0)** | `396.63` (`7.50`) | `372.69` (`6.77`) | `246.72` (`3.31`) | `309.60` (`6.89`) | `347.70` (`7.50`) | `307.19` (`7.08`) | `187.70` (`3.04`) | `265.57` (`6.22`) | `4,360.5` / `2,879.8` / `2,477.2` |

---

## 3. Supported Special Topologies & `6× V100` (`4+2`) `1,002.26 tok/s` Showcase

- **Dedicated `6× V100-SXM2-16GB` (`4+2` Target + Dual-Drafter Lookahead) Showcase**:
  - **100% Pure Factory Stock (`300 W` TDP, `877.5 MHz` HBM2, `<= 1,530 MHz` SM)**: **`797.67 tok/s`** Default (`4+2`, `E[τ] = 10.52`), **`748.34 tok/s`** (`4+1`) / **`745.71 tok/s`** (`4+2`) 100% Strict Lossless (`--no-relax`), **`9,297.7 tok/s`** `4K` Pure Prefill (`0.441 s`).
  - **[`volta-doctor`](https://github.com/wjsghk7664/volta-doctor) Zero-Flash Clock-Tuned (Within Factory `300 W` TDP, Stock VFE Voltage, `ECC DBE = 0`)**: **`1,002.26 tok/s`** Default (`E[τ] = 11.59`, `3/3` reps `> 1,001 tok/s`), **`886.28 tok/s` EN Code / `872.72 tok/s` KO Struct** 100% Strict Lossless, **`804.50 tok/s` KO Struct** `T = 0.7` Lossless, and **`10,148.6 / 8,699.7 / 8,537.0 tok/s`** (`4K / 16K / 32K`) Pure Prefill. Full recipe: **[docs/SHOWCASE_QWEN4_1000TOK_V100.md](SHOWCASE_QWEN4_1000TOK_V100.md)**.
- **Other Supported Volta Topologies (Zero-Maintenance Reference Catalog)**:
  - `1× V100-32GB` (All-VRAM `Qwen4 VTQ-4.5/5.1bpw` up to `128K` context) & `Titan V 12GB`
  - Asymmetric Mixed-VRAM PCIe: `16 + 32 GB` (`PP-2`) & `16 + 16 + 32 GB` (`64 GB` All-VRAM `PP-3`)
  - Odd-Count & Cross-NUMA: `3× V100` Pure `EP-3` (`--parallel tp_ep`), `2+1` (`2× TP-EP-2` + `1× DFlash2`), `4×` Cross-NUMA `SYS` PCIe
  - Hybrid & Multi-Replica: `5× V100` `1+4 NVLink Hybrid` (All-VRAM `4.2bpw` & `Prefix-S3` `5.1bpw`), `4+1` Dedicated Drafter, `2× TP-EP-2` (`4×` GPUs) & `2× [TP-EP-2 + DFlash2]` (`6×` GPUs, `--stages "0,1;2,3"`), and 3-tier `VRAM + RAM + NVMe SSD` (`io_uring` `vx-tier`). See **[docs/OPTIMAL_SETUP_GUIDE.md](OPTIMAL_SETUP_GUIDE.md)** and **[profiles/volta/README.md](../profiles/volta/README.md)**.

---

<a id="4-calibration-free-gguf-native-fitq-128-quality-ladders-large-sample-kl--95-bootstrap-cis"></a>

## 4. Model-Intrinsic Quantization Quality Ladders (Large-Sample KL & 95% Bootstrap CIs)

Both **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** (`VTQ_T2..T5`, GGUF types `64..69`, Volta `8×128` Quadpair Direct-`HMMA.884` layout achieving `0-ULP` FP16 kernel parity on `Qwen4-35B-A3B` `n_ff = 512` and `13.4 → 28.4 dB` monotonic SQNR across `2.2 → 5.1 bpw`) and **`FITQ-128`** (`FITQ_T2..T5`, GGUF types `58..63`, Walsh-Hadamard rotated-activation `R_128`) are **100% calibration-free (zero imatrix)**, retaining dense projections in `Q8_0` and routers in `BF16`.

> **Reference & Statistical Disclosure**: Teacher-forced KL divergences below are scored against each family's `Q8_0` GGUF reference (`VX-P6-Uncensored-Q8_0` across `n_pos = 2,017` positions; `VX-Qwen4-35B-A3B-KO-Q8_0` across `n_pos = 4,946` positions). All 95% prompt-cluster confidence intervals (`clus95`) and paired ratios are computed via **`benchmarks/eval_kl_bootstrap.py`** (`--seed 42 --resamples 10000`).

### 4.1 `Qwen3.8-Flash-Next` (`120B MoE`) Quality Ladder (`n_pos = 2,017`, vs `Q8_0`)

| Model (Core Size · Total Core bpw) | `KL_mean` (↓) | `95%` Prompt-Cluster CI | `KL_med` (↓) | `p95` KL | `argmax` vs `Q8_0` | Notes |
|---|---:|---|---:|---:|---:|---|
| **`FITQ-2.2bpw`** (`37.43 GB`, `2.38`) | `0.06735` | `[0.05052, 0.08808]` | `0.00321` | `0.36628` | `92.86%` (`1,873/2,017`) | `9 GB` smaller than `NL3-XXS` (paired ratio `1.13× [1.00×, 1.27×]`) |
| **`FITQ-2.8bpw`** (`47.50 GB`, `3.02`) | `0.03017` | `[0.02391, 0.03701]` | `0.00083` | `0.17204` | `95.44%` (`1,925/2,017`) | `8 GB` smaller than `NL3-CNY256`, overlapping KL CI |
| **`FITQ-3.4bpw`** (`55.04 GB`, `3.50`) | **`0.01506`** | **`[0.01118, 0.01961]`** | **`0.00032`** | `0.07188` | **`96.73%`** (`1,951/2,017`) | **`1.84×` `[1.52×, 2.15×]` lower KL than `NL3-CNY256`; matches `VTQ-3.4bpw` `55.05 GB` budget** |
| **`FITQ-3.7bpw`** (`60.08 GB`, `3.82`) | `0.00962` | `[0.00743, 0.01207]` | `0.00018` | `0.05095` | `97.32%` (`1,963/2,017`) | Paired `3.4/3.7 = 1.57× [1.37×, 1.79×]` (strictly monotonic) |
| **`FITQ-4.2bpw`** (`67.63 GB`, `4.30`) | `0.00742` | `[0.00540, 0.00966]` | `0.00010` | `0.03677` | `97.42%` (`1,965/2,017`) | Matches `T4-IQ4XS` (`0.99× [0.82×, 1.23×]`) at `3 GB` smaller size |
| **`FITQ-4.5bpw`** (`72.66 GB`, `4.62`) | `0.00558` | `[0.00396, 0.00733]` | `0.00008` | `0.02605` | `97.87%` (`1,974/2,017`) | `5× V100` (`0` misses) |
| **`FITQ-5.1bpw`** (`82.73 GB`, `5.26`) | **`0.00290`** | **`[0.00213, 0.00381]`** | **`0.00005`** | `0.01409` | **`98.12%`** (`1,979/2,017`) | Paired `4.5/5.1 = 1.92× [1.62×, 2.31×]` (strictly monotonic) |
| *Ref: `NL3-XXS` (300K imatrix, `46.5 GB`)* | `0.07636` | `[0.05398, 0.10365]` | `0.00275` | `0.41298` | `92.71%` (`1,870/2,017`) | `48 GB` baseline |
| *Ref: `NL3-CNY256` (300K imatrix, `55.5 GB`)* | `0.02763` | `[0.02030, 0.03604]` | `0.00071` | `0.14553` | `95.64%` (`1,929/2,017`) | `64 GB` baseline |
| *Ref: `T4-IQ4XS` (standard GGUF, `70.6 GB`)* | `0.00737` | `[0.00561, 0.00928]` | `0.00011` | `0.03279` | `97.72%` (`1,971/2,017`) | `80 GB` baseline |

### 4.2 `Qwen4-35B-A3B` (`35B MoE`) Quality Ladder (`n_pos = 4,946`, vs `KO-Q8_0`)

| Model (Core Size · `+ 11.52 GB` RAM PLE) | `KL_mean` (↓) | `95%` Prompt-Cluster CI | `KL_med` (↓) | `p95` KL | `argmax` vs `KO-Q8_0` |
|---|---:|---|---:|---:|---:|
| **`FITQ-2.2bpw`** (`12.46 GB`) | `0.51530` | `[0.46087, 0.56769]` | `0.20507` | `2.13036` | `74.20%` (`3,670/4,946`) |
| **`FITQ-2.8bpw`** (`15.15 GB`) | `0.28141` | `[0.24375, 0.32689]` | `0.08513` | `1.16722` | `81.58%` (`4,035/4,946`) |
| **`FITQ-3.4bpw`** (`17.16 GB`) | `0.17944` | `[0.15663, 0.20616]` | `0.04414` | `0.68834` | `85.83%` (`4,245/4,946`) |
| **`FITQ-3.7bpw`** (`18.50 GB`) | `0.12514` | `[0.11045, 0.14002]` | `0.02938` | `0.50508` | `88.52%` (`4,378/4,946`) |
| **`FITQ-4.2bpw`** (`20.52 GB`) | `0.08303` | `[0.06795, 0.09974]` | `0.01742` | `0.31039` | `90.50%` (`4,476/4,946`) |
| **`FITQ-4.5bpw`** (`21.86 GB`) | **`0.07574`** | **`[0.06263, 0.08989]`** | **`0.01422`** | `0.29241` | `90.17%` (`4,460/4,946`) |
| **`FITQ-5.1bpw`** (`24.54 GB`) | **`0.04593`** | **`[0.03646, 0.05676]`** | **`0.00822`** | `0.18318` | **`92.82%`** (`4,591/4,946`) |

- **Live `--lang-guard auto` Verification**: Verified `0/15` CJK token leaks across `komix15` Korean prompts while preserving full Chinese (`han = 58`) and Japanese (`kana = 49, han = 44`) pass-through when prompted in those scripts.

---

<a id="6-reproducing-benchmarks--verification-gates"></a>

## 5. Reproducing the 6 Canonical Benchmarks & Verification Gates

```bash
# 1. Verify committed prompt SHA-256 digests and generate deterministic 16K..128K Qwen4 context files
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
python3 benchmarks/prompts/qwen4_35b/gen_long_ctx.py

# 2. Verify Volta sm_70 kernel accuracy across all 44 formats (including VTQ_T2..T5 & FITQ_T2..T5) + speculative parity
./build-volta/vx gpu-kcheck ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf --device 0
./build-volta/vx-prefill pf-kcheck ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf --device 0
./build-volta/vx-spec check ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep --drafter @embedded \
  --prompts benchmarks/prompts/qwen4_35b/parity.tok --engine-rows 24 --mode reproducible --lang-guard force

# 3. Reproduce Qwen4-35B-A3B-KO VTQ-5.1bpw across 1x PCIe / 2x Pure PCIe / 4x NVLink2 (add/omit --no-relax for Lossless vs Default)
# [1x PCIe]:
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
./build-volta/vx bench ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0 --lang-guard auto --set benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json --each-item \
  --n 1 --slots 1 --ctx 4096 --reps 4 --max-tokens 256 --no-relax --no-think --no-reuse

# [2x Pure PCIe (no NVLink)]:
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
./build-volta/vx bench ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1 --parallel tp_ep --stage-link host --lang-guard auto \
  --set benchmarks/prompts/qwen4_35b/sparkdash/structured_c1.json --each-item \
  --n 1 --slots 1 --rows 16 --ctx 4096 --reps 4 --max-tokens 256 --no-relax --no-think --no-reuse

# [4x NVLink 2.0]:
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
./build-volta/vx bench ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep --lang-guard auto \
  --set benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json --each-item \
  --n 1 --slots 1 --rows 16 --ctx 4096 --reps 4 --max-tokens 256 --no-relax --no-think --no-reuse

# 4. Reproduce Qwen3.8-Flash-Next (120B) VTQ-3.4bpw across 1x PCIe (--stages 0), 2x Pure PCIe (--stages 0,1 --parallel pp --stage-link host), and 4x NVLink2 (--stages 0,1,2,3 --parallel tp_ep)
./build-volta/vx bench ./models/flash-vtq34/VX-P6-Uncensored-VTQ-3.4bpw-00001-of-00004.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --set benchmarks/prompts/qwen4_35b/sparkdash/structured_c1.json --each-item \
  --n 1 --slots 1 --ctx 4096 --reps 4 --max-tokens 256 --no-relax --no-think --no-reuse

# 5. Reproduce TTFT-separated 4K / 16K / 32K pure prefill
./build-volta/vx-prefill prefill ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep --opt-in pf_hi \
  --prompts benchmarks/prompts/qwen4_35b/ctx_4k.tok,benchmarks/prompts/qwen4_35b/ctx_16k.tok,benchmarks/prompts/qwen4_35b/ctx_32k.tok \
  --max-requests 1 --max-context 33792 --bench 4
```
