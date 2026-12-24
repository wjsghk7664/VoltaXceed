# VoltaXceed Verified Benchmarks (NVIDIA Volta `sm_70`)

[Back to README](../README.md) · [1,000+ tok/s Showcase](SHOWCASE_QWEN4_1000TOK_V100.md) · [Community Benchmarks (by Release)](COMMUNITY_BENCHMARKS.md) · [Optimal Setup Guide](OPTIMAL_SETUP_GUIDE.md)

VoltaXceed maintains **6 canonical pure factory-stock V100 benchmark configurations** as its single source of truth across releases:

- **Topologies**: `1× V100-16GB PCIe`, `2× V100-16GB Pure PCIe`, and `4× V100-16GB NVLink 2.0`.
- **Canonical Models**: **`Qwen4-35B-A3B-KO VTQ-5.1bpw`** and **`Qwen3.8-Flash-Next 120B VTQ-3.4bpw`**.
- **Showcase Separation**: Special multi-drafter and clock-tuned showcase results (`6× V100` `4+2` **`1,002.26 tok/s`**) are strictly separated into **[docs/SHOWCASE_QWEN4_1000TOK_V100.md](SHOWCASE_QWEN4_1000TOK_V100.md)**.

---

## 1. Test Hardware & Standard Measurement Protocol

- **Hardware & Pure Factory-Stock Clock / Power Baseline**:
  - **GPUs**: NVIDIA Tesla V100-SXM2-16GB (`sm_70`, PCIe Gen3 x16 `12.6–13.1 GB/s`, `24/24` NVLink 2.0 full mesh on 4-GPU runs).
    - On 2-GPU Pure-PCIe runs, `--stage-link host` forces host-mailbox PCIe and disables NVLink P2P.
  - **Clocks & TDP (100% Pure Factory Stock)**:
    - **`300.00 W`** factory default V100-SXM2 TDP (`250 W` on V100-PCIe) and **`<= 1,530 MHz`** locked stock maximum SM boost with stock VFE voltage.
    - **`877.5 MHz`** hardware-metered HBM2 (`815–817 GB/s` STREAM copy), with `ECC DBE = 0`, `PCIe AER = 0`, and `Xid = 0`.
  - **Host CPU & Memory (`1×` / `2×` Offload Runs)**: Dual-socket AMD EPYC Zen2 (`1 TiB` host RAM, warm page cache).
    - `qwen4exp` offload pins to one local socket (`30` physical AVX2 cores across 8-channel DDR4).
    - `mistral5` S3 offload uses NUMA-interleaved dual-socket AVX2+FMA (`60` physical cores across 16-channel DDR4).
- **Prompt Suites & Measurement Rules**:
  - **Standard 10-Domain Bilingual Suite** (verified by [`SHA256SUMS.txt`](../benchmarks/prompts/SHA256SUMS.txt)):
    - **EN (`benchmarks/prompts/qwen4_35b/sparkdash/`)**: `structured_c1.json`, `code_c1.json`, `prose_c1.json`, `json_c1.json` (Free JSON), `json_guided_c1.json` (JSON Schema Grammar-Guided).
    - **KO (`sparkdash_ko/`)**: 5 difficulty-matched 1:1 Korean items.
  - **Best-of-3 Protocol**: `vx bench --each-item --n 1 --slots 1 --ctx 4096 --reps 4 --max-tokens 256 --no-think --no-reuse`.
    - Discards 1 warmup pass and reports Best-of-3 `peak_steady_tok_s` and mean accepted tokens per verification round (`E[τ]`).
  - **Acceptance Modes**:
    - **100% Strict Lossless (`--no-relax`)**: Measured separately at **`T = 0.0`** (greedy token-for-token exact vs target) and **`T = 0.7`** (exact lossless speculative rejection sampling).
      - Free JSON (`json_c1.json`) and JSON Schema Grammar-Guided (`json_guided_c1.json`) are reported separately.
    - **Default (`T = 0.0`)**: VoltaXceed's default quality-gated relaxed greedy acceptance (`--relax 0.30, prose=0.10`, non-lossless) across the 8 unshaped domains.
      - Grammar-guided JSON always runs strictly masked.
  - **TTFT-Separated Pure Prefill**: Standalone `vx-prefill prefill --opt-in pf_hi --max-requests 1 --bench 4` (Best-of-3 excluding warmup #0, `0` failures).
    - Measured at **`4K` / `16K` / `32K`** tokens (`ctx_{4,16,32}k.tok` for `Qwen4-35B`; `en_{4,16,32}k.tok` for `Qwen3.8-Flash-Next`).

---

## 2. Maintained 6-Configuration Pure-Stock (`300 W` / `877.5 MHz`) `VTQ 1.0` Baseline (`v0.3.5` Decode · `v0.3.8` Pure Prefill)

### 2.1 `Qwen4-35B-A3B-KO` (`35B MoE`, `VTQ-5.1bpw` + `DFlash2-B16`, `--lang-guard auto`)

- **Target Model**: [`karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) (`24.54 GB` core + `11.52 GB` host-RAM `PLE`).
- **Drafter**: [`karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) (`790 MB`, co-resident on the target card(s) — zero extra drafter GPUs).

#### A. 100% Strict Lossless (`--no-relax`) — `T = 0.0` & `T = 0.7` (`peak tok/s (E[τ])`)

| Topology (Pure Stock `300 W` / `877.5 MHz`) | Parallelism & Drafter | EN Struct (`T=0.0` / `0.7`) | EN Code (`T=0.0` / `0.7`) | EN Prose (`T=0.0` / `0.7`) | EN JSON Free / Guided (`T=0.0` · `0.7`) | KO Struct (`T=0.0` / `0.7`) | KO Code (`T=0.0` / `0.7`) | KO Prose (`T=0.0` / `0.7`) | KO JSON Free / Guided (`T=0.0` · `0.7`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1× V100-16GB` (PCIe)** | Single (`VR` `VTQ-Direct` + AVX2 `int8`, `DFlash2-B16`) | `391.55` (`7.97`) / `351.90` (`7.65`) | `291.82` (`6.95`) / `229.02` (`5.80`) | `146.14` (`2.54`) / `144.55` (`2.65`) | `209.98` / `214.59` (`4.01`/`4.23`)<br>`T=0.7`: `212.68` / `198.41` | `374.74` (`7.81`) / `351.26` (`7.65`) | `271.28` (`6.43`) / `240.75` (`6.02`) | `144.14` (`2.68`) / `140.27` (`2.73`) | `234.80` / `227.06` (`4.66`/`4.94`)<br>`T=0.7`: `191.47` / `212.36` |
| **`2× V100-16GB` (Pure PCIe)** | `TP-EP-2` (`--stage-link host`, `0` miss, `DFlash2-B16`) | `529.47` (`8.79`) / `467.93` (`8.79`) | `529.51` (`9.33`) / `389.19` (`6.32`) | `233.69` (`2.64`) / `208.86` (`2.71`) | `310.99` / `290.54` (`4.32`/`4.09`)<br>`T=0.7`: `279.17` / `300.04` | `530.83` (`9.11`) / `470.52` (`9.11`) | `477.00` (`8.50`) / `444.77` (`7.50`) | `232.06` (`2.82`) / `220.84` (`2.84`) | `366.35` / `392.37` (`5.71`/`5.03`)<br>`T=0.7`: `306.81` / `319.40` |
| **`4× V100-16GB` (NVLink 2.0)** | `TP-EP-4` (`0` miss, `DFlash2-B16`) | `736.47` (`8.90`) / `649.87` (`9.00`) | `742.02` (`9.33`) / `607.96` (`7.81`) | `298.25` (`2.72`) / `309.43` (`2.82`) | `390.73` / `383.79` (`4.35`/`4.27`)<br>`T=0.7`: `367.93` / `355.25` | `726.35` (`9.22`) / `662.74` (`9.33`) | `654.58` (`8.69`) / `634.10` (`8.32`) | `277.86` (`2.67`) / `246.98` (`2.61`) | `491.83` / `519.62` (`5.67`/`5.67`)<br>`T=0.7`: `450.65` / `438.77` |

#### B. Default (`T = 0.0`, `--relax 0.30`, `peak tok/s (E[τ])`) & TTFT-Separated Pure `vx-prefill` (`4K / 16K / 32K`, `tok/s`)

| Topology (Pure Stock `300 W` / `877.5 MHz`) | EN Struct | EN Code | EN Prose | EN JSON Free | KO Struct | KO Code | KO Prose | KO JSON Free | **Pure `vx-prefill` `4K / 16K / 32K`** (`v0.3.8`, `--opt-in pf_hi`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1× V100-16GB` (PCIe)** | `387.74` (`7.97`) | `288.04` (`6.89`) | `168.47` (`3.01`) | `216.43` (`4.53`) | `370.68` (`7.81`) | `277.52` (`6.71`) | `159.13` (`2.92`) | `243.46` (`5.39`) | **`4,246.9` / `4,720.6` / `4,450.8`** |
| **`2× V100-16GB` (Pure PCIe)** | `531.59` (`8.69`) | `531.14` (`8.69`) | `285.10` (`3.27`) | `335.84` (`5.10`) | `531.25` (`9.11`) | `466.66` (`8.41`) | `254.72` (`2.93`) | `373.63` (`6.32`) | **`5,622.7` / `5,574.7` / `5,564.3`** |
| **`4× V100-16GB` (NVLink 2.0)** | `707.22` (`8.90`) | `787.69` (`10.93`) | `365.04` (`3.37`) | `457.89` (`5.10`) | `721.96` (`9.33`) | `657.52` (`8.79`) | `322.81` (`3.11`) | `534.57` (`6.43`) | **`14,530.9` / `13,755.8` / `13,525.0`** *(fast: `14,517.8` / `15,082.1` / `15,985.7`)* |

---

### 2.2 `Qwen3.8-Flash-Next` (`120B MoE`, `VTQ-3.4bpw` + Bundled `mtp.vxd`)

- **Target Model & Drafter**: [`karwin7664/VX-P6-Uncensored-VTQ-3.4bpw`](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw) (`55.05 GB` core / `3.50` effective bpw + `28.80 GB` host-RAM `PLE`, bundled `mtp.vxd` 1-head MTP drafter).
- **Tier Selection**: `55.05 GB` is the highest-precision `VTQ 1.0` tier fitting `4× 16 GB` (`64 GB`) V100 rigs `100%` All-VRAM.
  - Leaves `0` expert misses and `~7.4 GB` KV headroom on `4×`, while streaming cleanly over `1×` / `2×` PCIe.

#### A. 100% Strict Lossless (`--no-relax`) — `T = 0.0` & `T = 0.7` (`peak tok/s (E[τ])`)

| Topology (Pure Stock `300 W` / `877.5 MHz`) | Parallelism & Drafter | EN Struct (`T=0.0` / `0.7`) | EN Code (`T=0.0` / `0.7`) | EN Prose (`T=0.0` / `0.7`) | EN JSON Free / Guided (`T=0.0` · `0.7`) | KO Struct (`T=0.0` / `0.7`) | KO Code (`T=0.0` / `0.7`) | KO Prose (`T=0.0` / `0.7`) | KO JSON Free / Guided (`T=0.0` · `0.7`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1× V100-16GB` (PCIe)** | Single (`VR` `VTQ-Direct` + AVX2 `int8`, `mtp.vxd`) | `168.96` (`7.97`) / `164.80` (`7.97`) | `115.50` (`6.77`) / `103.15` (`6.73`) | `74.15` (`2.99`) / `71.82` (`3.17`) | `114.52` / `97.22` (`5.50`/`4.84`)<br>`T=0.7`: `103.95` / `96.87` | `178.02` (`7.97`) / `168.15` (`7.97`) | `109.87` (`6.54`) / `100.26` (`6.21`) | `73.51` (`2.83`) / `66.84` (`2.51`) | `118.72` / `103.91` (`5.98`/`6.07`)<br>`T=0.7`: `107.56` / `98.32` |
| **`2× V100-16GB` (Pure PCIe)** | `PP-2` (`--stage-link host` `VTQ-Direct` + AVX2 `int8`, `mtp.vxd`) | `249.79` (`6.65`) / `245.00` (`6.54`) | `179.42` (`5.57`) / `188.55` (`5.88`) | `119.00` (`3.08`) / `105.61` (`2.98`) | `137.23` / `123.68` (`3.96`/`5.24`)<br>`T=0.7`: `146.81` / `114.11` | `271.43` (`7.15`) / `248.68` (`6.89`) | `165.40` (`5.39`) / `156.28` (`5.50`) | `104.26` (`2.69`) / `93.11` (`2.47`) | `173.04` / `138.63` (`4.75`/`5.84`)<br>`T=0.7`: `159.52` / `133.85` |
| **`4× V100-16GB` (NVLink 2.0)** | `TP-EP-4` (`0` miss, `100%` All-VRAM + `mtp.vxd`) | `403.38` (`7.50`) / `381.31` (`7.50`) | `344.93` (`6.54`) / `346.52` (`7.08`) | `218.79` (`2.83`) / `192.75` (`2.80`) | `267.49` / `206.30` (`4.81`/`5.67`)<br>`T=0.7`: `287.68` / `197.35` | `405.07` (`7.50`) / `382.58` (`7.50`) | `336.62` (`6.22`) / `302.07` (`6.07`) | `189.31` (`2.58`) / `161.11` (`2.38`) | `303.41` / `230.24` (`5.54`/`6.38`)<br>`T=0.7`: `268.61` / `212.89` |

#### B. Default (`T = 0.0`, `--relax 0.30`, `peak tok/s (E[τ])`) & TTFT-Separated Pure `vx-prefill` (`4K / 16K / 32K`, `tok/s`)

| Topology (Pure Stock `300 W` / `877.5 MHz`) | EN Struct | EN Code | EN Prose | EN JSON Free | KO Struct | KO Code | KO Prose | KO JSON Free | **Pure `vx-prefill` `4K / 16K / 32K`** (`v0.3.8`, `--opt-in pf_hi`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1× V100-16GB` (PCIe)** | `166.70` (`7.97`) | `112.78` (`6.65`) | `89.73` (`3.70`) | `128.53` (`5.80`) | `179.38` (`7.97`) | `115.76` (`6.89`) | `85.93` (`3.40`) | `116.94` (`6.07`) | **`1,147.9` / `1,914.8` / `1,876.5`** |
| **`2× V100-16GB` (Pure PCIe)** | `257.35` (`6.77`) | `183.73` (`5.53`) | `154.42` (`3.90`) | `188.87` (`5.17`) | `255.35` (`6.65`) | `196.99` (`5.84`) | `123.62` (`3.24`) | `193.00` (`5.28`) | **`1,503.0` / `2,541.3` / `2,755.2`** |
| **`4× V100-16GB` (NVLink 2.0)** | `401.59` (`7.50`) | `377.70` (`6.77`) | `254.53` (`3.31`) | `363.64` (`6.89`) | `403.31` (`7.50`) | `368.99` (`7.08`) | `220.91` (`3.04`) | `333.64` (`6.22`) | **`6,702.4` / `6,533.6` / `6,178.0`** *(fast: `6,764.3` / `7,817.8` / `7,639.3`)* |

### 2.3 English-Specialized `DFlash2-B16` Drafters (`EN-DFlash2-B16 + EN-64K`) — Pure-Stock (`300 W` / `877.5 MHz`) A/B Verification (`--lang-guard auto-en`)

- **Distillation & Vocab**: Distilled on `2,000` leak-free 100%-English on-policy `D2TAP02` trajectories (zero overlap with `sparkDash` / `bench12`).
  - Uses bundled pure-English 64K draft vocabularies (`vocab64k_en.txt`, **`99.86%`** EN coverage vs `97.93%` for KO-64K — **`14.4×`** fewer EN draft OOVs).
  - Auto-discovered when co-located in the drafter directory.
- **A/B Measurement**: Measured back-to-back at 100% factory stock (`300 W / 877.5 MHz`, `ECC DBE = 0`, Best-of-3 excluding warmup).

- **`Qwen4-35B-A3B-EN-DFlash2-B16`** (`754 MB` BF16, `4× V100-16GB NVLink 2.0 TP-EP-4` on `VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`, co-resident):
  - **Default (`T = 0.0`, 4/4 EN domains faster)**:
    - `EN Code`: `767.28 →` **`806.46 tok/s (+5.1%)`** (`E[τ] 10.48 → 10.77`)
    - `EN Free JSON`: `455.73 →` **`510.36 tok/s (+12.0%)`** (`E[τ] 5.00 → 5.93`, `+18.6%`)
    - `EN Prose`: `350.99 →` **`374.84 tok/s (+6.8%)`** (`E[τ] 3.34 → 3.48`)
    - `EN Struct`: `717.34 →` **`734.77 tok/s (+2.4%)`**
  - **100% Strict Lossless (`--no-relax`)**:
    - `EN Code T=0.0`: `E[τ]` **`9.00 → 10.20 (+13.3%)`** (median `731.9 → 747.5`)
    - `EN Prose T=0.0`: peak `294.7 →` **`315.8 tok/s (+7.1%)`**
    - `EN Free JSON T=0.7`: peak `401.3 →` **`437.1 tok/s (+8.9%)`** (`E[τ] 4.75 → 5.28`)
    - `EN Schema-Guided JSON T=0.0/0.7`: `E[τ]` **`4.45 → 4.84 (+8.8%)`** / **`4.47 → 5.07 (+13.4%)`** (median `+7.3% / +11.4%`)
    - `EN Struct T=0.0/0.7`: peak **`740.3 / 661.1 tok/s`**
- **`VX-P6-EN-DFlash2-B16`** (`1.2 GB` BF16, `4+1` `4× V100 NVLink 2.0 TP-EP-4` + `1×` aux `DFlash2` on `Qwen3.8-Flash-Next 120B VTQ-3.4bpw`):
  - **Default (`T = 0.0`)**:
    - `EN Code`: `512.69 →` **`570.29 tok/s (+11.2%)`** (**`E[τ] = 11.56 → 13.39`**, `+15.8%`)
    - `EN Free JSON`: median `380.87 →` **`402.62 tok/s (+5.7%)`** (`E[τ] 7.50 → 7.97`)
    - `EN Struct`: median `497.34 →` **`518.20 tok/s (+4.2%)`** (`E[τ] 12.34 → 12.54`)
  - **100% Strict Lossless (`--no-relax`)**:
    - `EN Code T=0.0`: `E[τ]` **`9.33 → 10.07 (+7.9%)`** (median `414.3 →` **`455.4 tok/s +9.9%`**, peak `463.4`)
    - `EN Schema-Guided JSON T=0.0`: peak `288.4 →` **`299.0 tok/s (+3.7%)`** (`E[τ] 6.22 → 6.54`)
    - `EN Struct T=0.0`: median `501.5 →` **`518.1 tok/s (+3.3%)`** (`E[τ] 12.34 → 12.54`)
    - `EN Prose T=0.7`: median `170.2 →` **`184.1 tok/s (+8.2%)`** (`E[τ] 2.64 → 2.82`)

### 2.4 `v0.3.9` Pure Factory-Stock (`300 W` / `877.5 MHz`) Feature A/B Verification (`ECC DBE = 0`)

Directly measured on the frozen `v0.3.9` binary at 100% factory stock (`300 W / 877.5 MHz HBM2 [NDIV 65] / <= 1,530 MHz SM`).

All runs use Best-of-3 excluding warmup and `--no-reuse` with strict `SharedSuffixPool` privacy isolation:

- **Adaptive Variable Relaxed Acceptance (`VX_ADAPTIVE_RELAX=1` default vs `=0` static, Default `T = 0.0`)**:
  - `4× V100 NVLink` (`Qwen4-35B VTQ-5.1bpw` + `KO-DFlash2-B16`):
    - `EN Struct`: `702.74 →` **`732.14 tok/s (+4.2%, +29.4 tok/s)`** (eliminating static-relax slowdown)
    - `KO Struct`: `744.33 →` **`765.64 tok/s (+2.9%, med 722.2 → 732.9)`**
    - `EN Free JSON`: median `388.79 →` **`402.01 tok/s (+3.4%, E[τ] 4.87 → 4.94)`**
    - `EN Prose`: **`360.07 tok/s`** with **`0` false backoffs (`E[τ] = 3.86`, `198/198` identical rounds vs static)**
  - `2× V100 Pure PCIe` (`Qwen3.8-Flash-Next 120B VTQ-3.4bpw` + `mtp.vxd`):
    - `KO Struct`: **`253.23 tok/s`** (`med 249.62` vs `246.16` static / `232.58` `--no-relax`)
    - `EN Prose`: **`131.59 tok/s`** (`+13.1%` vs `116.30` `--no-relax`, `E[τ] 3.10 → 3.70`, TTFT `244 ms` vs `274 ms` static)
- **Lossless Grammar Jump-Forward (`VX_GRAMMAR_JUMP=1`, 100% Strict Lossless `--no-relax`)**:
  - `4× V100 NVLink` (`Qwen4-35B`):
    - `EN Schema-Guided JSON`: `435.45` (`=0`) / `383.79` (`v0.3.8`) → **`467.67 tok/s (+21.9% vs v0.3.8, E[τ] = 5.03)`**
    - `KO Schema-Guided JSON`: median `407.88` (`=0`) → **`487.20 tok/s (+19.4%, E[τ] 5.20 → 5.98)`**
  - `1× V100 PCIe` (`Qwen4-35B`): `EN Schema-Guided JSON` `214.59` (`v0.3.8`) → **`244.22 tok/s (+13.8%, E[τ] = 5.00)`**.
- **Lossless Pre-Suffix Bypass (`VX_DFLASH2_PRE_SUFFIX=1`) & `1× V100` Low-VRAM Diet (`Q4=2 + host_emb + host_cb + ws_lend` + exact FP32 CPU act)**:
  - `4× V100 NVLink` (`--no-relax`): `EN Struct` `705.96 →` **`721.77 tok/s (+15.8 tok/s)`** (`E[τ] 8.79 → 9.00`), `KO Struct` **`744.35 tok/s`** (`+18.0` vs `v0.3.8`).
  - `1× V100 PCIe` (`Qwen4-35B`, `--no-relax`):
    - VRAM experts expand **`4,285 → 4,761 (+11.1%, 9.59 GB)`**; misses drop **`49.6 → 29.9–36.9/win (-25.6%+)`**.
    - `EN Code`: TTFT drops **`352 → 304 ms`**, median rises **`275.91 → 287.82 tok/s (+4.3%)`**.
    - `EN Prose` rises **`146.14 → 155.37 tok/s (+6.3%)`**; `EN Free JSON` rises **`209.98 → 212.35 tok/s`** (`E[τ] 4.01 → 4.50`).
- **7-Mode KV & Active `KvTier::Ram` + Pure Prefill Zero-Regression Verification (`4× V100 NVLink`, `Qwen4-35B VTQ-5.1bpw`)**:
  - `vx-prefill --decode-check 8`: `0` failures and identical `next token` across all 6 tested runtime modes (`f16`, `k16v8`, `i8`, `k8v4`, `q4`+QJL, and active `KvTier::Ram`).
  - Pure `vx-prefill` (`--opt-in pf_hi`): `4K` **`14,505.5 tok/s`** (`-0.17%`), `16K` **`13,718.4 tok/s`** (`-0.27%`) — zero regression vs `v0.3.8`.

### 2.5 `Mistral 5` (`NemoChonk-Nano-95B-A7B-Preview`) Verified Pure-Stock Volta `sm_70` Benchmarks

#### Architecture & Runtime

- **Core Model & Tokenizer**:
  - `general.architecture == "mistral5"` (`40` layers: `32×` Gated Delta Product + `8×` Sparse MQA/DSA, `3`-stream Wide Residual, `512`-expert [`10` active + `1` shared] Latent MoE).
  - Tekken v15 tokenizer (`tekken-num3`), plus Mistral v15 `[THINK]` & parallel `[TOOL_CALLS]` serving.
- **Auto-Discovered `"mistral5_mtp"` Sidecar (`depth=3`)**:
  - Supports 100% strict lossless `--no-relax`, default relaxed `--relax 0.30 --relax-prose 0.10`, and per-slot `VX_ADAPTIVE_RELAX=1` mixed-wave adaptive acceptance.
- **Multi-Slot (`wb = 1..4`) 1-Graph GPU-Fused `MtpChain + Verify` & Coalesced `MtpWarmupVerIdx` CUDA Graph Warmup**:
  - Zero-VRAM mapped pinned-host `token_embd`, in-graph root scatter, and batched `B = 1..4` 24 B LL8 inter-step argmax bridge.
  - GPU Top-20 mixed relaxed/strict waves and single-graph post-commit MTP KV warmup.
- **DFlash2 Prefix-Cache `SlotSnapshot` (`snapshot_req` / `restore_req`)**:
  - Fail-safe slot invalidation & `d2_invalid` Native MTP fallback, plus `/v1/status` (`engine_detail`) fused/restore/per-chain `mtp_etau` telemetry.
- **Volta NVLink 2.0 `LL128_BF16` & Generalized Asymmetric `TP(N)-NVLink + EP(N+K)-Asym`**:
  - 128B coalesced `LL128_BF16` AllReduce on verified `4× NVLink` cliques (`LL8_BF16` on other `N`).
  - Default on `K× PCIe + N× NVLink` hybrid rigs: `5×` `4+1` (`112` aux experts) and `6×` `4+2` (`192` aux experts, `4×80 NVLink + 2×96 Aux`).
  - Keeps all 40 layers (44 Mixer+Dense sublayers) strictly on the pure `N× NVLink` clique, eliminating all Mixer/Dense PCIe AllReduces.
  - Runs the `K` PCIe GPUs as parallel Routed-MoE co-processors assigned to NVLink owners via `owner = a % N` (1:1 dedicated pairing for `K <= N`, round-robin shared owners for `K > N`).
  - Uses independent per-aux 4-slot Direct-PUSH `uint2` rings in CUDA Graphs and independent 2-slice async P2P prefill channels.
  - Supports bidirectional VRAM-aware sharding, automatic OOM/capacity fallback to standard `TP+EP` S3 offload, and opt-in legacy `1+(W-1)` PP-Hybrid via `VX_M5_PP_HYBRID=1` when `K=1`.
- **True S3 Hybrid CPU+GPU Offload & Low-Level Kernels**:
  - `60`-thread NUMA-interleaved AVX2+FMA `int8` VTQ CPU MoE with decode-once `T=5..32` multi-cell tiles overlapped 100% with GPU VRAM hits.
  - Background async LFU/LRU dynamic VRAM hot-expert cache, `100%` VRAM-resident MTP `blk.0` CUDA Graph, persistent reserved-core-pinned `S3CopyPool`, and persistent `S3CpuAsyncRunner`.
  - Descending GPU-miss scheduling, pure-H2D `copy_stream`, and topology/core-scaled `74%`/`60%` hybrid CPU/GPU prefill.
  - `R_BLK=8` register-diet GEMV/LM-head, zero-stack `HMMA.884` VTQ/DSA/GDP prefill, and automatic Linux IOMMU-aware PCIe P2P / AVX2+F16C host AllReduce.

#### Hardware, Protocol & Verification Gates

- **Pure Factory-Stock Clock Disclosure**:
  - Measured on `Tesla V100-SXM2-16GB` at **100% pure factory stock**: **`300.00 W`** TDP, **`877.5 MHz`** HBM2 (`NDIV 65`), **`<= 1,530 MHz`** SM boost, `ECC DBE = 0`, zero custom env overrides.
  - **Decode**: Best-of-3 excluding warmup (`vx bench --slots 1 --ctx 4096 --each-item --n 1 --reps 4 --max-tokens 256 --no-reuse`) across all 5 topologies (6 configs: `1× / 2× / 4× / 5× / 6×`).
    - Covers the **6 non-JSON domains** of `sparkDash` (EN: `Struct / Code / Prose`) + `sparkDash-KO` (KO: `Struct / Code / Prose`).
  - **TTFT-Separated `4K / 16K / 32K` Pure Prefill**: `vx-prefill prefill --reps 4` (`--chunk 2048` on `4×/5×/6×`, `--chunk 4096` on `1×/2×`).
    - Executes `1` internal warmup + `4` timed passes (`#0..#3`); tables conservatively report Best-of-3 over `#1..#3` (also discarding `#0`).
- **Exactness Gates (`vx gpu-kcheck`)**:
  - `--mode exact` (`graph=off`): **`PASS`** on `1× PCIe`, `2× Pure PCIe`, `4× NVLink 4.2bpw`, `5× Hybrid 5.1bpw` `EP-Aux 4+1`, and `6× Hybrid 5.1bpw` `EP-Aux 4+2`.
    - Verified on `6×` for both `p2p=2/2` and `VX_M5_P2P=0` pinned-host D2H/H2D staging copy fallback.
  - `--mode reproducible` (`graph=on`): **`PASS`** on `4× NVLink 4.2bpw`, `5× Hybrid 5.1bpw` `EP-Aux 4+1`, and `6× Hybrid 5.1bpw` `EP-Aux 4+2`.
    - Verified on `6×` for both `p2p=2/2` and `VX_M5_EP_AUX=1 VX_M5_P2P=0` / auto `VX_M5_P2P=0` mapped-host Direct-PUSH ring `ep_aux=4+2(aux_exps=192,p2p=host)`.
  - **All 3 gates**: **`bit_diffs = 0`, `max_abs_diff = 0.0`, `kl = 0.0`** (`4-tok decode vs prefill`, `65-vs-69 prefix row[64]`, `R=1 vs R=3 mixed-pos decode`).
  - `--mode default`: **`PASS`** (`argmax_dec=1049 == argmax_pf=1049`; `kl = 3.81e-5` on `1× PCIe`, `6.16e-5` on `6× EP-Aux 4+2`, `1.33e-4` on `5× EP-Aux 4+1`, `1.50e-4` on `4× NVLink`).
- **Prefill Decode Parity (`vx-prefill --decode-check 8` on `4K` `prompts[0]`)**:
  - **`PASS`** (`0` failures) with `100%` identical `next token` across all topologies (`4K=2599`, `16K=10188`, `32K=3339`):
    - **`6× Hybrid 5.1bpw` `EP-Aux 4+2`**: `KL = 8.87e-6` · **`6× Hybrid 4.2bpw` `EP-Aux 4+2`**: `KL = 4.30e-6`
    - **`5× Hybrid 5.1bpw` `EP-Aux 4+1`**: `KL = 1.42e-5` · **`4× NVLink 4.2bpw`**: `KL = 1.23e-5`
    - **`2× Pure PCIe 4.2bpw` S3**: `KL = 8.39e-6` · **`1× PCIe 4.2bpw` S3**: `KL = 5.10e-6`
- **Bit-Exact Lossless Fused MTP & Multi-Slot Invariance**:
  - **Single-stream `256/256`**: `VX_M5_FUSED_MTP=1` vs `VX_M5_FUSED_MTP=0` (`--mode reproducible`, `n_diffs = 0`) on all-VRAM `4× NVLink 4.2bpw`, `5× Hybrid 5.1bpw`, and `6× Hybrid 5.1bpw`.
  - **`C=4` Multi-Slot Batch-Invariance & Fused-vs-Unfused Parity** (`4× NVLink 4.2bpw` and `6× Hybrid 5.1bpw`):
    - Command: `vx bench --slots 4 --n 4 --mode reproducible --draft 3 --check-invariance --max-tokens 64`.
    - **`0` invariance mismatches** (`same as alone 4/4`), **`0` fused-vs-unfused token diffs**, `windows = 30 == 30`, with `+11.14 tok/s` (`+3.5%`) fused lift on `4×`.
  - **Greedy Match vs `--draft 0`**: `128/128` (`4× 4.2bpw`) and `64/64` (`1×`/`2× 4.2bpw` S3) literal greedy token-ID match.

```bash
# Verify 256/256 bit-exact fused vs unfused MTP parity
# Explicit all-VRAM --stages "$GPUS": 2,3,4,5 (4x 4.2bpw), 0,2,3,4,5 (5x 5.1bpw), or 0,1,2,3,4,5 (6x 5.1bpw)
for F in 1 0; do
  [ "$F" = 1 ] && EXP=on || EXP=off
  VX_M5_FUSED_MTP=$F ./build-volta/vx run "$MODEL" \
    --stages "$GPUS" --mode reproducible --prompts "$PROMPT" \
    --gen 256 --tokens-out "/tmp/m5_f${F}" > "/tmp/m5_f${F}.log" || exit 1
  grep -Fq "graph=on" "/tmp/m5_f${F}.log" \
    && grep -Fq "mtp=depth=3(fused=${EXP})" "/tmp/m5_f${F}.log" || exit 1
done
diff -u /tmp/m5_f1.0.tok /tmp/m5_f0.0.tok
```

- **Live `vx serve` HTTP Verification (`4× V100 NVLink 4.2bpw + MTP`)**:
  - `5/5` PASS: `/v1/models`, EN `[THINK]` reasoning split, KO UTF-8, parallel `[TOOL_CALLS]` 2-call extraction, and JSON Schema grammar-guided output.
  - `C=4` concurrent chat + prefix-cache reuse `/v1/status` (`VX_M5_FUSED_MTP=1 VX_ADAPTIVE_RELAX=1`):
    - `engine_detail` reports `fused_verify_calls = 33`, `fused_verify_chains = 76`, `fused_fallbacks = 0`, exact per-chain `mtp_etau = 3.158`.

#### A. Canonical `1× / 2× / 4×` (`4.2bpw`) & `5× / 6× Hybrid` (`5.1bpw` / `4.2bpw`) Summary — Pure Factory Stock (`300 W` / `877.5 MHz`, Non-JSON)

| Topology (`VTQ 1.0` Tier) | Residency & Collectives | **RAW `T=0.0`** (`Struct / Code`) | **100% Lossless MTP `T=0.0`** (`Peak · Code · E[τ]`) | **100% Lossless MTP `T=0.7`** (`Peak · Code · E[τ]`) | **Default Relaxed `T=0.0`** (`Peak · Code · E[τ]`) | **Pure `vx-prefill` `4K / 16K / 32K`** (`tok/s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`1× V100-16GB` PCIe** (`4.2bpw`) | `S3` Offload (`21.1–23.2%` VRAM + AVX2 `i8` + LFU/LRU + MTP Graph) | `74.81` / `63.31` | **`101.85`** (`Code 78.15`, `E[τ] 2.91`) | **`98.12`** (`Code 66.77`, `E[τ] 3.31`) | **`117.27`** (`Code 90.29`, `E[τ] 3.53`) | **`1,639.4` / `1,542.2` / `1,449.9`** |
| **`2× V100-16GB` Pure PCIe** (`4.2bpw`) | `TP-EP-2` `S3` (`52.4–55.8%` VRAM + AVX2 `i8` + LFU/LRU + `LL8_BF16`) | `105.93` / `94.92` | **`163.86`** (`Code 144.57`, `E[τ] 2.97`) | **`134.64`** (`Code 119.96`, `E[τ] 3.11`) | **`164.23`** (`Code 155.65`, `E[τ] 3.42`) | **`2,181.7` / `1,969.3` / `1,847.2`** |
| **`4× V100-16GB` NVLink 2.0** (`4.2bpw`) | `TP-EP-4` (`100%` VRAM, `LL128_BF16`, 1-Graph MTP `d=3..6`) | `161.67` / `161.11` | **`417.94`** (`KO Code 259.91` · `EN 237.37`, `E[τ] 5.88`) | **`382.25`** (`Code 238.52`, `E[τ] 5.75`) | **`305.79`** (`Code 278.74`, `E[τ] 3.49`) | **`6,464.4` / `6,425.0` / `6,303.1`** *(c4096: `7,313.7` / `6,615.8` / `6,837.0`)* |
| **`5× V100-16GB` Hybrid** (`5.1bpw`, `1×PCIe+4×NVLink`) | `TP4-NVLink + EP5-Asym` (`100%` VRAM, `LL128_BF16` + 1× Direct-PUSH Aux `112E`) | `152.99` / `152.46` | **`260.94`** (`Code 256.39`, `E[τ] 2.98`) | **`223.02`** (`Code 211.83`, `E[τ] 3.01`) | **`312.96`** (`Code 282.91`, `E[τ] 3.66`) | **`5,031.1` / `4,679.3` / `4,464.4`** |
| **`6× V100-16GB` Hybrid** (`5.1bpw`, `2×PCIe+4×NVLink`) | `TP4-NVLink + EP6-Asym` (`100%` VRAM, `LL128_BF16` + 2× Direct-PUSH Aux `192E`) | `144.36` / `143.61` | **`267.79`** (`Code 247.55`, `E[τ] 3.04`) | **`216.04`** (`Code 188.34`, `E[τ] 3.02`) | **`302.80`** (`Code 281.01`, `E[τ] 3.64`) | **`5,200.1` / `4,794.9` / `4,567.1`** |
| **`6× V100-16GB` Hybrid** (`4.2bpw`, `2×PCIe+4×NVLink`) | `TP4-NVLink + EP6-Asym` (`100%` VRAM, `LL128_BF16` + 2× Direct-PUSH Aux `192E`) | — | **`428.74`** (`KO Code 264.31` · `EN 256.44`, `E[τ] 5.84`) | **`378.70`** (`Code 245.38`, `E[τ] 5.46`) | **`301.44`** (`Code 278.97`, `E[τ] 3.48`) | **`5,850.7` / `5,505.6` / `5,315.9`** *(c4096: `5,950.9` / `5,653.9` / `5,331.0`)* |

##### Multi-Slot & A/B Highlights

- **`EP-Aux 4+2` vs Legacy `TP-EP-6` (`6× V100-16GB` `5.1bpw`)**:
  - Lifts `4K` pure prefill **`1.97×` (`+96.5%`)** over legacy `6× TP-EP-6` (`VX_M5_EP_AUX=0`: `2,646.4 tok/s`, Relaxed `EN Code 258.66 tok/s`).
  - Beats both `5× 5.1bpw` and `4× NVLink 4.2bpw` across all `4K / 16K / 32K` lengths, and frees **`+2.34 GB`** per NVLink GPU (`80` vs `100` experts) for long-context KV cache.
- **Multi-Slot (`wb = 1..4`) 1-Graph Fused `MtpChain+Verify` + Coalesced `MtpWarmupVerIdx` Warmup**:
  - Protocol: `--slots 4 --ctx 4096 --reps 3 --max-tokens 128 --no-reuse`, pure factory stock `300 W / 877.5 MHz`.
  - **`6× Hybrid 5.1bpw`**:
    - `C=2` Lossless (`code_c16`): **`329.08 steady / 334.96 overlap-dec`** (`+9.24` vs unfused `325.72`).
    - `C=4` Lossless (`code_c16`): **`410.64 steady / 393.47 overlap-dec tok/s`** (`+12.74` overlap-dec vs unfused `380.73`, `tok/win=9.31`, `103 ms` min TTFT).
    - `C=4` `VX_ADAPTIVE_RELAX=1` (`code_c16`): **`449.78 steady / 451.72 overlap-dec tok/s`** (`112.45 tok/s/req`, `tok/win=11.51`).
    - `C=4` `VX_ADAPTIVE_RELAX=1` (`prose_c16`): **`439.99 steady / 450.30 overlap-dec tok/s`** (`+39.0%` vs lossless `323.96`, `tok/win=11.13`).
  - **`4× NVLink 4.2bpw`**:
    - `C=2` Lossless (`code_c16`): **`313.22 / 316.75`** · `C=4` Lossless (`code_c16`): **`396.91 / 388.88`**.
    - `C=4` `VX_ADAPTIVE_RELAX=1`: **`432.99 / 431.77 tok/s`** (`code_c16`, `tok/win=11.38`) and **`445.20 / 445.21 tok/s`** (`+37.5%` vs lossless `323.89`, `tok/win=11.64`) on `prose_c16`.
- **Silicon-Floor Multi-Slot (`--slots 16`, `C = 1..16`) 1-Graph Fused Batching (`Nano-95B 4.2bpw`, 100% Lossless `T=0.0`, `--no-relax --no-reuse`, `--reps 4` Best-of-3, `100.0%` All-VRAM + `graph=on` + `fused=on`)**:
  - Flat-row 32-slot verify pool (`-176 MB/GPU` at `--slots 16`), multi-tile `Q8S HMMA` (`N_TILES ∈ {1,2,4}` up to `R=32`), and HMMA LM-head keep all 16 concurrent slots inside a **single 32-row fused CUDA Graph**:

| Topology (`Nano-95B 4.2bpw`, Lossless `T=0.0`) | Domain | `C=1` (`steady`) | `C=4` (`steady / overlap-dec`) | `C=8` (`steady / overlap-dec`) | `C=16` (`steady / overlap-dec`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`4× V100-16GB` NVLink 2.0** | `structured_c16` | **`417.19`** | **`805.45` / `873.91`** | **`888.01` / `987.47`** | **`1,162.05` / `1,353.09`** |
| **`4× V100-16GB` NVLink 2.0** | `code_c16` | **`215.37`** | **`440.39` / `455.00`** | **`681.08` / `737.53`** | **`882.06` / `996.91`** |
| **`4× V100-16GB` NVLink 2.0** | `prose_c16` | **`199.03`** | **`513.34` / `520.80`** | **`761.54` / `795.43`** | **`1,026.96` / `1,125.91`** |
| **`6× V100-16GB` Hybrid `4+2`** | `structured_c16` | **`420.31`** | **`802.89` / `876.55`** | **`873.43` / `978.45`** | **`1,148.60` / `1,350.41`** |
| **`6× V100-16GB` Hybrid `4+2`** | `code_c16` | **`216.19`** | **`468.94` / `485.01`** | **`710.50` / `759.89`** | **`922.90` / `1,033.20`** |
| **`6× V100-16GB` Hybrid `4+2`** | `prose_c16` | **`201.28`** | **`518.80` / `511.46`** | **`767.23` / `811.00`** | **`1,024.14` / `1,139.01`** |

- **Back-to-Back `5×` vs `6×` A/B (Same Host State)**:
  - `6×` RAW (`144.85 tok/s`) matched `5×` (`145.09 tok/s`, `-0.17%`), while `6×` per-round MTP verify latency (`11.76 ms/round`) was faster than `5×` (`11.82 ms/round`).

#### B. Full 6-Domain Bilingual Breakdown (`sparkDash` EN + `sparkDash-KO`, Non-JSON, `peak tok/s (E[τ])`, Pure Stock `300 W` / `877.5 MHz`)

**1) `1× V100-16GB PCIe` (`4.2bpw`, S3 Offload `21.1–23.2%` VRAM + `60t` AVX2 `int8` CPU MoE + LFU/LRU Cache + 100% VRAM MTP Graph):**

| Mode | EN Struct | EN Code | EN Prose | KO Struct | KO Code | KO Prose |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **RAW (`--draft 0`, `T=0.0`)** | `74.81` | `63.31` | `61.04` | `65.82` | `62.76` | `62.71` |
| **100% Lossless MTP `d=3` (`T=0.0`, `--no-relax`)** | **`101.85`** (`2.91`) | **`78.15`** (`2.84`) | **`54.78`** (`2.01`) | **`86.61`** (`2.85`) | **`67.94`** (`2.46`) | **`60.12`** (`2.19`) |
| **100% Lossless MTP `d=3` (`T=0.7`, `top_k=40`, `top_p=0.95`)** | **`98.12`** (`3.31`) | **`66.77`** (`2.82`) | **`48.75`** (`2.12`) | **`74.00`** (`2.70`) | **`63.14`** (`2.71`) | **`49.44`** (`2.08`) |
| **Default Relaxed MTP `d=3` (`T=0.0`, `--relax 0.30 --relax-prose 0.10`)** | **`117.27`** (`3.53`) | **`90.29`** (`3.36`) | **`70.06`** (`2.67`) | **`102.63`** (`3.42`) | **`83.04`** (`3.05`) | **`77.00`** (`2.72`) |

**2) `2× V100-16GB Pure PCIe [0,1]` (`4.2bpw`, `TP-EP-2` S3 Offload `52.4–55.8%` VRAM + `60t` AVX2 `int8` CPU MoE + LFU/LRU Cache + `LL8_BF16`):**

| Mode | EN Struct | EN Code | EN Prose | KO Struct | KO Code | KO Prose |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **RAW (`--draft 0`, `T=0.0`)** | `105.93` | `94.92` | `90.69` | `94.92` | `95.68` | `91.10` |
| **100% Lossless MTP `d=3` (`T=0.0`, `--no-relax`)** | **`163.86`** (`2.97`) | **`144.57`** (`3.08`) | **`94.40`** (`2.05`) | **`145.55`** (`2.82`) | **`138.69`** (`2.82`) | **`102.50`** (`2.13`) |
| **100% Lossless MTP `d=3` (`T=0.7`, `top_k=40`, `top_p=0.95`)** | **`134.64`** (`3.11`) | **`119.96`** (`2.84`) | **`89.75`** (`2.10`) | **`111.50`** (`2.60`) | **`114.61`** (`2.66`) | **`88.44`** (`2.14`) |
| **Default Relaxed MTP `d=3` (`T=0.0`, `--relax 0.30 --relax-prose 0.10`)** | **`162.51`** (`3.27`) | **`155.65`** (`3.36`) | **`125.43`** (`2.75`) | **`164.23`** (`3.42`) | **`138.22`** (`2.98`) | **`123.83`** (`2.71`) |

**3) `4× V100-16GB NVLink 2.0 [2,3,4,5]` (`4.2bpw`, `100%` All-VRAM `48.17 GB`, `LL128_BF16` + 1-Graph Fused Adaptive MTP `d=3..6`, Silicon-Floor Wave 1–3B):**

| Mode | EN Struct | EN Code | EN Prose | KO Struct | KO Code | KO Prose |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **RAW (`--draft 0`, `T=0.0`)** | `161.67` | `161.11` | `161.65` | — | — | — |
| **100% Lossless MTP `d=3..6` (`T=0.0`, `--no-relax`)** | **`417.94`** (`5.88`) | **`237.37`** (`2.55`) | **`178.77`** (`1.96`) | **`403.94`** (`5.71`) | **`259.91`** (`2.81`) | **`189.99`** (`2.09`) |
| **100% Lossless MTP `d=3..6` (`T=0.7`, `--no-relax`)** | **`382.25`** (`5.75`) | **`238.52`** (`2.84`) | **`181.65`** (`2.08`) | **`378.42`** (`5.24`) | **`232.30`** (`2.90`) | **`162.17`** (`1.91`) |
| **Historical Relaxed MTP `d=3` (`T=0.0`, `--relax 0.30 --relax-prose 0.10`)** | **`305.79`** (`3.49`) | **`278.74`** (`3.36`) | **`231.99`** (`2.70`) | **`288.25`** (`3.33`) | **`266.30`** (`3.06`) | **`235.76`** (`2.69`) |

**4) `5× V100-16GB Hybrid [0,2,3,4,5]` (`5.1bpw`, `100%` All-VRAM `59.84 GB`, Asymmetric `TP4-NVLink + EP5-Asym` [`ep_aux=4+1`, `112` PCIe aux experts] + `LL128_BF16` + 1-Graph Fused MTP):**

| Mode | EN Struct | EN Code | EN Prose | KO Struct | KO Code | KO Prose |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **RAW (`--draft 0`, `T=0.0`)** | `152.99` | `152.46` | `152.97` | `152.79` | `151.71` | `152.27` |
| **100% Lossless MTP `d=3` (`T=0.0`, `--no-relax`)** | **`260.94`** (`2.98`) | **`256.39`** (`2.99`) | **`174.02`** (`2.08`) | **`239.54`** (`2.76`) | **`243.92`** (`2.95`) | **`196.40`** (`2.24`) |
| **100% Lossless MTP `d=3` (`T=0.7`, `top_k=40`, `top_p=0.95`)** | **`223.02`** (`3.01`) | **`211.83`** (`2.64`) | **`154.76`** (`2.14`) | **`205.38`** (`2.70`) | **`211.49`** (`2.87`) | **`157.31`** (`2.13`) |
| **Default Relaxed MTP `d=3` (`T=0.0`, `--relax 0.30 --relax-prose 0.10`)** | **`312.96`** (`3.66`) | **`282.91`** (`3.40`) | **`242.09`** (`2.79`) | **`290.88`** (`3.43`) | **`263.73`** (`3.07`) | **`241.86`** (`2.83`) |

**5) `6× V100-16GB Hybrid [0,1,2,3,4,5]` (`5.1bpw`, `100%` All-VRAM `59.84 GB`, `TP4-NVLink + EP6-Asym` [`ep_aux=4+2`, `192` aux = `4×80 NVLink + 2×96 Aux`] + `LL128_BF16` + Fused MTP):**

| Mode | EN Struct | EN Code | EN Prose | KO Struct | KO Code | KO Prose |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **RAW (`--draft 0`, `T=0.0`)** | `144.36` | `143.61` | `144.24` | `144.08` | `143.05` | `143.82` |
| **100% Lossless MTP `d=3` (`T=0.0`, `--no-relax`)** | **`267.79`** (`3.04`) | **`247.55`** (`2.92`) | **`174.33`** (`2.04`) | **`237.69`** (`2.79`) | **`250.13`** (`2.97`) | **`194.66`** (`2.10`) |
| **100% Lossless MTP `d=3` (`T=0.7`, `top_k=40`, `top_p=0.95`)** | **`216.04`** (`3.02`) | **`188.34`** (`2.49`) | **`152.19`** (`2.09`) | **`210.83`** (`2.84`) | **`209.56`** (`2.84`) | **`158.64`** (`2.15`) |
| **Default Relaxed MTP `d=3` (`T=0.0`, `--relax 0.30 --relax-prose 0.10`)** | **`302.80`** (`3.64`) | **`281.01`** (`3.40`) | **`230.51`** (`2.80`) | **`290.73`** (`3.42`) | **`261.90`** (`2.98`) | **`232.44`** (`2.74`) |

**6) `6× V100-16GB Hybrid [0,1,2,3,4,5]` (`4.2bpw`, `100%` All-VRAM `48.17 GB`, Asymmetric `TP4-NVLink + EP6-Asym` [`ep_aux=4+2`, `192` PCIe aux experts] + `LL128_BF16` + 1-Graph Fused Adaptive MTP `d=3..6`, Silicon-Floor Wave 1–3B):**

| Mode | EN Struct | EN Code | EN Prose | KO Struct | KO Code | KO Prose |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **100% Lossless MTP `d=3..6` (`T=0.0`, `--no-relax --no-think`)** | **`428.74`** (`5.84`) | **`256.44`** (`2.84`) | **`183.90`** (`1.99`) | **`413.86`** (`5.71`) | **`264.31`** (`3.01`) | **`195.83`** (`2.11`) |
| **100% Lossless MTP `d=3..6` (`T=0.7`, `--no-relax --no-think`)** | **`378.70`** (`5.46`) | **`245.38`** (`2.91`) | **`168.80`** (`2.00`) | **`357.80`** (`5.13`) | **`247.89`** (`2.97`) | **`169.96`** (`1.98`) |
| **Historical Relaxed MTP `d=3` (`T=0.0`, `--relax 0.30 --relax-prose 0.10`)** | **`301.44`** (`3.48`) | **`278.97`** (`3.36`) | **`234.69`** (`2.72`) | **`288.60`** (`3.43`) | **`270.67`** (`3.06`) | **`232.04`** (`2.69`) |

```bash
# Reproduce Mistral 5 (4x V100 NVLink 4.2bpw: exact kernel check, lossless/default decode, and pure prefill)
M5_MODEL=/path/to/VX-NemoChonk-Nano-95B-VTQ-4.2bpw-00001-of-00003.gguf

./build-volta/vx gpu-kcheck "$M5_MODEL" --stages 2,3,4,5 --mode exact

# Lossless T=0.0 (use `--relax 0.30 --relax-prose 0.10` for Default Relaxed,
# or add `--temperature 0.7 --top-k 40 --top-p 0.95`)
./build-volta/vx bench "$M5_MODEL" \
  --stages 2,3,4,5 --slots 1 --ctx 4096 --each-item \
  --no-relax --no-reuse --n 1 --reps 4 --max-tokens 256 --temperature 0.0 \
  --set benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json

# Pure prefill: .tok files are plain whitespace-separated Tekken v15 token IDs (4096 / 16384 / 32768 tokens).
# `--reps 4` runs 1 internal warmup + 4 timed passes (#0..#3; table reports Best-of-3 over #1..#3);
# `--decode-check 8` checks prompts[0], so pass each length individually when verifying 16K/32K decode parity:
for p in p4k.tok p16k.tok p32k.tok; do
  ./build-volta/vx-prefill prefill "$M5_MODEL" \
    --stages 2,3,4,5 --prompts "$p" --max-context 33792 --chunk 2048 --reps 4 --decode-check 8
done
```

#### C. `NemoChonk-Flash-422B-A24B-Preview` (`VTQ_NM` + `NM_QP`, 2-Server `9× V100` `4+2+3R` `100.0%` All-VRAM, Silicon-Floor Wave 3B)

- **Configuration & Stock Disclosure**:
  - `VX-NemoChonk-Flash-422B-VTQ-NM-mixed-160g` (`w_dn=vtq-nm`, `100.0%` 2-server All-VRAM `132.90 GB`, `0%` CPU offload), primary `6× V100-SXM2-16GB` (`4× NVLink 2.0 + 2× PCIe Aux`) + remote `3× V100` (`2× 16 GB + 1× 32 GB`, `p2p=off(iommu-strict)`, `40GbE/RoCEv2 RDMA`).
  - Pure factory stock (`300 W` SXM2 / `250 W` PCIe, `877.5 MHz` HBM2, `<= 1,530 MHz` SM, `ECC DBE = 0`), zero env overrides, `vx bench --mode default --no-relax --no-think --no-reuse --reps 4` (`256t` `C=1` Best-of-3 excl. warmup; `128t` `C=1/4/8` multi-slot).
- **Pure Prefill (`vx-prefill --chunk 2048 --reps 4`, Best-of-3 over `#1..#3`)**:
  - **`4K`**: **`2,615.5 tok/s`** (`+18.9%` vs Wave 6C-2.3 `2,200.1`, `next=2599` `4/4` exact; `4K --decode-check 8` **PASS**, `argmax=2599`, `KL = 4.978e-05`, `0` failures)
  - **`16K`**: **`2,590.1 tok/s`** (`+22.8%` vs `2,109.5`, `next=10188` `4/4` exact)
  - **`32K`**: **`2,525.3 tok/s`** (**`+26.1%`** vs `2,002.4`, `next=3339` `4/4` exact)

| Mode (`9× V100`, `100%` All-VRAM, Lossless) | Avg (`tok/s`) | EN Struct | EN Code | EN Prose | EN JSON Free | EN JSON Guided | KO Struct | KO Code | KO Prose | KO JSON Free | KO JSON Guided |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`T = 0.0` (`10` domains)** | **`147.69`** | **`220.39`** (`6.48`) | **`122.19`** (`2.71`) | **`91.36`** (`2.06`) | **`115.65`** (`2.59`) | **`170.67`** (`3.94`) | **`180.87`** (`4.64`) | **`150.16`** (`3.64`) | **`110.59`** (`2.28`) | **`118.33`** (`2.74`) | **`196.71`** (`4.47`) |
| **`T = 0.7` (`10` domains)** | **`138.29`** | **`213.22`** (`6.54`) | **`119.47`** (`2.85`) | **`101.21`** (`2.24`) | **`124.63`** (`3.02`) | **`166.76`** (`3.68`) | **`152.05`** (`3.79`) | **`123.22`** (`3.00`) | **`105.82`** (`2.41`) | **`111.40`** (`2.58`) | **`165.09`** (`3.96`) |

- **Multi-Slot Lossless Batching (`--slots 8 --ctx 4096 --reps 4 --max-tokens 128 --no-relax --no-think --no-reuse`, `T=0.0`, `100%` 2-Server All-VRAM)**:

| `Flash-422B` Domain (`9× V100` `4+2+3R`) | `C=1` (`steady`) | `C=4` (`steady / overlap-dec`) | `C=8` (`steady / overlap-dec`) |
| :--- | ---: | ---: | ---: |
| `structured_c16` | **`213.48`** | **`233.38` / `233.80`** | **`298.28` / `318.97`** |
| `code_c16` | **`109.85`** | **`178.88` / `177.22`** | **`245.90` / `262.57`** |
| `prose_c16` | **`94.12`** | **`205.66` / `196.20`** | **`285.03` / `294.83`** |

#### D. `NemoChonk-Flash-422B-A24B-Preview` — 2-Node `9× V100` Multi-Stage Hybrid `TP × PP` + Native `mistral5_mtp` over `40GbE/RoCEv2` (`--pp-peer`, `100.0%` All-VRAM)

- **Configuration & Stock Disclosure**:
  - `VX-NemoChonk-Flash-422B-VTQ-NM-mixed-160g` (`52` layers: `40 GDP + 12 MQA/DSA`, `36 MoE + 4 Dense + 12 None`, `144.40 GB`) + `VX-NemoChonk-Flash-422B-MTP-VTQ-mixed-160g.gguf` (`5.05 GB`), primary `6× V100-SXM2-16GB` + remote `3× V100` (`2× 16 GB + 1× 32 GB`, `strict_iommu=1`) over `40GbE/RoCEv2 RDMA`.
  - Pure factory stock (`300 W` SXM2 / `250 W` PCIe, `877.5 MHz` HBM2, `<= 1,530 MHz` SM, `ECC DBE = 0`), **zero env overrides**, strict lossless `--no-relax --no-think --no-reuse` (Best-of-3 excl. warmup).
  - **Topology-Adaptive Pipeline Direction (`Remote-Head → Local-NV4-Tail`, default `VX_M5_PP_REMOTE_HEAD=auto`)**: Exact DP solver automatically selects `[S0(N1:TP2host, L0-15) → S1(N1:TP1-32G, L16-25) || S2(N0:TP2p2p, L26-34) → S3(N0:TP4nv, L35-51)]` (`100.0%` All-VRAM on all 9 GPUs, `graph=pp-stage+mtp` on all 4 stages, `q4h=1` private Q4S drafter `lm_head`, 1-Graph fused local MTP `d=3..6` on `NVLink4`, zero-RTT piggybacked commit).
  - **Lossless Parity Gates**: Default `T=0.0` `EN Struct` **`256/256` bit-exact** vs `--draft 0` (`54.21 → 137.90 tok/s`, **`2.54×`**); `--mode exact` `EN Code` **`64/64` bit-exact** vs `--draft 0`; 1-node `Nano-95B` Pure `PP-4` (`--mode exact`) & Hybrid `6× [TP2→NV4]` **`128/128` bit-exact** (`code 207.79` / `struct 230.07` `T=0.0`, `code 257.08` `T=0.7`).
- **Pure Prefill (`vx-prefill prefill --pp-peer 10.254.42.2:19810 --stages 0,1,2,3,4,5 --ctx 32768 --slots 2 --bench 3 --decode-check 8`, Best-of-3, `100.0%` All-VRAM)**:
  - **Default `Remote-Head` (`auto`, `L0-14/L15-24 || L25-33/L34-51`)**: **`4K` `2,627.1`** / **`16K` `3,252.0`** / **`32K` `3,315.8 tok/s`** (`+31.3%` vs `RemoteAux 2,525.3`, `--decode-check 8` **PASS**, `argmax_pf=2599 == argmax_dec=2599`, `KL = 2.868e-04`, `0` failures).
  - **Opt-In `Local-Head` (`VX_M5_PP_REMOTE_HEAD=0`, `L0-13/L14-33 || L34-43/L44-51`)**: **`4K` `2,872.1`** (`+9.8%`) / **`16K` `3,768.9`** (**`+45.5%`**) / **`32K` `3,892.7 tok/s`** (**`+54.1%`** vs `RemoteAux 2,525.3`; `cuts=14,34,43` `3,895.4 tok/s`, `--decode-check 8` **PASS**, `KL = 5.491e-05`, `0` failures).
- **10-Domain Bilingual Lossless Decode (`--slots 2 --ctx 4096 --reps 4 --max-tokens 256 --no-relax --no-think --no-reuse`, `100.0%` All-VRAM, Zero Env Overrides, `peak tok/s (E[τ])`)**:

| Mode (`9× V100` `2-Node PP + MTP`, `100%` All-VRAM) | Avg (`tok/s` · `E[τ]`) | EN Struct | EN Code | EN Prose | EN JSON Free | EN JSON Guided | KO Struct | KO Code | KO Prose | KO JSON Free | KO JSON Guided |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RAW (`--draft 0`, `T = 0.0`, `L0-14/15-24/25-33/34-51`)** | — (`1.00`) | `54.21` | `53.92` | — | — | — | — | — | — | — | — |
| **Lossless MTP `d=3..6` (`T = 0.0`, `10` domains)** | **`88.79`** (`3.52`) | **`137.90`** (`6.51`) | **`73.88`** (`2.87`) | **`61.47`** (`2.19`) | **`70.13`** (`2.66`) | **`98.59`** (`4.04`) | **`105.70`** (`4.44`) | **`90.06`** (`3.21`) | **`62.76`** (`2.36`) | **`72.49`** (`2.66`) | **`114.92`** (`4.24`) |
| **Lossless MTP `d=3..6` (`T = 0.7`, `10` domains)** | **`88.45`** (`3.53`) | **`136.03`** (`6.51`) | **`75.73`** (`2.90`) | **`65.84`** (`2.42`) | **`70.31`** (`2.62`) | **`95.15`** (`3.98`) | **`104.51`** (`4.22`) | **`98.29`** (`3.48`) | **`57.86`** (`2.21`) | **`76.93`** (`2.84`) | **`103.81`** (`4.17`) |

- **Multi-Slot Lossless PP + MTP Batching (`--slots 8 --ctx 4096 --reps 4 --max-tokens 128 --no-relax --no-think --no-reuse`, `T=0.0`, `100.0%` All-VRAM, `graph=pp-stage+mtp`)**:

| `Flash-422B` Domain (`9× V100` `2-Node PP + MTP`) | `C=1` (`steady`, `min TTFT`) | `C=4` (`steady / overlap-dec`, `tok/win`) | `C=8` (`steady / overlap-dec`, `tok/win`) |
| :--- | ---: | ---: | ---: |
| `structured_c16` | **`132.50`** (`177 ms`) | **`161.09` / `164.20`** (`11.73`) | **`196.26` / `214.09`** (`14.56`) |
| `code_c16` | **`60.57`** (`211 ms`) | **`105.92` / `116.59`** (`8.44`) | **`141.58` / `160.92`** (`11.64`) |
| `prose_c16` | **`45.47`** (`179 ms`) | **`120.91` / `110.17`** (`8.35`) | **`156.40` / `163.96`** (`13.30`) |

- *Topology Selection Rule*: Use **`4+2+3R RemoteAux` (`--remote-aux`)** for peak interactive decode (`147.69 avg / 220.39 peak tok/s` `C=1`, `298–319 tok/s` `C=8`); use **`2-Node RoCEv2 PP + MTP` (`--pp-peer`)** for long-context prefill-heavy workloads (`3,315.8 tok/s` auto `Remote-Head` or `3,892.7 tok/s` with `VX_M5_PP_REMOTE_HEAD=0` at `32K`) while retaining lossless MTP decode (`88.79 avg / 137.90 peak tok/s` `C=1`, `196–214 tok/s` `C=8`).

```bash
# Reproduce Flash-422B 2-Node RoCEv2 PP (9x V100, 100% All-VRAM, zero env overrides)
# 1. Start tail PP worker on remote node (3 GPUs on 40GbE/RoCEv2):
./build-volta/vx m5-pp-worker /path/to/VX-NemoChonk-Flash-422B-VTQ-mixed-160g-00001-of-00008.gguf \
  --listen 10.254.42.2:19810 --gpus 0,1,2

# 2. Run TTFT-separated pure prefill + exactness gate on primary node (6 GPUs):
./build-volta/vx-prefill prefill /path/to/VX-NemoChonk-Flash-422B-VTQ-mixed-160g-00001-of-00008.gguf \
  --pp-peer 10.254.42.2:19810 --stages 0,1,2,3,4,5 --ctx 32768 --slots 2 \
  --prompts p4k.tok,p16k.tok,p32k.tok --bench 3 --decode-check 8
```

### 2.6 `DeepSeek-V4.1-Flash` (`1214`, Multi-Tier `VTQ-Opt265`, Active `3.156 bpw`) Verified Pure-Stock Volta `sm_70` Benchmarks

- **Architecture & Topology**:
  - `general.architecture == "deepseek_v41"` (`40` layers, `384`-expert routed MoE [`8` active + `1` shared], CSA2 compressed sparse attention, `Engram` pinned RAM sidecar on `L01`/`L14`).
  - Uses `DSpark-3L` + `TreeSpark` lossless speculative decoding and `S3-FIFO` dynamic expert cache.
  - Runs across `NVLink 2.0 TP+EP-4` (`4× V100-SXM2-16GB`) + `Local PCIe EP-Aux` (`2× V100-SXM2-16GB`).
  - Optional `40GbE/RoCEv2 RDMA RemoteAux` (`3× V100` on `epyc2`: `2× V100-SXM2-16GB + 1× V100-PCIE-32GB`, `vx ds41-aux-worker`).
- **Wave G.2 Super-Chunk Prefill & Cold CPU Execution**:
  - `M=2048` super-chunk prefill (`VXDS_PF_SUPER_CHUNK=2048` default), warm-VRAM gating, background `EngramPrefetchPool`, and parallel per-rank `LocalAux` P2P overlap.
  - Calibrated cost-equilibrium `dyn_cpu_nt` and MT in-place AVX2 `RemoteAux` accumulation.
  - RAM-aware auto `Vtq2Fast40`/`Vtq3Fast` and single-dispatch mixed-tier VTQ (`VTQ_T2+VTQ_T3`) CPU cold execution.
- **Measurement Protocol**:
  - Pure factory stock (`300 W` V100-SXM2 / `250 W` V100-PCIe, `877.5 MHz` HBM2, `<= 1,530 MHz` SM, `ECC DBE = 0`).
  - Decode: `--mode lossless --no-think --no-reuse`, `max_tokens = 256`, **10-domain bilingual `sparkDash` + `sparkDash-KO`**, warmup `#0` discarded + **Best-of-3** (`peak tok/s (E[τ])`).
  - Pure prefill: `vx-prefill prefill --mode lossless --bench 3` (`4K / 16K / 32K`), **100% exact `next` token parity** (`11490 / 40790 / 31783`) across `9×`/`6×` and vs `VXDS_PF_SUPER_CHUNK=0`.

#### A. 100% Strict Lossless (`--mode lossless --no-think --no-reuse`) — Full 10-Domain Bilingual `T = 0.0` & `T = 0.7` (`peak tok/s (E[τ])`)

| Topology (`VX-DeepSeek-V4.1-Flash-1214-VTQ-Opt265`) | Temp & 10-Dom Avg | EN Struct | EN Code | EN Prose | EN JSON Free | EN JSON Guided | KO Struct | KO Code | KO Prose | KO JSON Free | KO JSON Guided |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`9× V100` (`4+2+3R` RoCEv2 RDMA)**<br>*`72.4%` VRAM (`97.2%` hits)* | **`T = 0.0`** (**`143.83`**) | **`170.35`** (`6.56`) | **`173.41`** (`7.11`) | **`97.33`** (`3.71`) | **`131.29`** (`5.45`) | **`140.61`** (`5.82`) | **`170.12`** (`6.56`) | **`162.08`** (`6.56`) | **`82.27`** (`3.24`) | **`158.42`** (`6.74`) | **`152.45`** (`6.74`) |
| **`9× V100` (`4+2+3R` RoCEv2 RDMA)**<br>*`72.4%` VRAM (`97.2%` hits)* | **`T = 0.7`** (**`140.41`**) | **`168.95`** (`6.56`) | **`163.42`** (`6.92`) | **`82.72`** (`3.32`) | **`136.76`** (`5.95`) | **`141.78`** (`6.10`) | **`168.50`** (`6.56`) | **`161.23`** (`6.56`) | **`87.61`** (`3.51`) | **`131.24`** (`5.69`) | **`161.86`** (`7.11`) |
| **`9× V100` (`2-Node RoCEv2 PP`, Wave 6C.2)**<br>*`100.0%` All-VRAM (`15,360/15,360`, `0%` CPU)* | **`T = 0.0`** (**`123.83`**) | **`135.75`** | **`138.73`** | **`78.57`** | **`122.80`** | **`122.31`** | **`139.25`** | **`135.53`** | **`82.33`** | **`143.61`** | **`139.41`** |
| **`9× V100` (`2-Node RoCEv2 PP`, Wave 6C.2)**<br>*`100.0%` All-VRAM (`15,360/15,360`, `0%` CPU)* | **`T = 0.7`** (**`105.41`**, `7`-dom) | **`115.54`** | **`122.99`** | **`76.66`** | **`108.90`** | **`116.71`** | — | **`122.28`** | **`74.82`** | — | — |
| **`6× V100-16GB` (`4+2` Local)**<br>*`32.1%` VRAM (`78.1%` hits, RAM offload)* | **`T = 0.0`** (**`101.51`**) | **`132.42`** (`6.56`) | **`108.93`** (`7.11`) | **`71.05`** (`3.56`) | **`93.35`** (`5.95`) | **`91.65`** (`5.69`) | **`137.04`** (`6.56`) | **`101.23`** (`6.74`) | **`68.68`** (`3.08`) | **`100.43`** (`6.74`) | **`110.29`** (`7.11`) |
| **`6× V100-16GB` (`4+2` Local)**<br>*`32.1%` VRAM (`78.1%` hits, RAM offload)* | **`T = 0.7`** (**`96.62`**) | **`129.06`** (`6.56`) | **`93.66`** (`7.11`) | **`62.99`** (`3.46`) | **`86.64`** (`5.82`) | **`98.12`** (`5.95`) | **`129.76`** (`6.40`) | **`96.35`** (`6.24`) | **`66.35`** (`3.32`) | **`101.38`** (`7.11`) | **`101.86`** (`6.24`) |

#### B. TTFT-Separated Pure `vx-prefill` (`4K / 16K / 32K`, `--mode lossless --bench 3`)

| Topology | VRAM Residency | **`4K` (`4,096` tok)** | **`16K` (`16,384` tok)** | **`32K` (`32,768` tok)** | Exact `next` Token Parity (`4K / 16K / 32K`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`9× V100` (`2-Node RoCEv2 PP`, `VXDS_FORCE_PP=1`, Wave 6C.2)** | **`100.0%`** (`15,360 / 15,360`) | **`2,204.8 tok/s`** | **`3,465.7 tok/s`** | **`3,894.7 tok/s`** | `11490 / 40790 / 31783` (`100%` exact) |
| **`9× V100` (`4+2+3R` RoCEv2 RemoteAux, `SC=2048`)** | `76.2%` (`11,702 / 15,360`) | **`1,021.9 tok/s`** (`4,008.4 ms`) | **`1,360.0 tok/s`** (`12,047.3 ms`) | **`1,415.7 tok/s`** (`23,146.5 ms`) | `11490 / 40790 / 31783` (`100%` exact vs `SC=0`) |
| **`6× V100-16GB` (`4+2` Local, `SC=2048`)** | `35.4%` (`5,436 / 15,360`) | **`933.4 tok/s`** (`4,388.4 ms`) | **`1,240.3 tok/s`** (`13,209.7 ms`) | **`1,284.9 tok/s`** (`25,501.8 ms`) | `11490 / 40790 / 31783` (`100%` exact vs `SC=0`) |

```bash
# Reproduce DeepSeek-V4.1-Flash Opt265 (9x V100 4+2+3R with RoCEv2 RemoteAux; omit VXDS_AUX_PEER for 6x local)
# 0. Verify committed prompt digests (includes benchmarks/prompts/deepseek_v41/ds41_ctx_{4,16,32}k.tok):
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)

# 1. Start RemoteAux worker on peer node (3 GPUs on 40GbE/RoCEv2):
./build-volta/vx ds41-aux-worker --bind 10.254.42.2 --port 29410 --gpus 0,1,2

# 2. Pure prefill (4K / 16K / 32K, strict lossless, SC=2048 default):
DS41_PROMPTS="benchmarks/prompts/deepseek_v41/ds41_ctx_4k.tok"
DS41_PROMPTS+=",benchmarks/prompts/deepseek_v41/ds41_ctx_16k.tok"
DS41_PROMPTS+=",benchmarks/prompts/deepseek_v41/ds41_ctx_32k.tok"

VXDS_AUX_PEER=10.254.42.2:29410 VXDS_AUX_BALANCE=1 ./build-volta/vx-prefill prefill \
  /path/to/VX-DeepSeek-V4.1-Flash-1214-VTQ-Opt265 \
  --prompts "$DS41_PROMPTS" \
  --mode lossless --bench 3 --max-context 33024

# 2b. Baseline SC=0 parity comparison (verifies 100% exact next-token match 11490 / 40790 / 31783 vs SC=2048):
VXDS_PF_SUPER_CHUNK=0 VXDS_AUX_PEER=10.254.42.2:29410 VXDS_AUX_BALANCE=1 \
  ./build-volta/vx-prefill prefill \
  /path/to/VX-DeepSeek-V4.1-Flash-1214-VTQ-Opt265 \
  --prompts "$DS41_PROMPTS" \
  --mode lossless --bench 3 --max-context 33024

# 3. Serve lossless decode (--no-think --no-reuse, benchmarked over sparkDash EN + sparkDash-KO):
VXDS_AUX_PEER=10.254.42.2:29410 VXDS_AUX_BALANCE=1 ./build-volta/vx serve \
  /path/to/VX-DeepSeek-V4.1-Flash-1214-VTQ-Opt265 \
  --host 127.0.0.1 --port 8080 --mode lossless --no-think --no-reuse
```

---

## 3. Supported Special Topologies & `6× V100` (`4+2`) `1,002.26 tok/s` Showcase

- **Dedicated `6× V100-SXM2-16GB` (`4+2` Target + Dual-Drafter Lookahead) Showcase**:
  - **100% Pure Factory Stock (`300 W` TDP, `877.5 MHz` HBM2, `<= 1,530 MHz` SM)**:
    - **`797.67 tok/s`** Default (`4+2`, `E[τ] = 10.52`), **`748.34 tok/s`** (`4+1`) / **`745.71 tok/s`** (`4+2`) 100% Strict Lossless (`--no-relax`).
    - **`9,297.7 tok/s`** `4K` Pure Prefill (`0.441 s`).
  - **[`volta-doctor`](https://github.com/wjsghk7664/volta-doctor) Zero-Flash Clock-Tuned** (Within Factory `300 W` TDP, Stock VFE Voltage, `ECC DBE = 0`):
    - **`1,002.26 tok/s`** Default (`E[τ] = 11.59`, `3/3` reps `> 1,001 tok/s`).
    - **`886.28 tok/s` EN Code / `872.72 tok/s` KO Struct** 100% Strict Lossless; **`804.50 tok/s` KO Struct** `T = 0.7` Lossless.
    - **`10,148.6 / 8,699.7 / 8,537.0 tok/s`** (`4K / 16K / 32K`) Pure Prefill. Full recipe: **[docs/SHOWCASE_QWEN4_1000TOK_V100.md](SHOWCASE_QWEN4_1000TOK_V100.md)**.
- **Other Supported Volta Topologies (Zero-Maintenance Reference Catalog)**:
  - `1× V100-32GB` (All-VRAM `Qwen4 VTQ-4.5/5.1bpw` up to `128K` context) & `Titan V 12GB`
  - Asymmetric Mixed-VRAM PCIe: `16 + 32 GB` (`PP-2`) & `16 + 16 + 32 GB` (`64 GB` All-VRAM `PP-3`)
  - Odd-Count & Cross-NUMA: `3× V100` Pure `EP-3` (`--parallel tp_ep`), `2+1` (`2× TP-EP-2` + `1× DFlash2`), `4×` Cross-NUMA `SYS` PCIe
  - Hybrid & Multi-Replica:
    - `5× V100` `1+4 NVLink Hybrid` (All-VRAM `4.2bpw` & `Prefix-S3` `5.1bpw`), `4+1` Dedicated Drafter.
    - `2× TP-EP-2` (`4×` GPUs), `2× [TP-EP-2 + DFlash2]` (`6×` GPUs, `--stages "0,1;2,3"`), and 3-tier `VRAM + RAM + NVMe SSD` (`io_uring` `vx-tier`).
    - See **[docs/OPTIMAL_SETUP_GUIDE.md](OPTIMAL_SETUP_GUIDE.md)** and **[profiles/volta/README.md](../profiles/volta/README.md)**.
- **Community-Submitted Benchmarks (By Release Version)**:
  - Additional hardware profiles (`3× V100-PCIE-32GB` Dual-Xeon, `V100-32GB`, `Titan V`, desktop offload rigs) are indexed by release tag in **[docs/COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md)**.
  - This keeps the canonical `1× / 2× / 4×` tables above strictly maintainer-verified across releases.

---

<a id="4-calibration-free-gguf-native-fitq-128-quality-ladders-large-sample-kl--95-bootstrap-cis"></a>

## 4. Model-Intrinsic Quantization Quality Ladders (Large-Sample KL & 95% Bootstrap CIs)

Both **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** and **`FITQ-128`** are **100% calibration-free (zero imatrix)**, retaining dense projections in `Q8_0` and routers in `BF16`:

- **`VTQ 1.0`** (`VTQ_T2..T5`, GGUF types `64..69`): Volta `8×128` Quadpair Direct-`HMMA.884` layout.
  - Achieves `0-ULP` FP16 kernel parity on `Qwen4-35B-A3B` `n_ff = 512` and `13.4 → 28.4 dB` monotonic SQNR across `2.2 → 5.1 bpw`.
- **`FITQ-128`** (`FITQ_T2..T5`, GGUF types `58..63`): Walsh-Hadamard rotated-activation `R_128` quantization.

> **Reference & Statistical Disclosure**:
>
> Teacher-forced KL divergences are scored vs each family's `Q8_0` GGUF reference (`VX-P6-Uncensored-Q8_0`, `n_pos = 2,017`; `VX-Qwen4-35B-A3B-KO-Q8_0`, `n_pos = 4,946`).
>
> All 95% prompt-cluster confidence intervals (`clus95`) and paired ratios are computed via **`benchmarks/eval_kl_bootstrap.py`** (`--seed 42 --resamples 10000`).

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

- **Live `--lang-guard auto` Verification**:
  - Verified `0/15` CJK token leaks across `komix15` Korean prompts.
  - Preserved full Chinese (`han = 58`) and Japanese (`kana = 49, han = 44`) pass-through when prompted in those scripts.

---

<a id="6-reproducing-benchmarks--verification-gates"></a>

## 5. Reproducing the 6 Canonical Benchmarks & Verification Gates

```bash
# 1. Verify committed prompt SHA-256 digests and generate deterministic 16K..128K Qwen4 context files
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
python3 benchmarks/prompts/qwen4_35b/gen_long_ctx.py

# 2. Verify Volta sm_70 kernel accuracy across all 44 formats (VTQ_T2..T5 & FITQ_T2..T5) + spec parity
Q4_MODEL=./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf

./build-volta/vx gpu-kcheck "$Q4_MODEL" --device 0
./build-volta/vx-prefill pf-kcheck "$Q4_MODEL" --device 0
./build-volta/vx-spec check "$Q4_MODEL" \
  --stages 0,1,2,3 --parallel tp_ep --drafter @embedded \
  --prompts benchmarks/prompts/qwen4_35b/parity.tok \
  --engine-rows 24 --mode reproducible --lang-guard force

# 3. Reproduce Qwen4-35B-A3B-KO VTQ-5.1bpw across 1x PCIe / 2x Pure PCIe / 4x NVLink2
#    (v0.4.2+ defaults to 100% lossless `--no-relax`;
#     replace `--no-relax` with `--relax 0.30 --relax-prose 0.10` for pre-v0.4.2 relaxed)
# [1x PCIe]:
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
./build-volta/vx bench "$Q4_MODEL" \
  --stages 0 --lang-guard auto \
  --set benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json --each-item \
  --n 1 --slots 1 --ctx 4096 --reps 4 --max-tokens 256 --no-relax --no-think --no-reuse

# [2x Pure PCIe (no NVLink; VX_TP_HOST_FP16=auto -> 1 in default, pinned explicitly below)]:
VX_TP_HOST_FP16=1 VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
./build-volta/vx bench "$Q4_MODEL" \
  --stages 0,1 --parallel tp_ep --stage-link host --lang-guard auto \
  --set benchmarks/prompts/qwen4_35b/sparkdash/structured_c1.json --each-item \
  --n 1 --slots 1 --rows 16 --ctx 4096 --reps 4 --max-tokens 256 --no-relax --no-think --no-reuse

# [4x NVLink 2.0]:
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
./build-volta/vx bench "$Q4_MODEL" \
  --stages 0,1,2,3 --parallel tp_ep --lang-guard auto \
  --set benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json --each-item \
  --n 1 --slots 1 --rows 16 --ctx 4096 --reps 4 --max-tokens 256 --no-relax --no-think --no-reuse

# 4. Reproduce Qwen3.8-Flash-Next (120B) VTQ-3.4bpw across 1x PCIe (--stages 0),
#    2x Pure PCIe (--stages 0,1 --parallel pp --stage-link host), and 4x NVLink2 (--stages 0,1,2,3 --parallel tp_ep)
./build-volta/vx bench ./models/flash-vtq34/VX-P6-Uncensored-VTQ-3.4bpw-00001-of-00004.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --set benchmarks/prompts/qwen4_35b/sparkdash/structured_c1.json --each-item \
  --n 1 --slots 1 --ctx 4096 --reps 4 --max-tokens 256 --no-relax --no-think --no-reuse

# 5. Reproduce TTFT-separated 4K / 16K / 32K pure prefill
Q4_PROMPTS="benchmarks/prompts/qwen4_35b/ctx_4k.tok"
Q4_PROMPTS+=",benchmarks/prompts/qwen4_35b/ctx_16k.tok"
Q4_PROMPTS+=",benchmarks/prompts/qwen4_35b/ctx_32k.tok"

./build-volta/vx-prefill prefill "$Q4_MODEL" \
  --stages 0,1,2,3 --parallel tp_ep --opt-in pf_hi \
  --prompts "$Q4_PROMPTS" \
  --max-requests 1 --max-context 33792 --bench 4
```
