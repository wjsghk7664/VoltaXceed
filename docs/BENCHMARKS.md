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

## 2. Maintained 6-Configuration Pure-Stock (`300 W` / `877.5 MHz`) `VTQ 1.0` Baseline (`v0.3.5` Decode · `v0.3.8` Pure Prefill)

### 2.1 `Qwen4-35B-A3B-KO` (`35B MoE`, `VTQ-5.1bpw` + `DFlash2-B16`, `--lang-guard auto`)
- **Model & Drafter**: [`karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) (`24.54 GB` core + `11.52 GB` host-RAM `PLE`) + [`karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) (`790 MB`, co-resident on the target card(s) — zero extra drafter GPUs).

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
- **Model & Drafter**: [`karwin7664/VX-P6-Uncensored-VTQ-3.4bpw`](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw) (`55.05 GB` core / `3.50` effective bpw + `28.80 GB` host-RAM `PLE`, bundled `mtp.vxd` 1-head MTP drafter). Selected as the canonical `3.x bpw` tier because `55.05 GB` is the highest-precision `VTQ 1.0` tier that fits `4× 16 GB` (`64 GB`) V100 rigs `100%` All-VRAM with `0` expert misses and `~7.4 GB` KV headroom while streaming cleanly over `1×` / `2×` PCIe.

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

Distilled on `2,000` leak-free 100%-English on-policy `D2TAP02` trajectories (zero overlap with `sparkDash` / `bench12`) with bundled pure-English 64K draft vocabularies (`vocab64k_en.txt`, **`99.86%`** English coverage vs `97.93%` for KO-64K — **`14.4×`** fewer English draft OOVs, auto-discovered when co-located in the drafter directory). Measured back-to-back at 100% factory stock (`300 W / 877.5 MHz`, `ECC DBE = 0`, Best-of-3 excluding warmup):

- **`Qwen4-35B-A3B-EN-DFlash2-B16`** (`754 MB` BF16, `4× V100-16GB NVLink 2.0 TP-EP-4` on `VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw`, co-resident):
  - **Default (`T = 0.0`, 4/4 EN domains faster)**:
    - `EN Code`: `767.28 →` **`806.46 tok/s (+5.1%)`** (`E[τ] 10.48 → 10.77`)
    - `EN Free JSON`: `455.73 →` **`510.36 tok/s (+12.0%)`** (`E[τ] 5.00 → 5.93`, `+18.6%`)
    - `EN Prose`: `350.99 →` **`374.84 tok/s (+6.8%)`** (`E[τ] 3.34 → 3.48`)
    - `EN Struct`: `717.34 →` **`734.77 tok/s (+2.4%)`**
  - **100% Strict Lossless (`--no-relax`)**: `EN Code T=0.0` `E[τ]` **`9.00 → 10.20 (+13.3%)`** (median `731.9 → 747.5`), `EN Prose T=0.0` peak `294.7 →` **`315.8 tok/s (+7.1%)`**, `EN Free JSON T=0.7` peak `401.3 →` **`437.1 tok/s (+8.9%)`** (`E[τ] 4.75 → 5.28`), `EN Schema-Guided JSON T=0.0/0.7` `E[τ]` **`4.45 → 4.84 (+8.8%)`** / **`4.47 → 5.07 (+13.4%)`** (median `+7.3% / +11.4%`), `EN Struct T=0.0/0.7` peak **`740.3 / 661.1 tok/s`**.
- **`VX-P6-EN-DFlash2-B16`** (`1.2 GB` BF16, `4+1` `4× V100 NVLink 2.0 TP-EP-4` + `1×` aux `DFlash2` on `Qwen3.8-Flash-Next 120B VTQ-3.4bpw`):
  - **Default (`T = 0.0`)**: `EN Code` `512.69 →` **`570.29 tok/s (+11.2%)`** (**`E[τ] = 11.56 → 13.39`**, `+15.8%`), `EN Free JSON` median `380.87 →` **`402.62 tok/s (+5.7%)`** (`E[τ] 7.50 → 7.97`), `EN Struct` median `497.34 →` **`518.20 tok/s (+4.2%)`** (`E[τ] 12.34 → 12.54`).
  - **100% Strict Lossless (`--no-relax`)**: `EN Code T=0.0` `E[τ]` **`9.33 → 10.07 (+7.9%)`** (median `414.3 →` **`455.4 tok/s +9.9%`**, peak `463.4`), `EN Schema-Guided JSON T=0.0` peak `288.4 →` **`299.0 tok/s (+3.7%)`** (`E[τ] 6.22 → 6.54`), `EN Struct T=0.0` median `501.5 →` **`518.1 tok/s (+3.3%)`** (`E[τ] 12.34 → 12.54`), `EN Prose T=0.7` median `170.2 →` **`184.1 tok/s (+8.2%)`** (`E[τ] 2.64 → 2.82`).

### 2.4 `v0.3.9` Pure Factory-Stock (`300 W` / `877.5 MHz`) Feature A/B Verification (`ECC DBE = 0`)

Directly measured on the frozen `v0.3.9` binary at 100% factory stock (`300 W / 877.5 MHz HBM2 [NDIV 65] / <= 1,530 MHz SM`, Best-of-3 excluding warmup, `--no-reuse` with strict `SharedSuffixPool` privacy isolation):

- **Adaptive Variable Relaxed Acceptance (`VX_ADAPTIVE_RELAX=1` default vs `=0` static, Default `T = 0.0`)**:
  - `4× V100 NVLink` (`Qwen4-35B VTQ-5.1bpw` + `KO-DFlash2-B16`): `EN Struct` `702.74 →` **`732.14 tok/s (+4.2%, +29.4 tok/s)`** (eliminating static-relax slowdown), `KO Struct` `744.33 →` **`765.64 tok/s (+2.9%, med 722.2 → 732.9)`**, `EN Free JSON` median `388.79 →` **`402.01 tok/s (+3.4%, E[τ] 4.87 → 4.94)`**, `EN Prose` **`360.07 tok/s`** with **`0` false backoffs (`E[τ] = 3.86`, `198/198` identical rounds vs static)**.
  - `2× V100 Pure PCIe` (`Qwen3.8-Flash-Next 120B VTQ-3.4bpw` + `mtp.vxd`): `KO Struct` **`253.23 tok/s`** (`med 249.62` vs `246.16` static / `232.58` `--no-relax`), `EN Prose` **`131.59 tok/s`** (`+13.1%` vs `116.30` `--no-relax`, `E[τ] 3.10 → 3.70`, TTFT `244 ms` vs `274 ms` static).
- **Lossless Grammar Jump-Forward (`VX_GRAMMAR_JUMP=1`, 100% Strict Lossless `--no-relax`)**:
  - `4× V100 NVLink` (`Qwen4-35B`): `EN Schema-Guided JSON` `435.45` (`=0`) / `383.79` (`v0.3.8`) → **`467.67 tok/s (+21.9% vs v0.3.8, E[τ] = 5.03)`**; `KO Schema-Guided JSON` median `407.88` (`=0`) → **`487.20 tok/s (+19.4%, E[τ] 5.20 → 5.98)`**.
  - `1× V100 PCIe` (`Qwen4-35B`): `EN Schema-Guided JSON` `214.59` (`v0.3.8`) → **`244.22 tok/s (+13.8%, E[τ] = 5.00)`**.
- **Lossless Pre-Suffix Bypass (`VX_DFLASH2_PRE_SUFFIX=1`) & `1× V100` Low-VRAM Diet (`Q4=2 + host_emb + host_cb + ws_lend` + exact FP32 CPU act)**:
  - `4× V100 NVLink` (`--no-relax`): `EN Struct` `705.96 →` **`721.77 tok/s (+15.8 tok/s)`** (`E[τ] 8.79 → 9.00`), `KO Struct` **`744.35 tok/s`** (`+18.0` vs `v0.3.8`).
  - `1× V100 PCIe` (`Qwen4-35B`, `--no-relax`): VRAM experts expand **`4,285 → 4,761 (+11.1%, 9.59 GB)`**, misses drop **`49.6 → 29.9–36.9/win (-25.6%+)`**, `EN Code` TTFT drops **`352 → 304 ms`**, `EN Code` median rises **`275.91 → 287.82 tok/s (+4.3%)`**, `EN Prose` rises **`146.14 → 155.37 tok/s (+6.3%)`**, and `EN Free JSON` rises **`209.98 → 212.35 tok/s`** (`E[τ] 4.01 → 4.50`).
- **7-Mode KV & Active `KvTier::Ram` + Pure Prefill Zero-Regression Verification (`4× V100 NVLink`, `Qwen4-35B VTQ-5.1bpw`)**:
  - `vx-prefill --decode-check 8`: `0` failures and identical `next token` across all 6 tested runtime modes (`f16`, `k16v8`, `i8`, `k8v4`, `q4`+QJL, and active `KvTier::Ram`).
  - Pure `vx-prefill` (`--opt-in pf_hi`): `4K` **`14,505.5 tok/s`** (`-0.17%`), `16K` **`13,718.4 tok/s`** (`-0.27%`) — zero regression vs `v0.3.8`.

### 2.5 `Mistral 5` (`NemoChonk-Nano-95B-A7B-Preview`) Verified Volta `sm_70` Benchmarks

- **Architecture & Runtime**: `general.architecture == "mistral5"` (`40` layers: `32×` Gated Delta Product + `8×` Sparse MQA/DSA, `3`-stream Wide Residual, `512`-expert [`10` active + `1` shared] Latent MoE) + auto-discovered `"mistral5_mtp"` sidecar (`depth=3`, 100% strict lossless `--no-relax` & default relaxed `--relax 0.30 --relax-prose 0.10`), Tekken v15 tokenizer (`tekken-num3`), Mistral v15 `[THINK]` & parallel `[TOOL_CALLS]` serving, GPU Top-K sampler + GPU Grammar Bitmask + Lossless Grammar Jump-Forward (`VX_GRAMMAR_JUMP=1`), zero-stack `HMMA.884` VTQ/DSA/GDP prefill, CUDA-Graph MTP KV warmup, automatic Linux IOMMU-aware PCIe P2P / AVX2+F16C host AllReduce, and double-buffered pinned S3 offload metadata.
- **Hardware & Clock Disclosure**: Directly measured on `Tesla V100-SXM2-16GB` at factory **`300.00 W`** TDP (`volta-doctor` zero-flash HBM2 clocks `877 / 1026 / 1026 / 1053 / 1053 / 1080 MHz`, stock VFE voltage, `ECC DBE = 0`) using Best-of-3 excluding warmup (`vx bench --slots 1 --ctx 4096 --each-item --n 1 --reps 4 --max-tokens 256 --no-reuse`) on the standard `sparkDash` (EN) + `sparkDash-KO` (KO) suites. For TTFT-separated `4K / 16K / 32K` pure prefill, `vx-prefill prefill --reps 4` executes `1` internal warmup pass followed by `4` timed passes (`#0..#3`) and prints `best-of-4`; the table values conservatively report Best-of-3 over `#1..#3` (also discarding `#0` to avoid first-pass cache/clock transients), and `--decode-check 8` verifies `prompts[0]` (invoked on the `4K` prompt in each multi-length run, or per-prompt to verify `16K`/`32K` individually).
- **Exactness & Serving Gates**:
  - `vx gpu-kcheck --mode exact` & `--mode reproducible` (`4× V100 NVLink 4.2bpw`): **`PASS`** — **all 3 gates `bit_diffs = 0`, `max_abs_diff = 0.0`, `kl = 0.0`** (`4-tok decode vs prefill`, `65-vs-69 prefix row[64]`, `R=1 vs R=3 mixed-pos decode`); `--mode default`: **`PASS`** (`argmax_dec=1049 == argmax_pf=1049`, `kl = 1.60e-4`).
  - `vx-prefill --decode-check 8` (on `4K` `prompts[0]`): **`PASS`** (`0` failures) across `4× NVLink 4.2bpw` (`KL = 1.81e-6`), `6× 5.1bpw` (`KL = 6.88e-6`), `2× Pure PCIe 2.2bpw` (`KL = 5.55e-5`), `2× Pure PCIe 4.2bpw` S3 (`KL = 1.05e-5`), `1× PCIe 4.2bpw` S3 (`KL = 5.76e-6`), and `1× PCIe 2.2bpw` S3 (`KL = 1.51e-6`), with `100%` identical `next token` across all topologies (`4K=2599`, `16K=10188`, `32K=3339`).
  - Bit-exact lossless MTP: `128/128` (`4× 4.2bpw`, `n_diffs = 0`) and `64/64` (`2× 4.2bpw` & `1× 4.2bpw` S3 offload) literal greedy token-ID match vs `--draft 0`.
  - Live `vx serve` HTTP verification (`4× V100 NVLink 4.2bpw + MTP`): `5/5` PASS (`/v1/models`, EN `[THINK]` reasoning split `158.8 tok/s`, KO UTF-8 `130.0 tok/s`, parallel `[TOOL_CALLS]` 2-call extraction, and JSON Schema grammar-guided `parsed={'city': 'Seoul', 'pop': 9720000}`).

#### A. `4× V100-16GB NVLink 2.0` (`4.2bpw`, `100%` All-VRAM `48.17 GB`, `LL8` NVLink) — Full 10-Domain `sparkDash` + `sparkDash-KO` (`peak tok/s (E[τ])`)

| Mode | EN Struct | EN Code | EN Prose | EN Free JSON | EN Guided JSON | KO Struct | KO Code | KO Prose | KO Free JSON | KO Guided JSON* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RAW (`--no-drafter`, `T=0.0`)** | `165.85` | `164.99` | `165.38` | `164.80` | `169.31` | `164.94` | `164.07` | `164.82` | `163.91` | `164.19`* |
| **MTP `depth=3` (`T=0.0`, `--no-relax` Lossless)** | **`256.99`** (`2.89`) | **`252.62`** (`2.90`) | **`170.18`** (`1.97`) | **`205.29`** (`2.45`) | **`240.68`** (`2.48`) | **`249.55`** (`2.79`) | **`248.23`** (`2.63`) | **`186.02`** (`2.22`) | **`207.13`** (`2.48`) | `88.17`* (`1.00`) |
| **MTP `depth=3` (`T=0.7`, `top_k=40`, `top_p=0.95`, Lossless)** | **`250.39`** (`3.16`) | **`230.41`** (`2.89`) | **`161.25`** (`2.08`) | **`189.17`** (`2.50`) | **`235.33`** (`2.66`) | **`218.27`** (`2.87`) | **`228.67`** (`3.04`) | **`166.06`** (`2.16`) | **`179.18`** (`2.30`) | `76.30`* (`1.00`) |
| **Default Relaxed MTP `depth=3` (`T=0.0`, `--relax 0.30 --relax-prose 0.10`)** | **`308.14`** (`3.46`) | **`280.66`** (`3.36`) | **`228.42`** (`2.67`) | **`258.54`** (`3.10`) | **`245.81`** (`2.41`) | **`289.83`** (`3.38`) | **`270.34`** (`2.92`) | **`231.64`** (`2.75`) | **`243.96`** (`2.92`) | `90.96`* (`1.00`) |

*(\*On `sparkDash-KO json_guided_c1.json`, `NemoChonk-Nano-95B` legitimately emits a 2-token empty JSON array `[]` + EOS in 1 verification window under the schema constraint.)*

#### B. Multi-Topology Summary (`1×` / `2×` Pure PCIe / `4×` NVLink 2.0 / `6×` Mixed — EN `sparkDash` & `4K / 16K / 32K` Pure Prefill)

| Topology (`VTQ 1.0` Tier) | Residency & Collectives | RAW `T=0.0` (`Struct / Code / Guided`) | Lossless MTP `T=0.0` (`Struct / Code / Prose / Free JSON / Guided`) | Lossless MTP `T=0.7` (`top_k=40, top_p=0.95`: `Struct / Code / Guided`) | Default Relaxed `T=0.0` (`Struct / Code`) | **Pure `vx-prefill` `4K / 16K / 32K`** (`tok/s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`1× V100-16GB` PCIe** (`4.2bpw`, Quality Offload) | `S3` Offload (`23.3%` VRAM) | `8.49` *(`vx run`)* | `7.85` (`E[τ] 2.33`, `64/64` exact) | — | — | **`546.8`** (`4K`) |
| **`1× V100-16GB` PCIe** (`2.2bpw`) | `S3` Offload (`45.5%` VRAM) | `20.11` *(`vx run`)* | `17.43` (`E[τ] 2.17`, `en_paris`) | — | — | **`1,162.0`** (`4K`) |
| **`2× V100-16GB` Pure PCIe** (`4.2bpw`, Quality Offload) | `TP-EP-2` `S3` Offload (`56.0%` VRAM, `LL8` PCIe P2P) | `18.92` *(`vx run`)* | `18.79` (`E[τ] 2.33`, `64/64` exact) | — | — | **`1,036.6`** (`4K`) |
| **`2× V100-16GB` Pure PCIe** (`2.2bpw`, `--slots 1 --ctx 4096`) | `TP-EP-2` (`100%` VRAM, `LL8` PCIe P2P `uint4`, `graph=on`) | `133.81` / `129.54` / `138.46` | **`210.93`** (`3.14`) / **`206.17`** (`3.20`) / `126.42` (`1.99`) / `164.04` (`2.62`) / **`216.99`** (`2.85`) | **`175.85`** (`3.28`) / **`159.94`** (`3.06`) / **`139.22`** (`2.18`) | **`225.62`** (`3.68`) / `189.98` (`3.11`) | **`2,821.6` / `2,637.6` / `2,493.2`** |
| **`4× V100-16GB` NVLink 2.0** (`4.2bpw`) | `TP-EP-4` (`100%` VRAM, `LL8` NVLink, `graph=on`) | `165.85` / `164.99` / `169.31` | **`256.99`** (`2.89`) / **`252.62`** (`2.90`) / `170.18` (`1.97`) / `205.29` (`2.45`) / **`240.68`** (`2.48`) | **`250.39`** (`3.16`) / **`230.41`** (`2.89`) / **`235.33`** (`2.66`) | **`308.14`** (`3.46`) / **`280.66`** (`3.36`) | **`5,579.0` / `4,839.3` / `4,640.2`** |
| **`6× V100-16GB`** (`5.1bpw`) | `TP-EP-6` (`100%` VRAM, 1-Root `uint4` RB, `graph=on`) | `120.27` / `119.39` / `121.07` | **`149.37`** (`3.01`) / **`131.25`** (`2.93`) / `92.36` (`2.02`) / `110.74` (`2.40`) / **`123.64`** (`2.48`) | **`124.16`** (`2.83`) / **`116.76`** (`2.75`) / **`124.26`** (`2.58`) | **`161.53`** (`3.64`) / **`152.64`** (`3.38`) | **`2,764.5` / `2,652.6` / `2,586.8`** |

```bash
# Reproduce Mistral 5 (4x V100 NVLink 4.2bpw: exact kernel check, lossless/default decode, and pure prefill)
./build-volta/vx gpu-kcheck /path/to/VX-NemoChonk-Nano-95B-VTQ-4.2bpw-00001-of-00003.gguf --stages 2,3,4,5 --mode exact
# Lossless T=0.0 (replace `--no-relax` with `--relax 0.30 --relax-prose 0.10` for Default Relaxed, or add `--temperature 0.7 --top-k 40 --top-p 0.95`)
./build-volta/vx bench /path/to/VX-NemoChonk-Nano-95B-VTQ-4.2bpw-00001-of-00003.gguf \
  --stages 2,3,4,5 --slots 1 --ctx 4096 --each-item --no-relax --no-reuse --n 1 --reps 4 --max-tokens 256 --temperature 0.0 \
  --set benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json
# Pure prefill: .tok files are plain whitespace-separated Tekken v15 token IDs (4096 / 16384 / 32768 tokens).
# `--reps 4` runs 1 internal warmup + 4 timed passes (#0..#3; table reports Best-of-3 over #1..#3);
# `--decode-check 8` checks prompts[0], so pass each length individually when verifying 16K/32K decode parity:
for p in p4k.tok p16k.tok p32k.tok; do
  ./build-volta/vx-prefill prefill /path/to/VX-NemoChonk-Nano-95B-VTQ-4.2bpw-00001-of-00003.gguf \
    --stages 2,3,4,5 --prompts "$p" --max-context 33792 --chunk 2048 --reps 4 --decode-check 8
done
```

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

### 3.1 Community Verified `3× V100-PCIE-32GB` (`96 GB` Pure PCIe, Dual-Socket NUMA) — `Qwen3.8-Flash-Next 120B`

Measured on a dual-socket Xeon E5-2673 v4 workstation (`GPU 0,1` on `NUMA 0` `PHB`; `GPU 2` on `NUMA 1` `SYS`; PCIe Gen3 x16, PSU-limited **`180 W` / `1,000–1,100 MHz`**, `ECC DBE = 0`, `v0.3.8`, bundled `mtp.vxd`, Best-of-3 `T = 0.0`). Full 10-domain tables (including `--mode fast` and `--mode lossless` exact F32 KV): **[profiles/volta/3x32gb-pcie-dual-xeon.md](../profiles/volta/3x32gb-pcie-dual-xeon.md)**.

| Model · Parallelism (`180 W` / `1,000–1,100 MHz`) | Mode | EN Struct | EN Code | EN Prose | KO Struct | KO Code | KO Prose | **Pure `vx-prefill` `4K / 16K / 32K`** (`--opt-in pf_hi`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`VTQ-5.1bpw` `PP-3`** (`89.48/103.08 GB` All-VRAM, `0` miss) | Strict Lossless (`--no-relax`) | `224.53` (`6.22`) | `165.53` (`5.54`) | `107.55` (`3.27`) | `240.78` (`5.80`) | `166.11` (`5.67`) | `96.86` (`2.80`) | **`1,633.6` / `2,235.0` / `2,934.2`** *(EP-3: `1,711.7` / `1,674.4` / `1,657.2`)* |
| **`VTQ-5.1bpw` `PP-3`** | Fast | `223.85` (`6.22`) | `177.11` (`5.54`) | `133.74` (`3.70`) | `239.81` (`5.80`) | `178.88` (`5.80`) | `109.36` (`3.23`) | — |
| **`VTQ-3.4bpw` `PP-3`** (`0` miss) | Fast | **`237.49`** (`6.22`) | `161.08` (`5.50`) | **`140.23`** (`3.86`) | **`234.56`** (`5.93`) | **`186.63`** (`5.43`) | **`119.77`** (`3.27`) | **`1,676.0` / `2,289.0` / `2,999.9`** |
| **`VTQ-3.4bpw` `EP-3`** (`--parallel tp_ep --stage-link host`) | Fast | `175.07` (`7.50`) | `167.01` (`6.77`) | `120.35` (`3.31`) | `175.38` (`7.50`) | `165.22` (`7.08`) | `105.70` (`3.11`) | **`1,975.3`** / `1,799.4` / `1,857.6` |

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

# [2x Pure PCIe (no NVLink; VX_TP_HOST_FP16=auto resolves to 1 in default mode, pinned explicitly below for reproducibility)]:
VX_TP_HOST_FP16=1 VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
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
