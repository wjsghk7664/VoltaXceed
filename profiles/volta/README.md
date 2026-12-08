# VoltaXceed (`sm_70`) Verified Roofline Profiles

**VoltaXceed** targets **NVIDIA Volta (`sm_70`)** — Tesla V100-SXM2 (16/32 GB), Tesla V100-PCIe (16/32 GB), and Titan V (12 GB) — on **Linux `x86_64` (`AVX2`)** with **CUDA 12.8 / 12.9** and the NVIDIA proprietary kernel driver (`< R590`; `nvidia-open` does not support Volta and CUDA 13.x dropped `sm_70`).

All numbers below were measured on physical Tesla V100 hardware (`Qwen3.8-Flash-Next`, `48L 512E-K10` MoE, `KV f16`, `mtp.vxd`, quality-gated `relax 0.30` unless marked `Strict` — pass `--no-relax` for strict lossless greedy; S1 verifier parity `0 mismatches` for the committed policy on flagship `NL3-CNY256` & `T4 Hybrid 1+4` runs, `vx gpu-kcheck` `0 failure(s)` across all supported formats, `invariance_mismatches = 0`, `Xid 0→0`, `ECC = 0`).

---

## 1. 4× Tesla V100-SXM2-16GB — NVLink 2.0 (`24/24` @ `25.781 GB/s`, Zero-Flag `--stages auto`)
- **Stock `877.5 MHz` HBM (`VX-P6-Uncensored-NL3-CNY256`, `55.5 GB`)**:
  - Single-user TG (`#120` 12 prompts, `--gen 512`): **`281.71 tok/s`** (`13.94 ms/win`, `τ = 4.59`, peak `struct_en_c66 397.65 tok/s`)
  - Balanced Mixed Serving (`512t`, `slots=8`, `ctx=4096`): `N=1` **`237.82`** → `N=2` **`362.46`** → `N=4` **`449.21`** → `N=8` **`527.8 tok/s`** (`TTFT 324 ms`)
  - S4 Chunked Prefill (`ko/en/code` mean):
    - Default `hi+lo` (exact GEMM): `4K` **`3,597.8`** · `16K` **`3,516.4`** · `32K` (`ctx=34816`) **`3,363.1 tok/s`**
    - Fast (`--opt-in pf_hi`): `4K` **`5,337.7`** (peak `5,425.7`) · `16K` **`5,368.7`** · `32K` **`5,437`** (`IQ3_XXS` `5,611`) · `64K` (`65,561t`, `ctx=67584`) **`2,904.6 tok/s`** (zero OOM)
- **Tuned `1,053 MHz` HBM (`VX-P6-NL3-CNY256` & `VX-P6-Uncensored-NL3-CNY256`, `relax 0.30`; strict `--no-relax` parity verified separately)**:
  - **Base**: No-MTP `114.50` → + universal `mtp.vxd` **`295.50 tok/s`** (`2.58×`, KO `264.0`) → + `4+1` `vx-p6-ko-dflash2-gen3` **`318.64 tok/s`** (`2.78×`, KO **`290.7`**; shared PEX8796 `PIX 4+1`: **`301.56 tok/s`**, `commit 0.0072 ms`, `poll_nr=0`)
  - **Uncensored**: No-MTP `115.22` → + universal `mtp.vxd` **`297.48 tok/s`** (`2.58×`, KO `276.5`) → + `4+1` `vx-p6-ko-dflash2-gen3` **`315.47 tok/s`** (`2.74×`, KO **`288.0`**; shared `PIX 4+1`: **`276.16 tok/s`**, `commit 0.0065 ms`, `poll_nr=0`)
  - **Base + `4+1` Bilingual DMTP (`vx-p6-ko-dmtp`, `PIX 4+1`, `VX_DFLASH2_S4_PREFILL=1`, `VX_DMTP_BATCH_MIN_CAP=4`)**:
    - `#120` 12-prompt Relax: **`299.32 tok/s`** (`τ = 4.294`, EN **`343.56`**) · `512..12K` S4 6-range Relax avg **`222.07 tok/s`** (`12K` TTFT `26.25 s → 5.89 s`, **`4.46×`** faster; odd-length `257/513/2,051/4,099` S4 **`0 mismatches`** vs S1)
    - Multi-user concurrency (`512t`, `slots=8`, `ctx=4096`): `N=2` Strict **`398.57 tok/s`** (batched DMTP) · `vx bench` Relax `N=1` `336.29` / `N=2` `452.90` / `N=4` **`498.37`** / `N=8` **`551.89 tok/s`** (zero-overhead `dmtp_multi_bypass` fallback; `--mode reproducible --check-invariance --cancel-after 8 --turns 2` **`0 mismatch(es)`**)
    - Live `vx serve` HTTP (`ctx=5120, slots=8`): Cold `4.9K` S4 (`6.03 s`) → Warm Radix Cache hit **`198.2 ms`** (**`30.4×`**), `N=2→1` asymmetric, `N=4/8` SSE, mid-stream abort recovery (`errors: 0`, `active: 0`), `json_object`, sampling, Ollama `/api/generate` & `/api/chat`
  - S4 Chunked Prefill (`pf_hi`, `ko_4k/en_16k/ko_32k`): `4K` **`4,528.9`** · `16K` **`5,884.3`** · **`32K` `5,850.1 tok/s`** (`5.61 s` — record)
  - Concurrent Serving (`N=8`, `512t`): **`559.13 tok/s`** (`TTFT 305 ms`)
- **Tuned `1,053 MHz` HBM (`VX-P6-Uncensored-NL3-XXS`, `2.96 bpw`, `46.5 GB`)**:
  - `4× NVLink` (`TP-4+EP-4`): **`272.70 tok/s`** (`chain7c0.5`, `22.49 s`; `chain3c0.5`: `257.67 tok/s`) · S4 `pf_hi` `4K/16K/32K`: **`4,511.9 / 5,863.5 / 5,841.5 tok/s`** (`5.61 s`)
  - `3× NVLink` (`48 GB`, `PP-3`, `97.9%` VRAM w/ MTP, `h = 99.5%`): **`187.24 tok/s`** (`32.75 s`) · S4 `pf_hi` `4K/16K/32K`: **`1,421.7 / 2,965.2 / 3,528.2 tok/s`** (`9.29 s`)

## 2. 5× & 6× Tesla V100-SXM2-16GB (`80–96 GB`, `PIX x8 + 4× NVLink @ 1,053 MHz`) — `Q4` / `NL4` / `Q5` / `Q6`
- **5× V100 (`80 GB`, `0` misses) — 4-Bit `T4-IQ4XS-IQ4NL` (`4.36 bpw`, `70.6 GB`, Standard GGUF)**:
  - **`Hybrid 1+4` (`1 PP + 4 NVLink TP+EP`)**: **`183.22 tok/s`** (dedicated PCIe root port, `2.08×` vs `88.11` No-MTP, `τ = 3.828`, KO `172.8` / EN `195.0`) · **`174.15 tok/s`** (shared PEX8796 `PIX`)
  - **`PP-5`**: TG **`165.92 tok/s`** (`PIX`) · S4 Prefill (`pf_hi`): dedicated PCIe `2,532 / 4,094 /` **`4,140.4 tok/s`** (`7.92 s`, `15.5×` over 64 GB RAM offload) · shared `PIX`: `2,557.4 / 4,080.5 /` **`4,127.2 tok/s`** (`7.95 s`)
- **5× V100 (`80 GB`, `1 PIX x8 + 4 NV2`, `0` misses) — Custom 4-Bit `NL4` (`4.36 bpw`, `71.3 GB`)**:
  - **`PP-5`**: TG **`173.58 tok/s`** (`35.33 s`, **`+7.7 tok/s`** over `T4` `PP-5`) · `Hybrid 1+4` (`PIX`): **`164.59 tok/s`** · S4 Prefill (`pf_hi`): `4K` `2,162.4` · `16K` `3,526.0` · **32K `3,680.2 tok/s`** (`8.91 s`)
- **6× V100 (`96 GB`, `2 PIX x8 + 4 NV2`, single NUMA PEX8796) — High-Bit `T5` & `T6`**:
  - **`T5-Q5K-Q51` (`5.72 bpw`, `90.8 GB`, `99.1%` VRAM resident!)**: Decode **`151.89 tok/s`** (`40.37 s`, **`2.32×`** vs `4×` `65.50 tok/s`) · S4 `4K/16K/32K`: **`481.4 / 986.3 / 1,185.5 tok/s`** (`27.66 s`)
  - **`T6-Q6K-Q80` (`7.21 bpw`, `114.2 GB`)**: `4× NV2` offload **`95.02 tok/s`** (`64.53 s`, `192 MB` multi-stage grow margin) · `6×` offload **`87.28 tok/s`** (`70.25 s`) · S4 `4K/16K/32K`: **`273.6 / 560.0 / 659.9 tok/s`** (`49.70 s`)

## 3. 4× Tesla V100 — Pure-PCIe Single Shared Gen3 x16 Switch (Stock `877.5 MHz`, `~12.5 GB/s`, `--stages auto --stage-link host`, no `numactl`)
- **Auto-NUMA `L2 R=16` Roofline**: FP32 **`31.98 ms`** (~95% x16 wire) / `VX_TP_HOST_FP16=1` **`27.68 ms`** (~98% x16 wire, `90.3%` of NVLink)
- **Single-user TG (`#120 --gen 512`)**: FP32 **`226.96`** / `FP16=2` **`236.60`** / `FP16=1` **`243.13 tok/s`** (`86.3%` of NVLink)
- **Balanced Mixed Serving (`N=8`, `512t`)**: FP32 **`405.60`** (`2.01× PP-4`) / `FP16=2` **`436.23`** / `FP16=1` **`466.56 tok/s`** (`2.31× PP-4`, `89.5%` of NVLink)
- **S4 Chunked Prefill (`4K / 16K / 32K`)**:
  - Default `hi+lo` (FP32): **`1,165.0 / 1,112.7 / 1,109.1 tok/s`**
  - Fast (`--opt-in pf_hi`): **`2,055.5`** (peak `2,087.6`, `95.6%` x16 wire) / **`1,919.8`** / **`1,757.2 tok/s`** (`1.53× PP-4`)
- **Physical Cross-NUMA `SYS` 4× (3 root ports, `--stage-link auto`)**: TG **`187.18 / 227.37 / 232.52 tok/s`** (`5.3–6.6×` vs slow PCIe P2P), `N=8` **`411.99 tok/s`** (`9.27×`)

## 4. 1× / 2× / 3× Tesla V100 Topologies (`NL3-CNY256` & `IQ3_XXS`, Stock `877.5 MHz`, `256t` Decode, Zero-Flag `--stages auto`)
- **`3×` Non-NVLink Asymmetric `16+16+32 GB` (`Gen3 x16`, Strict `AMD-Vi` IOMMU, `0` `IO_PAGE_FAULT`, `H2D 0 B`)**:
  - Auto-selects `PP-3` (`13+13+22`, 32 GB terminal): TG **`156.5 tok/s`** (`163.59` 1L) · 32K `pf_hi` **`2,667 tok/s`** · Async 2-lane `N=8` **`329.7 tok/s`** (forced 2L **`334.7 tok/s`**, `TTFT 704 ms`)
- **`3× V100-16GB` NVLink (`IQ3_XXS`, `48 GB` all-VRAM)**: 32K `pf_hi` **`3,052 tok/s`** (`@1053` `NL3-XXS`: **`3,528.2 tok/s`**) · `N=4` **`209.9`** / `N=8` **`187.5 tok/s`** (forced 2L **`200.0 tok/s`**)
- **`2× V100-16GB` Pure-PCIe (`PP-2`, 2L offload)**: MTP **`130.7 tok/s`** · 32K `pf_hi` **`2,249 tok/s`** · `N=4` **`172.4`** / `N=8` **`160.1 tok/s`**
- **`16+32 GB` Asymmetric Pure-PCIe (`PP-2`, 2L offload)**: MTP **`131.5 tok/s`** · `N=4` **`216.4`** / `N=8` **`211.1 tok/s`**
- **`1× V100-32GB` (`VR` offload)**: MTP **`102.4 tok/s`** · 32K `pf_hi` **`1,436 tok/s`** · `N=8` **`135.3 tok/s`**
- **`1× V100-16GB` (`VR` offload)**: MTP **`96.1 tok/s`** · 32K `pf_hi` **`1,449 tok/s`**

## 5. High-Bit & Full-Precision Spectrum (`Q5` → `Q6` → `Q8_0` → Full 16-Bit `BF16`)
- **`T5-Q5K-Q51` (`5.72 bpw`, `90.8 GB`, `@ 1,053 MHz`)**:
  - `4× V100 NV2` (`64 GB` RAM offload): Decode **`65.50 tok/s`** · S4 `4K/16K/32K`: **`380.0 / 719.9 / 829.6 tok/s`**
  - `6× V100 PIX+NV2` (`96 GB`, `99.1%` VRAM): Decode **`151.89 tok/s`** (**`2.32×`**) · S4 `4K/16K/32K`: **`481.4 / 986.3 / 1,185.5 tok/s`**
- **`T6-Q6K-Q80` (`7.21 bpw`, `114.2 GB`, `@ 1,053 MHz`)**:
  - `4× V100 NV2` (`64 GB` RAM offload): Decode **`95.02 tok/s`** (`64.53 s`)
  - `6× V100 PIX+NV2` (`96 GB` RAM offload): Decode **`87.28 tok/s`** (`70.25 s`) · S4 `4K/16K/32K`: **`273.6 / 560.0 / 659.9 tok/s`**
- **`Q8_0` (`8.50 bpw`, `133.7 GB` sharded + `176 GiB` reference)**:
  - `4× V100-16GB` (`PP-4`, multi-root `PCIe x8`, `877.5 MHz`): **`88.14 tok/s`** · 32K prefill **`742.3 tok/s`**
  - `4× V100 NV2` (single-PLX `Gen3 x16` uplink, `1,053 MHz`, sharded `Q8_0`): **`78.69 tok/s`** · S4 `4K/16K` **`206.2 / 376.8 tok/s`**
  - `1× V100-32GB` (`PCIe x16`, `12.6 GB/s`, `877.5 MHz`): **`49.93 tok/s`** · 32K prefill **`494.3 tok/s`**
  - `1× V100-16GB` (`PCIe x8`, `6.43 GB/s`, `877.5 MHz`): **`30.60 tok/s`** · 32K prefill **`392.3 tok/s`**
- **Full 16-Bit `BF16` (`16.00 bpw`, `251.5 GB` GPU + `28.8 GB` PLE = `280.3 GB`, `@ 1,053 MHz`)**:
  - `vx gpu-kcheck` on V100 `sm_70`: **`0 failure(s)`** (`DN4<T_BF16>` + `T64` `BF16` prefill + AVX2 `8.58 GB/s/core`)
  - **`4× V100 NV2` (`64 GB` VRAM + RAM offload, `+ mtp.vxd`)**: Decode **`32.29 tok/s`** (`189.88 s`, `6,132` tokens) · S4 `4K/16K/32K`: **`171.9 / 271.9 / 333.6 tok/s`** (`98.3 s` for 32K context, zero OOM)
- **High-Bit Volta (`sm_70`) Kernel & AVX2 Offload Microbenchmark (`0.000e+00` bit-exact, single EPYC core)**:
  - `vx gpu-kcheck` passes **`0 failure(s)`** across all 38 formats (`IQ1_S`/`FITQ_T2..T5`/`NL3` through `IQ4_XS`/`NL4`/`Q4_K`/`Q5_0`/`Q5_1`/`Q5_K`/`Q6_K`/`Q8_0`/`BF16`/`F16`/`F32`).
  - Inline AVX2 `gu_rows_t` decoders: `Q4_K` `365.3 → 49.0 μs` (**`7.46×`**), `Q5_K` `387.3 → 70.7 μs` (**`5.48×`**), `Q6_K` `704.5 → 58.9 μs` (**`11.96×`**); `Q8_0` `85.8 μs` (`4.06 GB/s/core`); `BF16` `76.4 μs` (`8.58 GB/s/core`).

## 6. Qwen4-35B-A3B (`40L 256E-K8`, FITQ-128 Ladder & Standard GGUF, Pure Stock `877.5 MHz`)
- **`4× V100-SXM2-16GB` NVLink (`FITQ-4.5bpw`, `21.86 GB` core + `11.52 GB` RAM PLE, `0` misses, pure stock `877.5 MHz`)**:
  - Steady batch `R=1/2/4/8`: `135.8 / 276.3 / 494.9 /` **`703.3 tok/s`**
  - `bench12` (`256t`, `--lang-guard auto`): No-MTP `141.5` · `@embedded` Strict **`223.4`** / Relax `235.5` · `4+1 DMTP-v3` Strict **`254.3`** (`calib4` **`286.7`**) / Relax **`269.6 tok/s`** (`calib4` `281.9`; host mixed-clock `chain7` Relax `295.0 tok/s`)
  - S4 Chunked Prefill (`4K / 16K / 32K / 64K / 128K`, pure stock `877.5 MHz`): `def hi+lo` **`4,540 / 5,204 / 5,070 / 4,742 / 4,273 tok/s`** · `--opt-in pf_hi` **`6,190 / 7,823 / 7,938 / 7,241 / 6,354 tok/s`**
- **`4× V100-SXM2-16GB` NVLink (`FITQ-3.4bpw`, `17.16 GB` core, `0` misses, pure stock `877.5 MHz`)**:
  - `bench12`: No-MTP `135.0` · `@embedded` Strict **`220.9`** / Relax `217.1` · `4+1 DMTP-v3` Strict **`257.4`** / Relax **`262.7 tok/s`** · S4 `4K/32K`: `4,438 / 5,158` (`hi+lo`), `6,330 /` **`8,054 tok/s`** (`pf_hi`)
- **`1× V100-SXM2-16GB` Core-in-VRAM (`FITQ-2.2bpw`, `12.46 GB` GPU core + `11.52 GB` host RAM PLE = `23.98 GB` total, `0` routed-expert misses, pure stock `877.5 MHz`)**:
  - `bench12`: No-MTP `90.4` · `@embedded` Strict **`112.5`** / Relax **`133.3 tok/s`** · S4 `4K/16K`: `1,975 / 1,633` (`hi+lo`), `2,846 / 2,262 tok/s` (`pf_hi`)
- **Third-Party Standard GGUF (`Qwen4-35B-A3B-IQ4_XS.gguf` + `mtp-Qwen4-35B-A3B-Q8_0.gguf`)**:
  - `1× 16 GB` Offload (`877.5 MHz` stock): S1 `31.8` · Strict **`42.5 tok/s`** (`calib4/p00..01 --no-s1` w/ `grow_after_capture()` backoff: **`106.2 tok/s`**, `0` OOM); `4× NVLink` (host mixed clock, `0` misses): S1 `127.2` · Strict **`201.7 tok/s`**.
