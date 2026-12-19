# VoltaXceed

**English** · [한국어](README.ko.md) · [**1,000+ tok/s Showcase**](docs/SHOWCASE_QWEN4_1000TOK_V100.md) · [**Optimal Setup Guide**](docs/OPTIMAL_SETUP_GUIDE.md) · [Benchmarks](docs/BENCHMARKS.md) · [Models & Drafters](docs/MODELS.md) · [Precision Modes](docs/PRECISION_MODES.md) · [CLI & Env Reference](docs/CLI_AND_ENV.md) · [Architecture](docs/ARCHITECTURE.md)

[![Target: NVIDIA Volta sm_70](https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg)](#scope--requirements)
[![CUDA](https://img.shields.io/badge/CUDA-12.8%20%7C%2012.9-blue.svg)](docs/CLI_AND_ENV.md#1-build-instructions-linux-x86_64--volta-sm_70--cuda-128--129)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

VoltaXceed is a standalone C++20/CUDA inference engine built specifically to run **`qwen4exp`-family MoE models** (**Qwen4-35B-A3B** `35B MoE`, **Qwen3.8-Flash-Next** `120B MoE`) and **Mistral 5 (`mistral5`) hybrid MoE models** (**NemoChonk-Nano-95B-A7B-Preview** `95B/7B active`) at maximum throughput on **NVIDIA Volta (`sm_70`) GPUs** (Tesla V100 16/32 GB, Titan V) with native **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** Direct-`HMMA.884` Tensor Core kernels, automatic 3-tier `VRAM ↔ Pinned RAM ↔ SSD` offloading, speculative decoding (`DFlash2-B16` / `DMTP` / Native `MTP`), prompt-aware `--lang-guard`, and an OpenAI/Anthropic/Ollama-compatible HTTP server.

---

## Volta `sm_70` Showcase: Breaking `1,002.26 tok/s` Single-Stream Decode & `10,148.6 tok/s` `4K` Pure Prefill on 2017 Tesla V100 (`Qwen4-35B-A3B-KO VTQ-5.1bpw`)

<p align="center">
  <img src="assets/voltaxceed_qwen4_1000tok_live.gif" alt="VoltaXceed Live 1,000+ tok/s Decode on NVIDIA Tesla V100" width="92%" />
</p>

- **`volta-doctor` Zero-Flash Clock-Tuned (`6× V100` `4+2` Special Showcase Topology, Within Factory `300 W` SXM2 TDP, Stock VFE Voltage, `ECC DBE = 0`)**: On `6× Tesla V100-SXM2-16GB` (`4× TP-EP-4` Target + `2×` Dual-GPU `DFlash2-B16` Lookahead, `100% ALL-VRAM` experts), **`Qwen4-35B-A3B-KO` ([VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) · [VTQ 1.0](https://github.com/wjsghk7664/VTQ))** reaches **`1,002.26 tok/s`** single-stream (`C = 1` Default `T = 0.0`, `E[τ] = 11.59`, `3/3` consecutive reps `> 1,001 tok/s`, `TTFT = 62.0 ms`), **`886.28 tok/s` EN Code / `872.72 tok/s` KO Structured** in **100% Strict Lossless mode (`--no-relax`, exact `256/256` greedy `sample_token_ids` match vs `--draft 0` target)**, **`804.50 tok/s` KO Structured** in **`T = 0.7` Lossless Sampling**, and **`10,148.6 tok/s` at `4K` (`0.404 s`) · `8,699.7 tok/s` at `16K` · `8,537.0 tok/s` at `32K`** in standalone `vx-prefill --opt-in pf_hi` ([volta-doctor](https://github.com/wjsghk7664/volta-doctor)).
- **100% Pure Factory Stock on the Same `4+2` / `4+1` Showcase Rig (`300 W` Default TDP, `877.5 MHz` HBM2, `<= 1,530 MHz` Stock SM, Zero Overclock)**: Reaches **`797.67 tok/s`** Default (`4+2`, `E[τ] = 10.52`), **`748.34 tok/s`** (`4+1`) / **`745.71 tok/s`** (`4+2`) in **100% Strict Lossless (`--no-relax`)**, and **`9,297.7 tok/s`** (`4K` `vx-prefill --opt-in pf_hi`, `0.441 s`) — matching the `+23–26%` physical HBM2/SM clock ratio 1:1.
- **Full 10-Domain Tables, Hardware Disclosure & Step-by-Step Reproduction Recipe**: **[docs/SHOWCASE_QWEN4_1000TOK_V100.md](docs/SHOWCASE_QWEN4_1000TOK_V100.md)**

---

### Scope & Requirements
VoltaXceed is intentionally specialized rather than a general-purpose framework:
- **GPU**: NVIDIA Volta `sm_70` (`Tesla V100-SXM2 / PCIe 16/32 GB`, `Titan V 12 GB`).
- **Platform**: Linux `x86_64` (`AVX2`), **CUDA 12.8 / 12.9** (NVIDIA dropped `sm_70` in CUDA 13.x), and the **NVIDIA proprietary kernel driver `< R590`** (`nvidia-open` does not support Volta).
- **Models**: `Qwen4-35B-A3B` (`40L / 256E`) and `Qwen3.8-Flash-Next` (`48L / 512E`) (`general.architecture == "qwen4exp"`) across **44** weight formats (`1.5–16 bpw`, including GGUF-native **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** Volta Tensor Quant `VTQ_T2..T5`, calibration-free `FITQ-128`, custom `NL3`/`NL4`, and standard `llama.cpp`-compatible GGUF formats `IQ3_*`..`Q8_0`/`BF16`), plus **`NemoChonk-Nano-95B-A7B-Preview`** (`40L`: `32× GDP + 8× Sparse MQA/DSA`, `3`-stream Wide Residual, `512E` [`top-10`] Latent MoE, Tekken v15, `general.architecture == "mistral5"`), whose routed MoE experts require **VTQ 1.0** (`VTQ_T2..T5`, GGUF types `64..69`) while dense/attention/embedding/LM-head weights support `Q8_0` (`Q8S` when `K % 128 == 0`), `F16`, `BF16`, and `F32` (with sidecar `mistral5_mtp` auto-discovered from GGUF metadata `mistral5.mtp.file` or set via `--drafter <path>` / `--no-drafter`).
- **Verification & Reproducibility**: GitHub Actions runs host-only builds (`-DVX_CUDA=OFF`, `CTest 11/11`), ASan+UBSan sanitizers, and Volta `sm_70` CUDA 12.9 compile/smoke checks (`-DVX_WERROR=ON`). Physical V100 benchmarks and `vx gpu-kcheck` / `vx-prefill pf-kcheck` results below are directly measured on local V100 hardware using the committed prompt sets in [`benchmarks/prompts/`](benchmarks/prompts/README.md) (`SHA256SUMS.txt`); see [docs/BENCHMARKS.md](docs/BENCHMARKS.md#6-reproducing-benchmarks--verification-gates) to reproduce them on your own V100 rig.

> **NEW — Full Volta `sm_70` Support & Deep Optimization for `Mistral 5` (`NemoChonk-Nano-95B-A7B-Preview`, `mistral5` + `mistral5_mtp`)**: Dedicated Volta `sm_70` engine (`src/mistral5/`) for Mistral 5's `40`-layer hybrid architecture (`32×` Gated Delta Product + `8×` Sparse MQA/DSA, `3`-stream Wide Residual, `512`-expert [`top-10`] Latent MoE across all `7` VTQ 1.0 tiers `2.2–5.1bpw`), featuring **zero-stack Volta `HMMA.884` VTQ/DSA/GDP prefill**, **GPU Top-K Sampler + GPU Grammar Bitmask + Lossless Grammar Jump-Forward (`VX_GRAMMAR_JUMP=1`)**, **Zero-Fence `LL8` Direct-PUSH NVLink2 & 128-bit `uint4` 1-Root Reduce-Broadcast collectives**, **automatic Linux IOMMU-aware PCIe P2P / persistent-pool AVX2+F16C host AllReduce**, **CUDA-Graph MTP KV warmup**, **double-buffered pinned S3 offload metadata**, **Tekken v15 (`tekken-num3`)** UTF-8 tokenizer, and **Mistral v15 `[THINK]` & parallel `[TOOL_CALLS]`** OpenAI/Anthropic/Ollama serving. Verified on `4× V100 NVLink` (`4.2bpw`, `300 W` TDP): **`308.14 tok/s`** Default Relaxed (`EN Struct`, `E[τ]=3.46`), **`256.99 tok/s`** EN Struct / **`252.62 tok/s`** EN Code / **`240.68 tok/s`** EN Guided JSON (**100% lossless `T=0.0`**, `+48.6%` Guided), **`250.39 tok/s`** EN Struct / **`230.41 tok/s`** EN Code / **`228.67 tok/s`** KO Code (**100% lossless `T=0.7`**, `+63–84%`), **`165.85–169.31 tok/s`** RAW, **`5,579.0 / 4,839.3 / 4,640.2 tok/s`** (`4K/16K/32K`, **`+30–39%`**) pure prefill, and **`216.99 tok/s`** Guided / **`210.93 tok/s`** Struct on just **`2× V100 Pure PCIe`** (`2.2bpw`, `100%` VRAM, no NVLink) with `vx gpu-kcheck --mode exact|reproducible` PASS (`bit_diffs = 0` all 3 gates; full tables in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#25-mistral-5-nemochonk-nano-95b-a7b-preview-verified-volta-sm_70-benchmarks)).
>
> **`v0.3.9` Highlights (Full AmpereXceed Wave 1–4 Backport + Adaptive Variable Relaxed Acceptance, 7-Mode KV `Q4`+QJL / `KvTier::Ram`, HiCache L2/L3 NVMe, Runtime LoRA, Anthropic API & Volta `m8n8k4` Fused `lm_head+argmax`)**: Adds per-request **Adaptive Variable Relaxed Acceptance (`VX_ADAPTIVE_RELAX=1`)** preserving VoltaXceed's default `relax=0.30/0.10` (`--no-relax` disables) while eliminating high-acceptance static-relax slowdowns (`4× V100` stock `EN Struct` `702.7 →` **`732.1 tok/s +4.2%`**, `KO Struct` **`765.6 tok/s`** [`+43.7` vs `v0.3.8`], `EN Prose` `0` false backoffs; `2× V100 120B` `KO Struct 253.2` / `EN Prose 131.6 tok/s +13.1%`), **Lossless Grammar Jump-Forward (`VX_GRAMMAR_JUMP=1`)** (`4× V100` lossless `EN Schema-Guided JSON` **`467.7 tok/s +21.9%`** vs `v0.3.8`, `KO Guided` median **`487.2 tok/s +19.4%`**, `1× V100` **`244.2 tok/s +13.8%`**), **Suffix Decoding 2.0 (`SharedSuffixPool`)** with strict `--no-reuse` privacy (`+15.8 tok/s` lossless `EN Struct`, **`744.4 tok/s`** `KO Struct`), **DFlash2 Low-VRAM Diet + Volta `m8n8k4` Q4** (`1× V100` VRAM experts **`4,285 → 4,761 +11.1%`**, misses `-25.6%`, `EN Prose +6.3%`, TTFT `352 → 304 ms`), **7-Mode KV (`Q4`+1-bit QJL / `K16V8` / `K8V4`) + Lossless `KvTier::Ram` + `VramBudgetPlan` Rung 1–5**, **HiCache L2 RAM + L3 NVMe (`.vxp`)**, **Anthropic `/v1/messages` + Live Hot-Swap `/v1/models/swap` + Runtime GGUF LoRA (`/v1/lora`) + `--ko-en-penalty` + Top-N-Sigma / Lossless XTC**, **Volta `m8n8k4` Fused `lm_head+argmax`**, and **12-TU No-RDC parallel CUDA builds** — all verified on live V100 hardware with `0` prefill regression (`14,506 / 13,718 tok/s` `4K/16K`), `ctest 11/11`, `gpu-kcheck`, `pf-kcheck`, and `vx-spec check 33/33` ([docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [CHANGELOG.md](CHANGELOG.md)).
>
> **`v0.3.8` Highlights (All-Topology Volta `sm_70` Prefill Wave 1–3 — Up to `+61.6%` Pure-Stock Prefill, `14,531` `pf_hi` / `15,986 tok/s` `32K` `--mode fast` on `4× V100`, `7,818 tok/s` on `120B`)**: Ports a `128×128` XOR-swizzled `HMMA.884` QSA indexer (`pf_idx_c5_gemm_kernel`), register-prefetched 2-stage WY GDN recurrence (`0` stack spill), 2D zero-division `Q8_0` dequantizers + fused `EPI_SILU_DIV4` + `64 MiB` `w_cache` slabs (`512 MiB` margin), 4-stream LPT concurrent `cuBLAS` MoE + 2-stage FLOP-balanced `pipe_gu` overlap + zero-VRAM ping-pong double-buffered MoE (`512 MiB` `w_dn_f16` headroom) + packed 5-slot metadata slab, persistent `TpEpHostStaging` reuse + default-on `VX_PF_LASTDEAD=1` (`Default`/`fast` modes, auto-disabled in `exact`/`lossless`/`reproducible`), VRAM-tiered Volta `ideal_sel` (`960/480/240`), CUDA Graph capture guards, and zero-spill narrow-`M` FP16/F32 dense GEMM kernels (`M <= 16` FP16 & fused `w.alpha+w.beta` `T_F32`). At 100% pure factory stock (`300 W / 877.5 MHz`, zero env overrides), **all 6 canonical topologies × `4K/16K/32K` (18/18 cells)** improve with `100%` identical `next token`: `Qwen4-35B` reaches **`4,247 / 4,721 / 4,451 tok/s`** (`1× PCIe`, `+26.6–38.2%`), **`5,623 / 5,575 / 5,564 tok/s`** (`2× Pure PCIe`, **`+61.6%`** at `4K`), and **`14,531 / 13,756 / 13,525 tok/s`** `pf_hi` (`+16.8–27.4%`) / **`15,082 / 15,986 tok/s`** `--mode fast` (`16K/32K`, `+25.1% / +36.6%`) on `4× NVLink2`; `Qwen3.8-Flash-Next 120B` reaches **`6,702 / 6,534 / 6,178 tok/s`** `pf_hi` (`+9.3–22.7%`) and **`7,818 / 7,639 tok/s`** `--mode fast` (`16K/32K`, `4× NVLink2`, [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [CHANGELOG.md](CHANGELOG.md)).
>
> **`v0.3.7` Highlights (Opt-In Pure-Korean Chat `--lang-guard auto-ko-only|force-ko-only` & Verified English-Specialized `EN-DFlash2-B16` Drafters)**: Adds opt-in `--lang-profile ko` (`--lang-guard auto-ko-only|force-ko-only`) for pure-Korean chat/writing users who want zero unwanted English or foreign-script mixing (ignoring chat-template role headers `system`/`user`/`assistant`/`tool` and auto-disarming on English/code prompts without affecting general/coding users), highlights production quality presets prominently across README & docs ([docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)), and publishes pure-stock (`300 W / 877.5 MHz`) A/B results for English-specialized `DFlash2-B16` drafters (**`806.46 tok/s`** `EN Code` / **`510.36 tok/s`** `+12.0%` `EN Free JSON` on `Qwen4-35B` `4× V100`; **`570.29 tok/s`** `+11.2%` `E[τ] = 13.39` on `Qwen3.8-Flash-Next 120B` `4+1`, [docs/BENCHMARKS.md](docs/BENCHMARKS.md)).
>
> **`v0.3.6` Highlights (Unified `lossless`/`fast` Presets, Global English/Latin `--lang-profile`, Pure-EN 64K Draft Vocabs & Quality Guides)**: Adds one-flag `--mode lossless` (`F32 KV`, zero lossy kernels, lossless `VTQ`/`FITQ` `dense2` + strict `DFlash2`) and `--mode fast` (`pf_hi + pf_far + pf_lastdead + relax`, lifting `4× V100 NVLink` stock `Qwen4 VTQ-5.1bpw` pure prefill to **`12,052.7 tok/s` at `16K` `+13.2%` / `11,703.8 tok/s` at `32K` `+27.9%`**, or **`14,544 / 13,712 / 13,566 tok/s`** with `--pf-far-topk 2 --route-tau 0.13`, `3/3` identical `next token`), individual per-lever CLI/env overrides (`--route-tau`, `--pf-far-topk`, `--pf-far-near`, `--pf-lastdead`, `--repeat-penalty`, `--dry-multiplier`), hardened `--lang-guard auto` + global **`--lang-profile ko-en|en|latin`** (`--lang-guard auto-en|force-en`), pure-English 64K draft vocabularies (`assets/qwen4_en_vocab64k_ids.txt`, `assets/qwen38fn_en_vocab64k_ids.txt`, **`99.86%`** EN coverage, **`14.4×`** fewer English draft OOVs), and bilingual quality setup guides ([docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md) · [docs/PRECISION_MODES.md](docs/PRECISION_MODES.md) · [CHANGELOG.md](CHANGELOG.md)).
>
> **`v0.3.5` Highlights (All-Topology Volta Prefill & Decode Roofline Maximization — `12,442 tok/s` Stock `4K` Prefill, `+105%` `120B` `32K` Prefill & `+42%` `1×16GB` `120B` Decode)**: Adds Volta `HMMA.884` multi-query causal FlashAttention-2 (`pos < 2048`), 2-stage column-decoupled parallel WY GDN recurrence, zero-spill 4-way weight-sharing & fused `Gate+Up+SiLU` Direct-`VTQ` `HMMA.884` MoE prefill kernels (`pf_gemm_vtq_t64_4way_gu_silu_kernel` / `pf_gemm_vtq_t64_4way_kernel`, `0` spills across all 6 VTQ tiers) + SMEM-staged coalesced 128B-line VTQ dequantizer (`1.94×` faster, `631 GB/s` HBM2 output), Sequence-Parallel (`SP`) `TP-EP` prefill with INT8/FP16 host & NVLink collectives and idle-VRAM FP16 dense/HC `cuBLAS` weight caching, `PP` `FP16` host-link wire + `8256`-token pass chunking, `chain7`/`chain6` `VR` offload MTP depth unlocking (`E[τ]` `3.98 → 7.97` on `1×16GB` `120B`), GPU/AVX2 `int64` grammar bitmasks (`+25–40%` schema-guided JSON), and 4-stream `16`-peer-CTA `TP-EP` host-mailbox AllReduce — building on `v0.3.4`'s **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** Direct-`HMMA.884` + AVX2 `int8` runtime, `3-peer` NVLink2 `LL16`, and Dual-GPU `DFlash2-B16` lookahead. See [docs/SHOWCASE_QWEN4_1000TOK_V100.md](docs/SHOWCASE_QWEN4_1000TOK_V100.md), [docs/OPTIMAL_SETUP_GUIDE.md](docs/OPTIMAL_SETUP_GUIDE.md), [docs/BENCHMARKS.md](docs/BENCHMARKS.md), and [CHANGELOG.md](CHANGELOG.md).

---

## Standard Pure Factory-Stock (`300 W` SXM2 / `250 W` PCIe, `877.5 MHz` HBM2) Benchmarks — 6 Canonical Topologies

To keep benchmark maintenance clean and reproducible across releases, VoltaXceed maintains **6 canonical pure factory-stock configurations** (`1× V100-16GB PCIe`, `2× V100-16GB Pure PCIe`, and `4× V100-16GB NVLink 2.0` across **`Qwen4-35B-A3B-KO VTQ-5.1bpw`** and **`Qwen3.8-Flash-Next 120B VTQ-3.4bpw`**). Every cell below is **directly measured at 100% factory stock clocks (`877.5 MHz` HBM2, `<= 1,530 MHz` SM, `300 W` default SXM2 TDP, `ECC DBE = 0`)** using Best-of-3 (excluding warmup): decode columns reflect the verified `v0.3.5` 10-domain `sparkDash` (EN) + `sparkDash-KO` (KO) baseline (`--max-tokens 256 --no-think --no-reuse`, parity-verified on `v0.3.8`), and **Pure Prefill `4K / 16K / 32K`** columns are directly re-measured on **`VoltaXceed v0.3.8`** with zero environment overrides.

> **Mode & Prefill Disclosure**: **100% Lossless** uses `--no-relax` (exact target distribution at both `T = 0.0` and `T = 0.7`). **Default (`T = 0.0`)** uses quality-gated **Adaptive Variable Relaxed Acceptance** (`--relax 0.30, prose=0.10`, `VX_ADAPTIVE_RELAX=1`, non-lossless; automatically bypasses to strict `0.0` on high-acceptance domains). **Pure Prefill** is TTFT-separated via standalone `vx-prefill --opt-in pf_hi` (`4K / 16K / 32K`, zero env overrides); with **`--mode fast`**, `4× NVLink 2.0` stock prefill reaches **`14,517.8 / 15,082.1 / 15,985.7 tok/s`** (`Qwen4-35B`) and **`6,764.3 / 7,817.8 / 7,639.3 tok/s`** (`120B Flash-Next`) with `100%` identical `next token`. Full 10-domain breakdowns (including `v0.3.9` Grammar Jump-Forward, Adaptive Relax, and `1× V100` diet A/B gains) and `KL` quality ladders live in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

| Model (`VTQ 1.0` Tier) | V100 Topology (Stock `300 W` / `877.5 MHz`) | Parallelism & Drafter | **100% Lossless `T=0.0`** (`Peak` · `Code` · `E[τ]`) | **100% Lossless `T=0.7`** (`Peak` · `Code`) | **Default `T=0.0`** (`Peak` · `Code`) | **Pure Prefill `4K / 16K / 32K`** (`v0.3.8`, `--opt-in pf_hi`, `tok/s`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **`Qwen4-35B-A3B-KO`** (`VTQ-5.1bpw`) | **`1× V100-16GB`** (PCIe + DDR4 Offload) | Single (`VR` `VTQ-Direct` + AVX2 `int8`, `DFlash2-B16`) | **`391.55`** (`Code 291.82`, `E[τ] 7.97`) | **`351.90`** (`Code 229.02`) | **`387.74`** (`Code 288.04`) | **`4,246.9` / `4,720.6` / `4,450.8`** |
| **`Qwen4-35B-A3B-KO`** (`VTQ-5.1bpw`) | **`2× V100-16GB`** (Pure PCIe, No NVLink) | `TP-EP-2` (`--stage-link host`, `0` miss, `DFlash2-B16`) | **`530.83`** (`Code 529.51`, `E[τ] 9.11`) | **`470.52`** (`Code 389.19`) | **`531.59`** (`Code 531.14`) | **`5,622.7` / `5,574.7` / `5,564.3`** |
| **`Qwen4-35B-A3B-KO`** (`VTQ-5.1bpw`) | **`4× V100-16GB`** (NVLink 2.0, `64 GB`) | `TP-EP-4` (`0` miss, `DFlash2-B16`) | **`742.02`** (`Code 742.02`, `E[τ] 9.33`) | **`662.74`** (`Code 607.96`) | **`787.69`** (`Code 787.69`) | **`14,530.9` / `13,755.8` / `13,525.0`** |
| **`Qwen3.8-Flash-Next`** (`120B`, `VTQ-3.4bpw`) | **`1× V100-16GB`** (PCIe + DDR4 Offload) | Single (`VR` `VTQ-Direct` + AVX2 `int8`, `mtp.vxd`) | **`178.02`** (`Code 115.50`, `E[τ] 7.97`) | **`168.15`** (`Code 103.15`) | **`179.38`** (`Code 112.78`) | **`1,147.9` / `1,914.8` / `1,876.5`** |
| **`Qwen3.8-Flash-Next`** (`120B`, `VTQ-3.4bpw`) | **`2× V100-16GB`** (Pure PCIe, No NVLink) | `PP-2` (`--stage-link host` `VTQ-Direct` + AVX2 `int8`, `mtp.vxd`) | **`271.43`** (`Code 179.42`, `E[τ] 7.15`) | **`248.68`** (`Code 188.55`) | **`257.35`** (`Code 183.73`) | **`1,503.0` / `2,541.3` / `2,755.2`** |
| **`Qwen3.8-Flash-Next`** (`120B`, `VTQ-3.4bpw`) | **`4× V100-16GB`** (NVLink 2.0, `64 GB`) | `TP-EP-4` (`0` miss, `100%` All-VRAM + `mtp.vxd`) | **`405.07`** (`Code 344.93`, `E[τ] 7.50`) | **`382.58`** (`Code 346.52`) | **`403.31`** (`Code 377.70`) | **`6,702.4` / `6,533.6` / `6,178.0`** |

*(Why `VTQ-3.4bpw` for `Qwen3.8-Flash-Next 120B`? At `55.05 GB` core / `3.50` effective bpw, `VTQ-3.4bpw` is the highest-precision `VTQ 1.0` tier that fits `100%` All-VRAM on `4× 16 GB` [`64 GB`] V100 rigs with `0` expert misses and generous `f16` KV headroom while streaming cleanly over `1×` / `2×` PCIe.)*

### Supported Special & Heterogeneous Volta Topologies
Beyond the 6 canonical configurations maintained above, `VoltaXceed`'s `--stages auto` planner and 3-tier `VRAM ↔ Pinned RAM ↔ SSD` runtime natively support diverse single-card, mixed-VRAM, odd-GPU, and hybrid Volta layouts (see **[docs/OPTIMAL_SETUP_GUIDE.md](docs/OPTIMAL_SETUP_GUIDE.md)** and **[profiles/volta/README.md](profiles/volta/README.md)** for copy-paste launch flags):
- **Single-Card Large / Compact Volta**: `1× V100-32GB` (`100%` All-VRAM `Qwen4 VTQ-4.5/5.1bpw` up to `128K` context) and `Titan V 12GB` (`VR` offload or compact `VTQ-2.2bpw`).
- **Asymmetric Mixed-VRAM PCIe**: `16 + 32 GB` (`48 GB` L1-balanced `PP-2`) and `16 + 16 + 32 GB` (`64 GB` All-VRAM `PP-3`, `0` expert misses on `Qwen3.8-Flash-Next 3.4bpw`).
- **Odd-Count (`3×`) & Cross-NUMA (`SYS`) Multi-GPU**: `3× V100` **Pure `EP-3`** (`--parallel tp_ep`, replicated dense layers + 3-way sharded routed experts when `16 % 3 != 0`), `2+1` (`2× TP-EP-2` Target + `1×` Dedicated `DFlash2-B16`), and `4×` Cross-NUMA `SYS` PCIe.
- **`5×` & `6×` Hybrid, Dedicated-Drafter & Multi-Replica Layouts**: `1+4 NVLink Hybrid` (`1×` PCIe `PP` prefix + `4×` NVLink2 `TP-EP-4` suffix, including `Prefix-S3` for `82.7 GB` `5.1bpw` on `80 GB` VRAM), `4+1` (`4×` Target + `1×` Dedicated `DFlash2-B16` / `DMTP-v4`), **`4+2` Dual-Drafter Lookahead** ([1,002.26 tok/s Showcase](docs/SHOWCASE_QWEN4_1000TOK_V100.md)), and Multi-Replica Serving (`2× TP-EP-2` on `4×` GPUs or `2× [TP-EP-2 + DFlash2]` on `6×` GPUs via `--stages "0,1;2,3"`).
- **3-Tier `VRAM + Pinned RAM + NVMe SSD` (`VRS`)**: Direct `O_DIRECT` + `io_uring` asynchronous SSD expert/PLE streaming (`vx-tier`) when host RAM is smaller than full `Q8_0` / `BF16` (`251 GB`) model weights.

### Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`, `mistral5` + `mistral5_mtp`) Verified Volta `sm_70` Summary
Directly measured on Tesla `V100-SXM2-16GB` (`300.00 W` factory TDP, `volta-doctor` `877–1080 MHz` HBM2, `ECC DBE = 0`, Best-of-3 excluding warmup on standard `sparkDash` / `sparkDash-KO`; full 10-domain tables in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md#25-mistral-5-nemochonk-nano-95b-a7b-preview-verified-volta-sm_70-benchmarks)**):

| Topology (`VTQ 1.0` Tier) | Residency & Parallelism | **RAW `T=0.0`** (`tok/s`) | **100% Lossless MTP `T=0.0`** (`Peak` · `Code` · `Guided`) | **100% Lossless MTP `T=0.7`** (`top_k=40, top_p=0.95`) | **Default Relaxed `T=0.0`** (`Peak` · `Code`) | **Pure Prefill `4K / 16K / 32K`** (`vx-prefill`, `tok/s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`1× V100-16GB` PCIe** (`4.2bpw`, Quality) | `S3` Offload (`23.3%` VRAM) | `8.49` | `7.85` (`E[τ] 2.33`, `64/64` exact) | — | — | **`546.8`** (`4K`) |
| **`1× V100-16GB` PCIe** (`2.2bpw`) | `S3` Offload (`45.5%` VRAM) | `20.11` | `17.43` (`E[τ] 2.17`, `en_paris`) | — | — | **`1,162.0`** (`4K`) |
| **`2× V100-16GB` Pure PCIe** (`4.2bpw`, Quality) | `TP-EP-2` `S3` Offload (`56.0%` VRAM) | `18.92` | `18.79` (`E[τ] 2.33`, `64/64` exact) | — | — | **`1,036.6`** (`4K`) |
| **`2× V100-16GB` Pure PCIe** (`2.2bpw`) | `TP-EP-2` (`100%` VRAM, `uint4` P2P, `graph=on`) | `133.81` | **`216.99`** (`Struct 210.93`, `Code 206.17`) | **`175.85`** (`Code 159.94`, `E[τ] 3.28`) | **`225.62`** (`Code 189.98`) | **`2,821.6` / `2,637.6` / `2,493.2`** |
| **`4× V100-16GB` NVLink 2.0** (`4.2bpw`) | `TP-EP-4` (`100%` VRAM, `LL8` NVLink) | `169.31` *(Struct `165.85`)* | **`256.99`** (`Code 252.62`, `Guided 240.68`) | **`250.39`** (`Code 230.41`, `KO Code 228.67`) | **`308.14`** (`Code 280.66`, `E[τ] 3.46`) | **`5,579.0` / `4,839.3` / `4,640.2`** |
| **`6× V100-16GB`** (`5.1bpw`) | `TP-EP-6` (`100%` VRAM, 1-Root `uint4` RB) | `121.07` *(Struct `120.27`)* | **`149.37`** (`Code 131.25`, `Guided 123.64`) | **`124.26`** (`Struct 124.16`, `Code 116.76`) | **`161.53`** (`Code 152.64`, `E[τ] 3.64`) | **`2,764.5` / `2,652.6` / `2,586.8`** |

---

## Optimal Real-World Setup Cheat-Sheet (`sm_70` V100)

Choosing the right codec (`VTQ` vs `FITQ`), parallelism (`TP-EP` vs `PP` vs Multi-Replica), and drafter for your exact V100 rig makes a **`1.3×–2.3×` difference** in real-world throughput:

| V100 Hardware | Best `Qwen4-35B-A3B` Pick | Best `Qwen3.8-Flash-Next` (`120B`) Pick | Key Topology & Parallelism Rule |
| :--- | :--- | :--- | :--- |
| **`1× V100-16GB`** *(PCIe/SXM2)* | `qwen4-vtq-5.1bpw` / `qwen4-4.2bpw` (`AVX2 int8` offload) or `qwen4-vtq-2.2bpw` (`0`-miss VRAM) | `flash-vtq-3.4bpw` or `flash-3.4bpw` (`AVX2 int8` offload, `>= 96 GB` RAM) | Both `VTQ` and `FITQ` run 8-wide `AVX2 int8` CPU expert lanes in parallel with PCIe; `4.2bpw` / `2.2bpw` keep more experts in `16 GB` VRAM. |
| **`1× V100-32GB`** | **`qwen4-vtq-4.5bpw`** (`128K` KV) or **`qwen4-vtq-5.1bpw`** | `flash-vtq-3.4bpw` (`AVX2 int8` offload) | `100%` All-VRAM `VTQ` Direct-`HMMA.884` + co-resident `DFlash2-B16` (`--stages 0 --lang-guard auto`). |
| **`2× V100-16GB`** *(Pure PCIe **or** NVLink2)* | **`qwen4-vtq-5.1bpw`** (`--stages 0,1 --parallel tp_ep`) | `flash-vtq-3.4bpw` (`PP-2` offload) or `flash-vtq-2.2bpw` (`48 GB`: `16+32G`) | **Even on pure PCIe without NVLink**, run `Qwen4-35B` with **`--stages 0,1 --parallel tp_ep` + `DFlash2-B16`** (much faster than `PP-2`!). |
| **`4× V100-16GB`** *(64 GB NVLink2)* | **`qwen4-vtq-5.1bpw`** (`C=1`: `TP-EP-4`; `C=8+`: `--stages "0,1;2,3"`) | **`flash-vtq-3.4bpw`** (`55.05 GB` core, `0` miss, `TP-EP-4`) | Stay inside the **`100%` static VRAM cliff** (`3.4bpw` `0`-miss beats `3.7bpw` `98%`-VRAM by `+35%` on `64 GB`). |
| **`6× V100-16GB`** *(96 GB NVLink2)* | **`qwen4-vtq-5.1bpw`**: **`4+2`** ([1,002.26 tok/s Showcase](docs/SHOWCASE_QWEN4_1000TOK_V100.md)) | **`flash-vtq-5.1bpw`** (`82.7 GB` core, `100%` All-VRAM) | `4× TP-EP-4` Target (`--stages 0,1,2,3 --parallel tp_ep`) + `2×` Dual `DFlash2-B16` (`VX_DFLASH2_DEVICE=4 VX_DFLASH2_DEVICE2=5`). |

- **Full Copy-Paste Templates (`1×..6×` PCIe/NVLink), Acceptance/Temperature Recipes, NUMA Core Rules & `volta-doctor` Clock-Tuning Checklist**: **[docs/OPTIMAL_SETUP_GUIDE.md](docs/OPTIMAL_SETUP_GUIDE.md)**

---

## Quickstart

### 1. Build (Linux `x86_64`, CUDA 12.8 / 12.9, GCC 13–14)
```bash
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-volta -j
```
*(No GPU? Build host-only with `-DVX_CUDA=OFF` to run `ctest`, `vx sim`, `vx inspect`, and `vx plan --cards ...`.)*

### 2. Pick a Companion Quantized Model
- **Qwen4-35B-A3B (`Hugging Face: karwin7664`, embedded official Dec 7 MTP `e45bb95` + `DFlash2-B16` + community GGUFs)**:
  - **VTQ 1.0 Volta Tensor Quant (`2.2 → 5.1 bpw`, standalone encoder: [wjsghk7664/VTQ](https://github.com/wjsghk7664/VTQ))**: [VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw), [4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw), [4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw), [3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.7bpw), [3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.4bpw), [2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.8bpw), and [2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw) (`vx pull qwen4-vtq-5.1bpw`).
  - **Block-16 Speculative Drafters**: [Qwen4-35B-A3B-KO-DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) (`vx pull qwen4-dflash2-b16`, `790 MB`, recommended), [Qwen4-35B-A3B-KO-DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16) (`vx pull qwen4-dmtp-b16`), and [Qwen4-35B-A3B-KO-DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4) (`vx pull qwen4-dmtp-v4`).
  - **FITQ-128 & Full `Q8_0` Standard GGUF**: [VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw) (`vx pull qwen4-4.2bpw`), [FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw), [FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw), and [VX-Qwen4-35B-A3B-KO-Q8_0](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0) (`38.13 GB` core).
- **Qwen3.8-Flash-Next (`120B MoE`, `Hugging Face: karwin7664`, bundled `mtp.vxd`)**:
  - **VTQ 1.0 Volta Tensor Quant (`2.2 → 5.1 bpw`)**: [VX-P6-Uncensored-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw) (`vx pull flash-vtq-3.4bpw`, **`55.05 GB` `64 GB` All-VRAM & `1×/2×` PCIe canonical baseline**), [VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-5.1bpw) (`96 GB`), [VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.2bpw) (`80 GB` `1+4` Hybrid), and [VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.2bpw) (`48 GB` All-VRAM).
  - **FITQ-128 & Compact `NL3`**: [VX-P6-Uncensored-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) (`vx pull flash-3.4bpw`), [VX-P6-Uncensored-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256) (`55.5 GB`), and [VX-P6-Uncensored-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS) (`46.5 GB`); full catalog in [docs/MODELS.md](docs/MODELS.md).

### 3. Pull, Inspect, Chat, or Serve
```bash
# Pull a curated quantized model (resumable + SHA-256 verified) and inspect public VX_* env vars
./build-volta/vx pull --list
./build-volta/vx pull qwen4-vtq-5.1bpw --dir ./models/qwen4-vtq51 --yes
./build-volta/vx env

# Check detected V100 GPUs and 3-tier memory plan
./build-volta/vx probe
./build-volta/vx plan ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf --notice

# Interactive terminal chat (strict lossless greedy requires --temperature 0 --no-relax; --lang-guard auto for Qwen4 KO/EN)
./build-volta/vx chat /path/to/model-00001.gguf --stages auto --lang-guard auto --temperature 0 --no-relax

# OpenAI & Ollama-compatible HTTP server on 127.0.0.1:8080 (with /metrics and streaming tool calls)
./build-volta/vx serve /path/to/model-00001.gguf --stages auto --lang-guard auto \
  --temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05 --host 127.0.0.1 --port 8080

# [Opt-In] Pure-Korean chat (blocks English & foreign leaks on pure-Korean prompts; auto-disarms on code/EN): --lang-guard auto-ko-only
# [Opt-In] Global English-only (blocks Hangul/CJK leaks + auto-selects pure-EN 64K draft vocab): --lang-guard auto-en
```

> **Output Quality Guide**: To eliminate foreign-script mixing, unwanted English mixing in Korean chat, or garbled/coined words, see **[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)** for recommended sampler settings (`--temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05`, `repetition_penalty=1.0`, optional `--dry-multiplier 0.6`) and task-matched `--lang-guard` profiles (`auto` / `auto-ko-only` / `force-ko-only` / `auto-en`).

---

## Documentation Map

| Document | Contents |
|---|---|
| **[docs/SHOWCASE_QWEN4_1000TOK_V100.md](docs/SHOWCASE_QWEN4_1000TOK_V100.md)** | `6× V100` (`4+2`) `VTQ-5.1bpw` `1,002.26 tok/s` single-stream (`886.28` strict lossless, `804.50` `T=0.7` lossless) & `10,148.6 tok/s` `4K` pure prefill showcase + `300 W` factory-stock baseline + reproduction |
| **[docs/OPTIMAL_SETUP_GUIDE.md](docs/OPTIMAL_SETUP_GUIDE.md)** | Real-world V100 optimal combination guide (`1×–6×` PCIe & NVLink matrices, `VTQ` vs `FITQ`, `TP-EP-2` vs `PP-2`, `4+2` vs Dual-Replica, sampling recipes & system tuning) |
| **[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)** | Output quality setup guide: preventing foreign-script mixing (CJK/Kana/Cyrillic/Vietnamese) and coined/garbled words (`--lang-guard`, `min_p`/`top_k`/`dry_multiplier`, BPW tiers & client settings) |
| **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** | Maintained 6-configuration pure-stock (`300 W` / `877.5 MHz`) `VTQ 1.0` full 10-domain & `4K/16K/32K` prefill benchmarks, supported special topologies, large-sample `KL` 95% CIs, and reproduction gates |
| **[benchmarks/prompts/README.md](benchmarks/prompts/README.md)** | Committed `.tok` / `.json` benchmark prompt suites, `SHA256SUMS.txt`, and `gen_long_ctx.py` |
| **[docs/MODELS.md](docs/MODELS.md)** | Complete Qwen3.8-Flash-Next & Qwen4-35B-A3B model/drafter catalog (`VTQ`, `FITQ`, `NL3`, `NL4`, `T4..Q8_0`, `@embedded`, `mtp.vxd`, `DFlash2-B16`, `DMTP`), 3-tier memory, and `vx fetch-mtp` |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default|reproducible|exact`, Strict vs Relax acceptance rules, default-on vs opt-in lossy items with measured `sm_70` KL, and certified exact kernel coverage |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | Full build instructions, CLI command reference, `--lang-guard`, HTTP loopback security, key flags, and all 75 supported public `VX_*` environment variables |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | Internal engine design, 3-tier moving market, Volta `sm_70` kernel architecture, directory map, and candid codebase scale / modularization roadmap |
| **[CHANGELOG.md](CHANGELOG.md)** · **[SECURITY.md](SECURITY.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** | Release history (`v0.3.8`), security policy, and contributor guidelines |

## License
MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Companion models on Hugging Face follow each upstream model's license (with the full `LICENSE` text included in every repo): **Qwen4-35B-A3B** derivatives are released under **Apache-2.0**, and **Qwen3.8-Flash-Next** derivatives are released under the **Qwen Community License 1.0**.
