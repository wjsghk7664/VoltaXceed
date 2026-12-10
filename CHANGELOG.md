# Changelog

All notable changes to **VoltaXceed** (dedicated NVIDIA Volta `sm_70` inference engine for **`qwen4exp`-family MoE models**: **Qwen3.8-Flash-Next** and **Qwen4-35B-A3B**) are documented in this file.

---

## [0.3.0] - 2026-12-10

### Volta `sm_70` Backport, `128K` Vocab, Batched `DFlash2` `T>0`, S4 Prefill `11.5K tok/s` & Practical `4.2/5.1bpw` Benchmarks (PRs #18–#21)
- **Safety, `2× NVLink` `ss4`, Single-GPU All-VRAM Spec & Build Cleanup (PR #18)**:
  - Fixed `2× NVLink` `TP-2+EP-2` `ss4` all-reduce synchronization, single-GPU all-VRAM speculative execution, CUDA probe / host-staging safety guards, and `-DVX_WERROR=ON` clean compilation.
- **`R=1` Decode Fusions, VRAM PLE, `FITQ-SP` cuBLAS MoE & S4 FP16 Glue (PR #19 + `pf_engine.cuh` `sub <= 4096` Fix)**:
  - Backported `R=1` dense/MoE decode fusions, optional VRAM-resident PLE placement, `FITQ-SP` cuBLAS MoE prefill, and S4 FP16 glue (`src/prefill/tpep_pf_ops.cu`), pushing `4× V100 NVLink` `Qwen4 4.2bpw` S4 `4K` prefill from `4,540 → 6,163.2 tok/s` (`def hi+lo`, **`+35.8%`**) and **`6,190 → 11,552.9 tok/s`** (`--opt-in pf_hi`, **`+86.6%`**).
  - Fixed a multi-GPU `--opt-in pf_hi` server fault (`prefill: sub-chunk 8192 outside 1..4128` when free VRAM `>= 7 GiB`) by clamping auto-sized `TP+EP` `cfg.sub` and `pick_chunk_sub()` candidates to `<= 4096` (`src/prefill/pf_engine.cuh`).
- **`128K` Bilingual Compact Vocab, Batched `DFlash2` `T>0`, Grammar-Guided `vx bench` & Sliced Top-K (PR #20)**:
  - Added bundled `128K` EN/KO compact draft vocabularies (`assets/qwen4_enko_vocab128k_ids.txt`, `assets/qwen38fn_enko_vocab128k_ids.txt`) with CWD + executable-relative + `share/voltaxceed/assets/` auto-discovery, auto-skip of `@embedded` MTP when standalone `DFlash2` is active (enabling `Qwen4 5.1bpw` `DFlash2` to fit in `2× 16 GB` V100), batched `DFlash2` `T>0` lossless sampling verification, sliced top-k (`src/spec/topk_sliced.cuh`), and `vx bench --set` `json_schema` / `grammar` / `json_object` + Best-of-N GOLD summary support alongside committed `sparkdash/` & `sparkdash_ko/` standard prompt suites.
- **Verified `v0.3.0` Practical `4.2bpw` & `5.1bpw` V100 Benchmarks (`sparkDash` / `sparkDash-KO`, `--no-relax` 100% Lossless, `ECC DBE = 0`, `CTest 11/11 PASS`; see `docs/BENCHMARKS.md §5.6`)**:
  - **`Qwen4-35B-A3B` (`4.2bpw` / `5.1bpw`)**: `2× NVLink` Raw `152.6 / 154.4` · `DFlash2 128K` **`587.0 / 585.3 tok/s`** (`T=0.0`, `E[τ]=7.97`, breaking past the `2× 900 GB/s` R=1 HBM wall at `102.9% / 106.7%` eqBW) · `T=0.7` **`498.3 / 543.3`**; `4+0 NVLink` Raw `174.7 / 172.1` · `DFlash2` **`700.1 / 686.6`** (`C=16`: **`825.0 / 812.0 tok/s`**) · `DMTP-v4` EN Prose **`334.1`**; `4+1 NVLink` `DFlash2` **`727.3 / 722.2 tok/s`** (`T=0.0`, `4.16×–4.20×` over Raw, EN Code `5.1bpw` **`631.1`**) · `DMTP-v4` EN Prose **`359.6`** / KO JSON Free **`536.8 tok/s`**; `4× NVLink` S4 `4K/16K/32K` `def` **`6,163 / 4,823 / 4,325`** & `pf_hi` **`11,553 / 9,360 / 8,212 tok/s`** (`4.2bpw`).
  - **`Qwen3.8-Flash-Next` (`P6-Uncensored` `4.2bpw` / `5.1bpw`)**: Flagship `1 + 4× V100 NVLink Hybrid` (`5×16G`, **100% ALL-VRAM `0` misses**) `4.2bpw` Raw **`113.16 tok/s`** (`102.7%` of `s7` HW floor, `+86.4%` vs `PP-4`) · TP-4 Sharded MTP **`434.33 tok/s`** (`T=0.0`, `E[τ]=10.62`, `+84.0%` vs `PP-4`, `T=0.7` **`342.68`**) · S4 `16K` `2,733` (`def`) / **`3,852 tok/s`** (`pf_hi`); `5× V100 PP-5` `5.1bpw` Raw **`64.41`** · MTP **`239.29 tok/s`** (`T=0.0`, `E[τ]=3.92`) / **`227.47`** (`T=0.7`).

### 한국어 요약 (`v0.3.0` — PR #18~#21 Volta `sm_70` 백포트 · `128K` 보캡 · S4 `11.5K tok/s` · 실사용 `4.2/5.1bpw` 실측)
- **안전성·`2× NVLink`·`R=1` 융합·`FITQ-SP` cuBLAS MoE 프리필 및 `pf_hi` P0 수정 (PR #18–#19 & `pf_engine.cuh`)**:
  - `2× NVLink` `ss4`, 단일 GPU 올-VRAM 투기 디코딩, `R=1` 디코드 융합·VRAM PLE·`FITQ-SP` cuBLAS MoE 프리필·S4 FP16 글루를 백포트해 `4× NVLink` `Qwen4 4.2bpw` S4 `4K` 프리필을 `def hi+lo` **`6,163.2 tok/s`**(`+35.8%`), `--opt-in pf_hi` **`11,552.9 tok/s`**(`+86.6%`)로 끌어올렸습니다.
  - 여유 VRAM `≥ 7 GiB` 환경에서 `--opt-in pf_hi` 실행 시 `sub-chunk 8192 outside 1..4128`로 서버가 `503` 장애를 일으키던 P0 버그를 `src/prefill/pf_engine.cuh`에서 자동 `sub <= 4096` 클램프로 수정했습니다.
- **`128K` 한/영 보캡 자동탐지 · 배치 `DFlash2` `T>0` · 문법 가이드 `vx bench` · Sliced Top-K (PR #20)**:
  - `128K` 한/영 공용 보캡(`assets/qwen4_enko_vocab128k_ids.txt`, `assets/qwen38fn_enko_vocab128k_ids.txt`) 실행파일 상대경로 자동탐지, 단독 `DFlash2` 시 내장 MTP 자동 생략(`2×16G` `Qwen4 5.1bpw` 수용), 배치 `DFlash2` `T>0` 무손실 검증, `vx bench` `json_schema`/`grammar` + 워밍업 제외 Best-of-N GOLD 요약 및 표준 `sparkdash`/`sparkdash_ko` 프롬프트 세트를 추가했습니다.
- **실사용 `4.2bpw` / `5.1bpw` V100 최종 실측 (`sparkDash` / `sparkDash-KO`, `--no-relax` 100% 무손실, `ECC DBE = 0`, `CTest 11/11 PASS`, 상세 `docs/BENCHMARKS.md §5.6`)**:
  - **`Qwen4-35B-A3B` (`4.2 / 5.1bpw`)**: `2× NVLink` `DFlash2` **`587.0 / 585.3 tok/s`** (`T=0.0`, `E[τ]=7.97`, `2×900 GB/s` 단일토큰 HBM 장벽 돌파 `102.9%/106.7%` eqBW) · `T=0.7` **`498.3 / 543.3`**; `4+0 NVLink` `DFlash2` **`700.1 / 686.6`** (`C=16` **`825.0 / 812.0 tok/s`**); `4+1 NVLink` `DFlash2` **`727.3 / 722.2 tok/s`** (Raw 대비 `4.16×~4.20×`, `5.1bpw` EN Code **`631.1`**) · `DMTP-v4` EN Prose **`359.6`** / KO JSON Free **`536.8 tok/s`**; `4× NVLink` S4 `4K/16K/32K` `pf_hi` **`11,553 / 9,360 / 8,212 tok/s`**.
  - **`Qwen3.8-Flash-Next` (`P6-Uncensored` `4.2 / 5.1bpw`)**: 주력 `1+4 NVLink Hybrid`(`5×16G`, **100% ALL-VRAM 미스 0**) `4.2bpw` Raw **`113.16 tok/s`**(`s7` 하드웨어 하한 `102.7%`) · TP-4 Sharded MTP **`434.33 tok/s`**(`T=0.0`, `E[τ]=10.62`, `PP-4` 대비 `+84.0%`, `T=0.7` **`342.68`**) · S4 `16K` `pf_hi` **`3,852 tok/s`**; `5× PP-5` `5.1bpw` Raw **`64.41`** · MTP **`239.29 tok/s`** (`T=0.0`) / **`227.47`** (`T=0.7`).

---

## [0.2.0] - 2026-12-10

### Wave 1–5 Volta `sm_70` Physical-Limit Kernels, Async Tree/Batched DMTP, Serving/CLI UX & Release Packaging (PRs #12–#16)
- **Volta `sm_70` Dense `Q8S` Lane-Repack (`99.1%` of `900 GB/s` HBM2 Peak), Zero-Spill `L1X TC2`, Single-Wave `HC R=1` & Fused `GDN` (PR #13)**:
  - Added global dense `Q8S` lane-repacked GEMV (`Dec<T_Q8S>`, `VX_DENSE_Q8S=1`, `STACK:0 LOCAL:0`, `0/0` bit diffs vs `Q8_0`), saturating stock `877.5 MHz` V100 HBM2 at **`892 GB/s` (`99.1%` of `900 GB/s` theoretical peak, `100.7%` of `886 GB/s` pure `LDG.E.128` RO, `109.2%` of `817 GB/s` STREAM)**.
  - Eliminated register spills in `l1x_q8_tc2_kernel`, introduced single-wave `hc_q8s_r1` and bit-exact fused `gdn_step_w8_norm` (`0.00e+00`), and fixed `TP+EP` startup serialization (`220 s → <1 s`).
- **Split-Plane Zero-SMEM `FITQ-SP` MoE (`STACK:0 SHARED:0 LOCAL:0`), 1-Wave `nb=5` Down (`ff=640`), Inline `w.shg` & Verified-NVLink `LL16` AllReduce (PR #14)**:
  - Replaced shared-memory FITQ routed-expert kernels with zero-SMEM split-plane `FITQ-SP` (`VX_FITQ_SP=1`, `0.00e+00` bit-exact), cutting live MoE expert kernel time `-22.1%` (`Qwen4 4.5bpw R=1`), `-24.6%` (`Qwen4 2.2bpw 1×16G R=1`), and `-36.6%` (`Flash-Next 3.4bpw R=1`), reaching **`~549 GB/s/rank` live effective HBM2 BW** across 48 layers of `Flash-Next 3.4bpw R=8` (`67.2%` of STREAM / `61.0%` of `900 GB/s` peak including FWHT-128 decode, SwiGLU, routing, and 96 launches).
  - Added 1-wave `nb=5` down kernel for `ff=640`, fused `w.shg` inline inside `fused_rp_v2_kernel`, and added verified-NVLink `LL16` AllReduce (`VX_TP_LL16=1`) for low-latency `TP+EP` decode windows.
- **Async Tree & Joint-Knapsack Batched DMTP, `HALF_M` Q8_0 MMA64, Online `DmtpBucketEwma` & `4+0` Co-Resident Direct HBM2 D2D (PR #15)**:
  - Added `HALF_M` (`M <= 8`) Q8_0 MMA64 + SwiGLU kernels, 16-slot async worker ring + Fast Path B multi-slot `on_commit` (`avg_main_commit_ms -60%`), tree-aware early L45 gather + Free-Slot Top-2 sibling branching (`VX_DMTP_TREE=1`), online spike-winsorized `DmtpBucketEwma` (`VX_DMTP_EWMA=1`) with strictly monotone `bucket_rows_ms`, joint shared-bucket knapsack + CUDA-Graphed trimmed-`M_score` batched DMTP, direct HBM2 D2D tap staging for `4+0` co-resident DMTP (`VX_DMTP_D2D=1`, zero extra GPU), and opt-in `VX_DFLASH2_ZFULL=1` (default `0`).
- **OpenAI/Ollama Serving UX, `vx pull`, `vx env`, Shared CLI Parsers, `Dockerfile` & Automated CI/Release Pipelines (PR #12 & PR #16)**:
  - Added incremental SSE streaming OpenAI `tool_calls` (with JSON fallback and GBNF support), `<think>` reasoning-block alignment without prefill assumptions, Prometheus `/metrics` endpoint, `vx pull` (`--list`, resumable downloads, SHA-256 verification), `vx env [--json FILE|-]` backed by a central 50-variable `vx::kPublicEnvVars` registry (redacting `VX_API_KEY`, cross-checked against `docs/CLI_AND_ENV.md` in `vx-plan-fixture` PASS 27), shared `src/core/parse_util.h`, multi-stage Volta `Dockerfile`, ASan+UBSan & Volta `sm_70` CUDA 12.9 CI jobs (`CTest 11/11`), and tag-triggered `.github/workflows/release.yml` artifact packaging.
- **Final Verified `v0.2.0` V100 Throughput Progression (`ECC DBE = 0`, `vx gpu-kcheck` `0 failure(s)` Across All 38 Formats; see `docs/BENCHMARKS.md §5.5`)**:
  - **`Qwen4 FITQ-2.2bpw` (`1×16G`, 100% Pure Stock `877.5 MHz`)**: `S1` **`121.88 tok/s`** (`+34.8%` vs `v0.1.7` `90.44`; `393 GB/s` = `48.2%` STREAM / `43.7%` peak across ~560 small-tensor launches/tok), `@embedded` Strict **`148.29 tok/s`** (`+31.9%`), Relax `0.30` **`216.10 tok/s`** (`+62.1%`).
  - **`Qwen4 FITQ-4.5bpw` (`4×16G NVLink`, Server B)**: `S1` **`174.07 tok/s`** (`--bench 64`: `175.81`), Steady `R=4` **`576.05`** / `R=8` **`814.34 tok/s`** (`+48.3%` vs PR #12), `@embedded` `bench12` Strict **`237.26`** / Relax **`328.54 tok/s`** (`+28.4%`), `4+1 DMTP-v4` `bench12` Strict **`289.39`** (`+13.8%`) / Relax **`318.25 tok/s`** (`+18.0%`), `4+0` Co-resident `d2d=1` Relax **`317.73 tok/s`** (`p00..05`), Batched `4+1` `N=2 R=8` **`488.8`** / `N=2` Repro Strict **`259.6`** (bit-identical) / `N=4 R=16` **`648.4 tok/s`**.
  - **`Flash-Next FITQ-3.4bpw` (`4×16G NVLink`, Server B)**: Steady `R=1` **`121.08`** (`+10.9%`), `R=4` **`390.95`** (`+13.2%`), `R=8` **`507.18 tok/s`** (`+18.1%`, expert kernels `-31.3%`).

### 한국어 요약 (`v0.2.0` — PR #12~#16 Volta `sm_70` 물리 한계 커널 · 비동기 트리/배치 DMTP · UX/릴리스 자동화)
- **전역 밀집 `Q8S` 리팩(`99.1%` 물리 한계 달성)·무공유메모리 `FITQ-SP`·NVLink `LL16` (PR #13–#14)**:
  - 순수 스톡 `877.5 MHz` V100에서 전역 밀집 `Q8S` 리팩 GEMV(`VX_DENSE_Q8S=1`, `0/0` 비트 차이)가 **`892 GB/s`(이론 HBM2 한계 `900 GB/s`의 `99.1%`, STREAM `817 GB/s`의 `109.2%`)**를 달성했고, 무스필 `L1X TC2`·단일 웨이브 `HC R=1`·비트 동일 융합 `gdn_step_w8_norm` 및 `TP+EP` 기동 직렬화 해소(`220 s → <1 s`)를 적용.
  - 분할평면 무공유메모리 `FITQ-SP`(`STACK:0 SHARED:0 LOCAL:0`, `VX_FITQ_SP=1`)·`nb=5` 다운(`ff=640`)·인라인 `w.shg` 융합·검증 NVLink `LL16` AllReduce(`VX_TP_LL16=1`)로 실측 MoE 커널 시간을 `-22.1%~-36.6%` 단축(`Flash-Next 3.4bpw R=8` 48레이어 실효 HBM2 `~549 GB/s/rank` = STREAM `67.2%` / 피크 `61.0%`).
- **비동기 트리·조인트 배낭 배치 DMTP 및 `4+0` 공존 직접 HBM2 D2D (PR #15)**:
  - `HALF_M` Q8_0 MMA64, 16-슬롯 비동기 링 + Fast Path B(`avg_main_commit_ms -60%`), 여유 슬롯 Top-2 형제 분기(`VX_DMTP_TREE=1`), 스파이크 완충 온라인 `DmtpBucketEwma`(`VX_DMTP_EWMA=1`), 공유 버킷 조인트 배낭 배치 DMTP, 보조 GPU 없는 `4+0` 공존 직접 HBM2 D2D(`VX_DMTP_D2D=1`, `317.73 tok/s`)를 구현.
- **서빙 UX · `vx pull` · `vx env` · CI/릴리스 자동화 (PR #12 & PR #16)**:
  - 스트리밍 OpenAI `tool_calls`, `<think>` 정렬, Prometheus `/metrics`, 큐레이션 모델 다운로드 `vx pull`, 50종 공식 환경변수 레지스트리 `vx env [--json -]`(`VX_API_KEY` 자동 마스킹 + `vx-plan-fixture` PASS 27 문서 정합성 검증), 공용 CLI 파서(`src/core/parse_util.h`), `Dockerfile`, ASan+UBSan·Volta `sm_70` CI(`CTest 11/11`) 및 태그 기반 `.github/workflows/release.yml` 릴리스 아티팩트 자동 빌드를 완비.
- **`v0.2.0` 실기 V100 최종 성능 (`ECC DBE = 0`, 38종 포맷 `vx gpu-kcheck` `0 failure(s)`, 상세 `docs/BENCHMARKS.md §5.5`)**:
  - **순수 스톡 `877.5 MHz` `1×16G` `Qwen4 FITQ-2.2bpw`**: `S1` **`121.88 tok/s`**(`+34.8%`, `393 GB/s` = STREAM `48.2%` / 피크 `43.7%`), `@emb` Strict **`148.29`**(`+31.9%`), Relax **`216.10 tok/s`**(`+62.1%`).
  - **`4×16G NVLink` `Qwen4 FITQ-4.5bpw` (Server B)**: `S1` **`174.07`**(`--bench 64`: `175.81`), `R=4` **`576.05`** / `R=8` **`814.34 tok/s`**(`+48.3%`), `@emb` `bench12` Strict **`237.26`** / Relax **`328.54 tok/s`**, `4+1 DMTP-v4` `bench12` Strict **`289.39`** / Relax **`318.25 tok/s`**, 배치 `4+1` `N=2 R=8` **`488.8`** / `N=2` Repro Strict **`259.6`** / `N=4 R=16` **`648.4 tok/s`**.
  - **`4×16G NVLink` `Flash-Next FITQ-3.4bpw` (Server B)**: `R=1` **`121.08`**(`+10.9%`), `R=4` **`390.95`**(`+13.2%`), `R=8` **`507.18 tok/s`**(`+18.1%`, 엑스퍼트 `-31.3%`).

### Qwen4-35B-A3B `DMTP-v4` Companion Drafter Release & Hugging Face License Alignment
- **Aligned Companion Model Licenses Across All 28 `karwin7664` Hugging Face Repositories (`README.md`, `README.ko.md`, `docs/MODELS.md`)**:
  - Added full upstream `LICENSE` files to all 28 public repositories: **Apache License 2.0** for all 10 `Qwen4-35B-A3B` repositories (matching `Qwen/Qwen4-35B-A3B`), and **Qwen Community License 1.0** (`license: other`, `license_name: qwen-community-1.0`, `license_link: LICENSE`) for all 18 `Qwen3.8-Flash-Next` repositories (matching `Qwen/Qwen3.8-Flash-Next`), and updated `README.md`, `README.ko.md`, and `docs/MODELS.md` to distinguish both model-family licenses explicitly.
- **Published [`karwin7664/Qwen4-35B-A3B-KO-DMTP-v4`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4) (`770 MiB`, 84 BF16 tensors) & Updated Docs (`README.md`, `README.ko.md`, `docs/{MODELS,BENCHMARKS,CLI_AND_ENV}.md`, `CHANGELOG.md`)**:
  - Re-distilled the `4+1` auxiliary Block-8 DMTP drafter on `3,500` strict on-policy sequences captured directly from `VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw` (`KO-LoRA m=0.15` + official Dec 7 `Qwen/Qwen4-35B-A3B@e45bb95` `blk.40` MTP `h_MTP`, `val=64` held-out `KL 3.3048 → 3.0838`, `p1 62.83% → 66.47%`, `E[τ_dmtp] 1.158 → 1.261` `+8.9%`).
  - Verified lossless parity (`vx-spec check --mode default --lang-guard force` with live `DMTP-v4`: **`0 failures`**, `48/48` identical vs S1 `T=1`; `VX_BENCH_GEN_HASH=1` `--mode default --no-relax --policies none,chain7c0.5`: **`dmtp_drafts = 81`**, `4/4` prompts / `256/256` tokens bit-identical to `T=1`; plus `--mode reproducible --lang-guard force` embedded MTP parity **`0 failures`**, `ECC DBE = 0`) and uncontended V100 A/B vs `DMTP-v3` on `FITQ-5.1bpw` (`bench12`: Relax `chain7c0.5` **`279.45 vs 266.18 tok/s`**, `τ 2.977 vs 2.802` **`+13.27 tok/s / +5.0%`**; Relax `chain7` `269.12 vs 265.92 tok/s`; Strict `chain7c0.5` `247.38 vs 246.22 tok/s`, winning `5/6` Korean prompts) and `FITQ-4.5bpw` (`bench12` Strict parity `247.17 vs 247.23 tok/s`; `vx bench` `N=1/2/4` documented alongside exact Server B device mapping & mixed-clock disclosure in `docs/BENCHMARKS.md`).

### Volta `sm_70` FITQ-128 `nb4` Experts, Coalesced `Q8_0`/`BF16` 22-Bit Tensor Core, Qwen4 DMTP-v3 Calibration & Companion Hugging Face Release (PR #8)
- **Volta `sm_70` FITQ-128 & 22-Bit Tensor Core Decode Optimizations (`src/kern/fitq_smem_dec.cuh`, `src/kern/{fitq_kernels,hc3_expert}.cuh`, `src/arch/volta/{l1x_tc2_volta,hc_tc_volta,arch_pf_gemm_hook}.cuh`, `src/gpu/engine_impl.cuh`, `src/spec/spec_drafter_kernels.cuh`)**:
  - Extracted shared 32-bit aligned SMEM FITQ-128 block/scale decoding (`src/kern/fitq_smem_dec.cuh`) across decode and `T64` prefill, and added zero-spill `ff=512 nb4` FITQ-128 MoE expert kernels tuned for Qwen4-35B-A3B.
  - Added coalesced `Q8_0` (`l1x_q8_tc2_kernel`, standalone V100 FP64 `max_abs = 2.67e-4`) and `BF16` (`router_fp16_hilo_kernel<IS_BF16=true>`, `max_abs = 9.90e-6`, `K == 2048`, default `512 <= M0 <= 640`) 22-bit Volta Tensor Core decode GEMV kernels for single-launch row counts `9 <= R <= 16` (`R = 16` bucket in default decode), strictly gated on `--mode default`, `!sel.verify`, and `!sel.require_batch_invariance` (`vx-spec check` `0` failures across `chain3`, `R=9 tree8d4b3`, `tree16d6b4`, snapshot, `--lang-guard force`), and documented all 5 new `VX_P15_*` knobs (`VX_P15_L1X_Q8`, `VX_P15_L1X_Q8_MIN_R`, `VX_P15_RTBF16`, `VX_P15_RTBF16_MIN_R`, `VX_P15_RTBF16_ALL`) in `docs/CLI_AND_ENV.md`.
- **Qwen4 DMTP-v3 Calibration & Speculative Runtime Fixes (`src/spec/dflash2_cuda.cu`, `src/spec/{engine_track,spec_env_config,spec_step_runtime}.cuh`)**:
  - Updated Qwen4 (`H == 2048`) DMTP-v3 CUDA-graph bucket cost defaults (`7.05/7.95/11.10/15.50 → 6.65/7.55/10.20/13.90 ms`) and lowered Qwen4 `dmtp_batch_min_cap` to `3` so `N = 4` concurrent requests at `R = 16` enter GPU-batched DMTP-v3 (`4+1 DMTP-v3` `vx bench` on `qwen4-bench12-serve.json` Strict: `N=2: 353.89`, `N=4: 421.60 tok/s` steady / `446.04 tok/s` overlap-dec, up from `345.4 / 403.0 tok/s`).
  - Fixed P0 async MTP scatter host-read synchronization (`mtp_scatter_host_synced`), skipped `tensor_cache_tag` hashing during `sizing_only` stage sizing, and enforced per-request `max_depth` clamping across `cap_dmtp` (preserving single-request adaptive burst ceiling) and `dmtp_batch_cap`.
- **Companion Qwen4-35B-A3B Hugging Face Release (`karwin7664`) & Official Dec 7 MTP (`e45bb95`)**:
  - Published all 9 public Qwen4 repositories on Hugging Face — **8 target GGUF models** (`karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-{2.2..5.1}bpw` and `karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0`, each embedding the official Dec 7 `Qwen/Qwen4-35B-A3B@e45bb95` `blk.40` MTP drafter; `FITQ-4.5bpw` `bench12` `@embedded` Strict `τ: 2.025 → 2.565` `+26.7%`, Relax `τ: 2.149 → 2.720` `255.83 tok/s`) plus **1 standalone auxiliary drafter** (`karwin7664/Qwen4-35B-A3B-KO-DMTP-v3`) — and linked them across `README.md`, `README.ko.md`, and `docs/MODELS.md`.

### Native Qwen4-35B-A3B Support, DMTP-v3, `--lang-guard`, Reproducible Prompt Suites & Pure-Stock `877.5 MHz` Verification
- **Full Native `Qwen4-35B-A3B` (`40L / H=2048 / 256E-K8 / d.ff=512`) Engine Support (`src/model/qwen4exp.{h,cpp}`, `src/gpu/`, `src/kern/`, `src/arch/volta/`, `src/prefill/`, `src/multi/`, `src/offload/`, `src/plan/`, `src/ref/`, `src/serve/`, `third_party/minja/minja.hpp`)**:
  - Generalized `qwen4exp` model topology, Volta `sm_70` decode/prefill kernels (`l1x_tc2_volta.cuh`, `arch_pf_gemm_hook.cuh`, `hc3_expert.cuh`, `pf_gemm.cuh`, `tpep_pf_ops.cu`), `TP+EP` / `PP` / `1×16GB` memory planning, CPU reference evaluator, embedded MTP drafter (`--drafter @embedded`), and community third-party Qwen4 GGUF compatibility (verified on `Qwen4-35B-A3B-IQ4_XS.gguf` + `mtp-Qwen4-35B-A3B-Q8_0.gguf`).
  - Added Jinja2 `sort(value, reverse, case_sensitive, attribute)` filter to `third_party/minja/minja.hpp` for Qwen4's official `chat_template` and auto-detected `/v1/models` default ID `"qwen4-35b-a3b"` in `src/serve/cli.cpp`.
  - Fixed fragmented-VRAM OOM in `src/offload/moe_stage_numa.cuh` (`grow_after_capture()`): shrinks bonus slot allocation via `want /= 2` with `cudaGetLastError()` cleanup instead of aborting (verified `wild_1x_relax --no-s1` `+54 slots`, `0` OOM, `106.17 tok/s`).
- **Qwen4 `4+1` DMTP-v3 (`L20/24/28/32/36` `attn_mix` Taps) & Flash-Next Tap-Routing Fix (`src/spec/dflash2_{bridge.h,engine.cuh,cuda.cu,stub.cpp}`, `src/spec/{spec_env_config,spec_step_runtime}.cuh`, `assets/qwen4_ko_vocab64k_ids.txt`)**:
  - Added Qwen4 `attn_mix` 5-layer tap capture (`L20/24/28/32/36`), Qwen4-calibrated CUDA-graph bucket cost defaults (`7.05 / 7.95 / 11.10 / 15.50 ms`, `dmtp_min_t1_p = 0.45` for `H == 2048`), and bundled `assets/qwen4_ko_vocab64k_ids.txt`.
  - Fixed `dflash2_engine.cuh` `tap_attn_mix` detection (`out.H == 2048 || "\"attn_mix\""`) so Flash-Next `vx-p6-ko-dmtp` (`H == 2560`) never misroutes to Qwen4 `attn_mix` taps (recovering Flash-Next `#120` stock Strict `246.60 tok/s`, `τ = 3.784`).
- **Prompt-Aware Language Guard (`src/spec/lang_guard.{h,cpp}`, `src/serve/{cli,gpu_backend}.cpp`, `src/spec/vx_spec_gpu.cpp`)**:
  - Added `--lang-guard off|auto|force` (`VX_LANG_GUARD`) and `--ban-mask <file>` (`VX_BAN_MASK`) applied consistently across target, speculative drafter, PPH, and DFlash2/DMTP heads (with structured-output grammar taking precedence over `auto` and all-banned masks rejected); verified live over HTTP on Qwen4 `4.5bpw`: `0/15` CJK token leaks on `komix15`, Korean `0` Han, Chinese (`han=58`) and Japanese (`kana=49, han=44`) pass-through intact.
  - Pruned obsolete internal `VX_*` toggles and documented all 4 new user-facing controls introduced on this branch (`VX_LANG_GUARD`, `VX_BAN_MASK`, `VX_DFLASH2_TAP_MODE`, `VX_DFLASH2_TAP_LAYERS`) in `docs/CLI_AND_ENV.md`, adding zero new undocumented internal `VX_*` flags.
- **Reproducible Prompt Suites, Large-Sample Bootstrap KL CIs & Pure-Stock `877.5 MHz` Direct Verification (`benchmarks/prompts/`, `docs/{BENCHMARKS,MODELS,CLI_AND_ENV,ARCHITECTURE}.md`, `README*.md`, `profiles/volta/README.md`)**:
  - Committed all 59 reproducible `.tok` (ASCII comma-separated decimal token IDs) / `.json` prompt files (including `qwen4-bench12-serve.json`) + `SHA256SUMS.txt` + `gen_long_ctx.py` + `benchmarks/eval_kl_bootstrap.py` under `benchmarks/`, and corrected `.tok` format documentation.
  - Replaced `n = 307` KL numbers with large-sample teacher-forced KL + 10,000-resample 95% prompt-cluster bootstrap CIs (explicitly disclosed `vs Q8_0 reference, not BF16`): Flash-Next `N = 12, n_pos = 2,017` (`FITQ-3.4bpw` `0.01506 [0.0112, 0.0196]`, `1.84× [1.52×, 2.15×]` lower KL than `NL3-CNY256`, strictly monotonic across all 7 tiers) and Qwen4-35B-A3B `N = 27, n_pos = 4,946` (`FITQ-2.2..5.1bpw`: `0.51530 → 0.04593`, `4.5bpw` `0.07574 [0.0626, 0.0899]`).
  - Collected direct 100% pure-stock `877.5 MHz` Strict (`--no-relax`) & Relax benchmarks across both Flash-Next (`NL3-CNY256` `#120` Strict `235.82` / `dmtp` `246.60`, `FITQ-3.4bpw` `4D` Strict `142.98` / `dmtp` `161.98` / Relax `229.55 tok/s`) and Qwen4-35B-A3B (`FITQ-4.5bpw` `bench12` S1 `141.46`, `@emb` Strict `223.38`, `4+1 DMTP` Strict `254.27` / Relax `269.60`, `calib4` Strict `286.69`, `R=8` `703.30`, S4 `4K..128K` `4,540..4,273` `hi+lo` / `6,190..7,938..6,354 tok/s` `pf_hi`; `FITQ-3.4bpw` `DMTP` Strict `257.42` / Relax `262.66`, S4 `32K` `5,158 / 8,054`; `FITQ-2.2bpw` `1×16GB` core-in-VRAM `+ 11.52 GB` RAM PLE Strict `112.46` / Relax `133.31`, S4 `4K` `1,975 / 2,846` / `16K` `1,633 / 2,262 tok/s`).
  - Documented codebase scale (`237` files, `166,667` LOC, six `>= 200 KB` `.cuh` files, `482` `VX_*` strings) and modularization roadmap candidly in `docs/ARCHITECTURE.md`.
  - Verification gates: Host & Volta `sm_70` CUDA `-DVX_WERROR=ON` (0 warnings), `CTest 9/9 PASS`, `vx gpu-kcheck` `0 failure(s)`, `vx-prefill pf-kcheck` `0 failure(s)`, `vx-spec check` (Qwen4 & Flash-Next, default & `--mode reproducible`) `0 failures`, `ECC DBE = 0`.

### GGUF-Native FITQ-128 Quantization (`FITQ_T2..FITQ_T5`) & DFlash2/DMTP `Q8_0` Support
- **GGUF-Native FITQ-128 Codecs & Zero-Spill Volta `sm_70` Kernels (`src/core/ggml_types.{h,cpp}`, `src/quant/{fitq.h,dequant.cpp}`, `src/kern/{fitq_kernels.cuh,deq.cuh,dense_gemv.cuh,dense_expert.cuh,dense_register.h,hc3_expert.cuh,pf_gemm.cuh,registry.cpp}`, `src/gpu/{engine_impl.cuh,engine_kcheck.cu,engine_pf_gemm.cu}`, `src/multi/engine_track.cuh`, `src/spec/spec_drafter_kernels.cuh`)**:
  - Added all 6 GGUF-native FITQ-128 Hadamard-trellis formats (`FITQ_T2=58`, `FITQ_T2P5=59`, `FITQ_T3=60`, `FITQ_T3P5=61`, `FITQ_T4=62`, `FITQ_T5=63`, 128-element FWHT blocks) across CPU reference dequantization, GPU dense GEMV (`dp4a` default in `Mode::Default`, exact FP32 in `Reproducible`/`Exact`/`gpu-kcheck`), HC3 MoE `gulop`/`exp_down`, fused 1-launch `route + plan + prep + FITQ quant_x` (`fused_rp_v2_kernel<true>`), and S4 Tensor-Core prefill `pf_gemm`.
  - Achieved `STACK:0` / `LOCAL:0` register hygiene across all hot FITQ kernels (`decode_4steps_smem`, 128-bit `int4`/`float4` vector loads, `ld.global.cs.nc.u32` streaming MoE loads, unconditional warp-shuffle reductions avoiding Volta `sm_70` ITS divergent deadlocks).
  - Verified `-DVX_WERROR=ON` (0 warnings) on Host & CUDA builds (`CTest 9/9 PASS` both), `vx gpu-kcheck` **`0 failure(s)`** across all 38 formats (all 6 FITQ formats under default env: dequant `0/40960` bit diffs, `dense2` FP32 `2.45–3.32e-08`, `pf_hi` `2.01–3.36e-05`, `dense2-dp4a` rel-L2 `5.92–8.00e-03` + `0` bit diffs, `hc3-fitq` `nc=4` `1.14–1.20e-02` & `nc=1` `1.12–1.26e-02`), and `--mode reproducible --check-invariance` **`6/6 PASS, 0 bit differences`**.
- **DFlash2 / DMTP `Q8_0` Embedding & LM-Head Support (`src/spec/dflash2_engine.cuh`)**:
  - Added `d2_embed_q8_0_kernel` and `d2_dequant_q8_0_to_f16_kernel` so `vx-p6-ko-dmtp` and `vx-p6-ko-dflash2-gen3` run drop-in on `Q8_0`-embedding/head targets (all `VX-P6-Uncensored-FITQ-*` tiers and `Q8_0` models).
- **Verified Calibration-Free (Zero-Imatrix) 7-Tier `VX-P6-Uncensored-FITQ-*` Ladder (`2.2 → 5.1 bpw`, `Q8_0` dense + `BF16` router + FITQ-128 MoE; updated to large-sample `N = 12, n_pos = 2,017` vs `Q8_0` reference, `10,000`-resample 95% cluster CIs)**:
  - `FITQ-2.2bpw` (`37.4 GB`, `2.38 bpw`): `KL_mean = 0.06735 [0.0505, 0.0881]` (`9 GB` smaller than `NL3-XXS`, paired ratio `1.13× [1.00×, 1.27×]`), `3× V100` (`48 GB`, `PP-3`, `0` misses, `1,053 MHz` OC): No-MTP `68.39` · Strict `--no-relax` `126.30` · Relax `0.30` `139.71 tok/s`.
  - `FITQ-3.4bpw` (`55.0 GB`, `3.50 bpw`): `KL_mean = 0.01506 [0.0112, 0.0196]` (`1.84× [1.52×, 2.15×]` lower KL than 300K-imatrix `NL3-CNY256` `0.02763`), `KL_med = 0.00032`, `argmax = 96.73%`; pure stock `877.5 MHz` `4× V100 NVLink` (`0` misses): S4 `4K/32K` `def hi+lo` `2,884.7 / 2,348.8 tok/s` (`pf_hi` `4,093.4 / 3,856.3 tok/s`), No-MTP `85.49` · MTP Strict `142.98` / Relax `197.62` · `4+1` `vx-p6-ko-dmtp` Strict `161.98` / Relax `229.55 tok/s`; `128K f16 KV` verified on `4× 16 GB`.
  - `FITQ-3.7 / 4.2 / 4.5 / 5.1bpw` (`60.1 / 67.6 / 72.7 / 82.7 GB`): strictly monotonic `KL_mean = 0.00962 / 0.00742 / 0.00558 / 0.00290` (`KL_med` down to `0.00005`, `argmax 97.32–98.12%`), with `FITQ-4.2bpw` matching standard `T4-IQ4XS` (`70.6 GB`, `0.00737`) at `3 GB` less.
- **Documentation Overhaul & Precision Clarification (`README.md`, `README.ko.md`, `docs/{BENCHMARKS,MODELS,PRECISION_MODES,CLI_AND_ENV,ARCHITECTURE}.md`, `profiles/volta/README.md`, `CHANGELOG.md`, `tests/plan_fixture.cpp`, `CMakeLists.txt`)**:
  - Slimmed `README.md` (`97.8 KB → ~9 KB`) into a concise English front page with a unified pure-stock `877.5 MHz` headline table, split Korean front page into `README.ko.md`, and moved full benchmark tables (Pure Stock `877.5 MHz` vs Separated `1,053 MHz` OC, Strict `--no-relax` vs Relax `0.30` side by side), model catalog, precision-mode documentation, and CLI/env reference into `docs/`.
  - Explicitly separated **strict lossless** (`--no-relax`, `--mode exact`, `--mode reproducible`, `temperature > 0`, grammar-constrained) from quality-gated **relaxed greedy acceptance** (`--relax 0.30`, `prose=0.10`), which is *not* strictly lossless, and updated `vx-plan-fixture` PASS 27 to scan the split precision/CLI documentation.

### 한국어 요약 (`v0.2.0` 포함 — FITQ-128 · Qwen4 · DMTP-v4 · 라이선스 정합화)
- **Hugging Face 28개 동반 모델 라이선스 정합화 (`README.md`, `README.ko.md`, `docs/MODELS.md`)**:
  - 업스트림 원작 라이선스에 맞춰 `Qwen4-35B-A3B` 계열 10개 리포에 **Apache-2.0 `LICENSE`** 전문을 추가하고, `Qwen3.8-Flash-Next` 계열 18개 리포를 **Qwen Community License 1.0**(`license_name: qwen-community-1.0` + `LICENSE` 전문)으로 교정했으며, VoltaXceed 문서에도 모델군별 라이선스를 명확히 구분해 기재.
- **Qwen4-35B-A3B `DMTP-v4` 보조 드래프터 공개 (공식 12/7 MTP `e45bb95` + `FITQ-5.1bpw` 기반 재증류)**:
  - `VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw`(`KO-LoRA m=0.15` + 공식 12/7 `e45bb95` `blk.40` MTP `h_MTP`)에서 직접 수집한 strict on-policy `3,500` 시퀀스로 `4+1` 보조 DMTP 드래프터를 재증류(`val=64` `KL 3.3048 → 3.0838`, `p1 62.83% → 66.47%`, `E[τ_dmtp] 1.158 → 1.261` `+8.9%`)해 [`karwin7664/Qwen4-35B-A3B-KO-DMTP-v4`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4) (`770 MiB`)로 공개 배포하고 문서를 업데이트.
  - 무손실 패리티 게이트(실제 `DMTP-v4` 제안 활성 `--mode default --lang-guard force` `vx-spec check` **`0 failures`** · `VX_BENCH_GEN_HASH=1` `--policies none,chain7c0.5` **`dmtp_drafts = 81`**, `4/4` 프롬프트 `256/256` 토큰 `T=1` 비트 일치 및 `--mode reproducible` 내장 MTP 패리티 **`0 failures`**, `ECC DBE = 0`) 및 비경합 V100 A/B 검증(`FITQ-5.1bpw` `bench12`: Relax `chain7c0.5` **`279.45 vs 266.18 tok/s`**, `τ 2.977 vs 2.802` **`+13.27 tok/s`**; Relax `chain7` `269.12 vs 265.92`; Strict `247.38 vs 246.22 tok/s`, 한국어 6종 중 5종 우세; `FITQ-4.5bpw` Strict 및 `vx bench` `N=1/2/4` 포함) 결과를 `docs/BENCHMARKS.md`에 서버 B 장치 매핑·혼합 클럭 명세와 함께 반영.
- **Volta `sm_70` FITQ-128 `nb4` 엑스퍼트, 병합 `Q8_0`/`BF16` 22비트 텐서코어, Qwen4 DMTP-v3 보정 및 Hugging Face 공개 배포 (PR #8)**:
  - 디코드·`T64` 프리필 공용 32비트 정렬 SMEM FITQ-128 디코더(`src/kern/fitq_smem_dec.cuh`)와 Qwen4용 무스필 `ff=512 nb4` MoE 커널을 추가하고, 단일 커널 런치 `9 <= R <= 16`(기본 디코드 `R = 16` 버킷) 구간 병합 `Q8_0` (`l1x_q8_tc2_kernel`, FP64 `max_abs=2.67e-4`) 및 `BF16` (`router_fp16_hilo_kernel<IS_BF16=true>`, `9.90e-6`, `K == 2048`, 기본 `512 <= M0 <= 640`) 22비트 Volta 텐서코어 디코드 GEMV를 `--mode default`/`!sel.verify`/비배치불변 가드와 함께 도입(`vx-spec check` `0 failures`, 신규 `VX_P15_*` 5종 `docs/CLI_AND_ENV.md` 문서화).
  - Qwen4(`H=2048`) DMTP-v3 버킷 비용 기본값(`6.65 / 7.55 / 10.20 / 13.90 ms`) 및 `dmtp_batch_min_cap = 3` (`N=4` 배치 진입 허용, `4+1 DMTP-v3` `vx bench` Strict `N=2: 353.89` / `N=4: 421.60` steady · `446.04 tok/s` overlap), P0 비동기 MTP 스캐터 호스트 동기화(`mtp_scatter_host_synced`), `sizing_only` 캐시 키 생략, `cap_dmtp`(단일 요청 적응형 버스트 상한 보존)·`dmtp_batch_cap`의 `max_depth` 상한 적용을 반영.
  - Hugging Face `karwin7664`에 Qwen4 공개 리포 9종 — 공식 12/7 MTP(`e45bb95`)를 내장한 타깃 GGUF 8종(`VX-Qwen4-35B-A3B-KO-FITQ-{2.2..5.1}bpw`, `KO-Q8_0`; `FITQ-4.5bpw` `bench12` `@embedded` Strict `τ: 2.025 → 2.565` `+26.7%`, Relax `τ: 2.149 → 2.720` `255.83 tok/s`) 및 독립 보조 드래프터 1종(`Qwen4-35B-A3B-KO-DMTP-v3`) — 을 공개 배포하고 `README.md`·`README.ko.md`·`docs/MODELS.md`에 링크를 연동.
- **네이티브 `Qwen4-35B-A3B` (`40L / H=2048 / 256E-K8`) 지원, DMTP-v3 및 `--lang-guard`**:
  - `qwen4exp` 토폴로지·Volta `sm_70` 디코드/프리필 커널·`TP+EP`/`PP`/`1×16GB` 플래너·CPU 참조기·`@embedded` MTP 및 외부 커뮤니티 GGUF(`IQ4_XS` + `mtp-Q8_0`) 호환성을 확장하고, `minja.hpp` Jinja2 `sort` 필터·`/v1/models` `"qwen4-35b-a3b"` 자동 식별·`grow_after_capture()` 단편화 VRAM OOM 축소 폴백(`wild_1x_relax --no-s1` `106.17 tok/s`, OOM 0건)을 반영.
  - Qwen4 `L20/24/28/32/36` `attn_mix` 5-레이어 DMTP-v3 탭·Qwen4 실측 버킷 비용 기본값(`7.05 / 7.95 / 11.10 / 15.50 ms`, `dmtp_min_t1_p=0.45`)·`assets/qwen4_ko_vocab64k_ids.txt`를 추가하고, `dflash2_engine.cuh` `tap_attn_mix` 오탐을 수정해 Flash-Next `vx-p6-ko-dmtp` 회귀(`#120` 스톡 Strict `246.60 tok/s`)를 완전 복구.
  - 프롬프트 인지형 `--lang-guard off|auto|force` (`VX_LANG_GUARD`) / `--ban-mask` (`VX_BAN_MASK`)를 타깃·드래프터·PPH·DFlash2/DMTP 양쪽에 통합(`komix15` CJK 누출 `0/15`, 중·일문 원문 및 구조화 grammar 통과 검증)하고, 구형 내부 `VX_*` 토글을 정리하며 본 브랜치에서 새로 추가된 사용자 제어 4종(`VX_LANG_GUARD`, `VX_BAN_MASK`, `VX_DFLASH2_TAP_MODE`, `VX_DFLASH2_TAP_LAYERS`)을 모두 `docs/CLI_AND_ENV.md`에 문서화(신규 미문서화 내부 `VX_*` 0개).
- **재현 프롬프트 커밋, 대표본 부트스트랩 KL 95% CI 및 100% 순수 스톡 `877.5 MHz` 직접 실측**:
  - `benchmarks/prompts/`에 재현용 `.tok`(ASCII 쉼표 구분 십진 토큰 ID)·`.json` 59개 파일(`qwen4-bench12-serve.json` 포함) + `SHA256SUMS.txt` + `gen_long_ctx.py` 및 `benchmarks/eval_kl_bootstrap.py`를 커밋하고 `.tok` 포맷 설명을 교정.
  - `Q8_0` 기준(`BF16` 아님) 10,000회 프롬프트-클러스터 부트스트랩 95% CI로 전면 교체: Flash-Next `N=12, n_pos=2,017` (`FITQ-3.4bpw` `0.01506 [0.0112, 0.0196]`, `NL3-CNY256` 대비 **`1.84× [1.52×, 2.15×]`↓**, 7단계 전 구간 단조 감소), Qwen4-35B-A3B `N=27, n_pos=4,946` (`FITQ-2.2..5.1bpw`: `0.51530 → 0.04593`, `4.5bpw` `0.07574 [0.0626, 0.0899]`).
  - 추정치·혼합 클럭 없이 전 GPU 순수 기본 클럭 `877.5 MHz`에서 직접 실측: Flash-Next `NL3-CNY256` `#120` Strict `235.82`/`dmtp` `246.60`, `FITQ-3.4bpw` `4D` Strict `142.98`/`dmtp` `161.98`/Relax `229.55 tok/s`; Qwen4 `FITQ-4.5bpw` `bench12` S1 `141.46`/`@emb` Strict `223.38`/`4+1 DMTP` Strict `254.27`/Relax `269.60`, `calib4` Strict `286.69`, `R=8` `703.30`, S4 `4K..128K` `4,540..4,273`(`hi+lo`) / `6,190..7,938..6,354`(`pf_hi`); `3.4bpw` DMTP Strict `257.42`/Relax `262.66`; `2.2bpw` `1×16GB` 코어 VRAM 상주(`+ 11.52 GB` RAM PLE) Strict `112.46`/Relax `133.31`, S4 `4K` `1,975/2,846` · `16K` `1,633/2,262 tok/s`.
  - `docs/ARCHITECTURE.md`에 현재 코드베이스 규모(`237` 파일, `166,667` LOC, 200 KB+ `.cuh` 6개, `VX_*` 482개)와 단계적 모듈화 로드맵을 투명하게 기재.
- **GGUF 네이티브 FITQ-128 양자화(`FITQ_T2..T5`, 타입 `58..63`) 및 무스필 Volta `sm_70` 커널 구현**:
  - 6종 FITQ-128 포맷을 CPU 참조 역양자화, 밀집 `dp4a`/FP32 GEMV, HC3 MoE `gulop`/`exp_down`, 1-런치 융합 `route+plan+prep+FITQ quant_x`, S4 텐서 코어 프리필에 완전 통합하고 전 핫 커널 `STACK:0`/`LOCAL:0` 달성. Host/CUDA `-DVX_WERROR=ON` 경고 `0`건, `CTest 9/9 PASS`, `vx gpu-kcheck`·`vx-prefill pf-kcheck`·`vx-spec check` `0 failure(s)`, `ECC DBE = 0` 검증 완료.

---

## [0.1.7] - 2026-12-05

### Security, Parser & Runtime Safety Hardening (30-Round 4-Domain Audit)
- **HTTP/1.1, WebSocket & Serving Hardening (`third_party/httplib/`, `src/serve/{http_server,cli,sched,openai,ollama,gpu_backend,grammar}.cpp`)**:
  - Hardened `cpp-httplib` framing & concurrency: monotonic pre-auth header deadline (`Server::set_header_read_timeout`, default 10 s, 408 on timeout), RFC 9112 §6.3 zero-length body handling when neither `Content-Length` nor `Transfer-Encoding` is present, bounded unread-body draining (`<= 64 KiB` / `50 ms`), per-connection `SocketStream` pipelining preservation, strict RFC 9112/9110 header/chunked validation, race-free `Server::stop()` atomic socket exchange, transient `accept()` retry, and hardened WebSocket partial I/O + payload bounds.
  - Added linear-time pre-DOM JSON key/node caps (preventing `ordered_map` $O(n^2)$ CPU amplification on both OpenAI and Ollama endpoints), per-request SSE `EventQueue` backlog byte cap (`4 MiB`, cancelling only stalled slow consumers), hardened CLI/HTTP request validation, scheduler admission/cancellation paths, RAII checkpoint guards, and loopback CSRF/DNS-rebinding guards (`403`/`415`).
- **Chat Template (`minja`) & Structured-Output (`GBNF` / `JSON Schema`) Hardening (`third_party/minja/`, `third_party/llama/vx_{gbnf,json_schema_to_grammar}.*`)**:
  - Eliminated template recursion/UAF/integer-overflow classes and added a shared per-render cumulative work budget (`kMaxRenderWork = 2,000,000`) in `minja` (depth caps `24`/`32`/`48`, heap-owned `ForNode` cycle state, snapshot iteration, `16 MiB` output caps, cyclic container rejection, strict 64-bit integer & NaN-safe ordering).
  - Hardened `vx_gbnf` and `vx_json_schema_to_grammar`: parser/schema/pattern depth caps (`64`), global rule/element/visit/copy budgets, RFC 6901 `$ref` resolution with zero remote fetching, `std::regex`-free iterative sanitization/escaping, bounded `allOf` intersection & UTF-8/surrogate-safe `_not_strings()`, and CSR precomputed rule expansion.
- **Core Engine, Multi-GPU, Offload/Tier, Speculative Runtime, Packaging & Downloader Hardening (`src/{gpu,kern,multi,offload,tier,prefill,spec,cli}/`, `scripts/{vx_mtp_fetch.py,cx_verify.sh}`, `CMakeLists.txt`)**:
  - Added strict load-time PLE row-range validation (decode + S4 prefill), TP+EP GDN shard bounds checks before host copies, `SafetensorsFile` file-size & expected-byte validation before allocation, single-call `dlerror()` safety, DFlash2 early-ingest failure tracking & slot invalidation, exception-safe `KvPagePool` pre-reservation and RAII prefix-checkpoint guards, shared planner/engine KV-mode & `--max-context` validation, and `VX_WERROR=ON` CUDA warning promotion (`-Werror=all-warnings`, `-Xcompiler=-Werror`).
  - Hardened `scripts/vx_mtp_fetch.py` and `vx fetch-mtp`: send `HF_TOKEN` only to official `https://huggingface.co` (separate `VX_MTP_MIRROR_TOKEN` for mirrors, actual origin shown in confirmation prompt), keep pinned `de4b8e4d` SHA-256 enforcement active on mirrors unless explicitly overridden via `--allow-custom-manifest-hashes`, and verify SHA-256 on `.part` before atomic `os.replace`.
  - Installed `LICENSE` and `THIRD_PARTY_NOTICES.md` under `share/licenses/voltaxceed/`, preserved Volta `70-real` defaults in `scripts/cx_verify.sh`, expanded regression coverage (`tests/close_fixture.cpp`, `tests/plan_fixture.cpp`, `tests/quant_30fmt_fixture.cpp`, `tests/test_mtp_fetch_offline.py`), and added GitHub Actions host-only CI + out-of-tree install smoke tests (`.github/workflows/ci.yml`) plus `SECURITY.md`.

### Experimental: Native DMTP (`T1`-Conditioned Parallel Continuation) Drafter Support
- **Native DMTP Checkpoint Auto-Detection & Fused `M=1` Q8 Conditioner (`src/spec/dflash2_engine.cuh`)**:
  - Auto-resolves `model.safetensors`, `model-00001-of-00001.safetensors`, or direct `.safetensors` paths and auto-detects `mtp_prefix_conditioner.linear_fc.weight` (`norm1`, `norm2`, `linear_fc`).
  - Added single-pass fused `M=1` Q8 GEMV + residual kernel (`d2_q8_gemv_add_kernel<4>`, `0` SMEM, `0` split-K, in-place residual add into slot 1) with clean FP16 fallback, plus CUDA-Graph `M = B - 2` (`T2..T7`) continuation drafting (`run_draft_block_dmtp_staged`).
- **Async P2P / Worker-0 Pipelining, `T1` Confidence Gate & Discrete Bucket-Aware Cutoff (`src/spec/dflash2_bridge.h`, `src/spec/dflash2_stub.cpp`, `src/spec/dflash2_cuda.cu`, `src/spec/spec_step_runtime.cuh`)**:
  - Stages Native MTP pass-0 post-norm `mixed` hidden state asynchronously via GPU-to-GPU `cudaMemcpyPeerAsync` (with automatic pinned host fallback, `VX_DMTP_P2P`) and overlaps DMTP draft execution on `Worker 0` (`kick_dmtp_async`, `VX_DMTP_EARLY_KICK`) with `ple_ahead_new`, `TreeBuilder`, and suffix matching.
  - Added `T1` confidence gate (`VX_DMTP_MIN_T1_P=0.55` / `VX_DMTP_MIN_T1_P_RELAX=0.40`) so low-confidence prose windows fall back to fast sequential Native MTP passes, discrete CUDA-Graph bucket-aware cutoff (`R ∈ {2, 4, 8, 16}`, `VX_DMTP_BUCKET_COST=1`), full-block option (`VX_DMTP_FULL=1`), and fixed `cap_dmtp` so `VX_PROSE_CAP3=1` does not truncate single-pass DMTP budgets.
- **Long-Context `max_context` Propagation Fix & Multi-Slot GPU-Batched DMTP (`N = 1..8`) (`src/spec/dflash2_{bridge.h,stub.cpp,engine.cuh,cuda.cu}`, `src/spec/spec_{env_config,step_runtime}.cuh`)**:
  - Fixed a pre-existing pipeline initialization bug where `dflash2_init_session(mf)` ran before `MultiEngine` attached `E`, silently clamping `max_ctx = 4096` and disabling DFlash2/DMTP for `pos >= 4096`; now propagates `cfg.max_context` directly (`max_ctx_hint`).
  - Added multi-slot GPU-batched DMTP (`kv_slots <= 8`, per-slot KV cache pool with automatic free-VRAM budget guard, batched T1 conditioner, block-isolated GDCC, L2-friendly batched sliding-window GQA, single-pass `N × (B-2)` 64K Q8 LM-head, parallel `N`-CTA CandidateSelector, and amortized shared-window cutoff) while preserving the `N == 1` slot-0 CUDA-Graph fast path 100% untouched. Verified bit-exact lossless `fnv1a` parity across `N = 4` concurrent requests (`256/256` tokens).
- **Phase 1C–3 DMTP Serving Optimization, S4 Tensor-Core 5-Layer Tap Prefill & Contiguity Hardening (`src/spec/dflash2_{bridge.h,stub.cpp,cuda.cu}`, `src/spec/spec_{env_config,step_runtime}.cuh`, `src/prefill/pf_engine.cuh`, `src/cli/vx_main.cpp`, `src/serve/cli.cpp`, `scripts/cx_verify.sh`)**:
  - **S4 Tensor-Core Prefill 5-Layer Tap Capture (`VX_DFLASH2_S4_PREFILL=1`)**: Captures `L5/15/25/35/45` HC-mean taps directly inside S4 chunked prefill (`d2_pf_tap` + `pf_tpep_allgather_hyper`), cutting `12K` TTFT **`26.25 s → 5.89 s` (`4.46×`)** with verified `S1 == S2` **`0 mismatches`** across odd unaligned prompt lengths (`257`, `513`, `2,051`, `4,099` tokens, `4,099t` S4 `2,951.5–2,983.7 tok/s`) on both DMTP and DFlash2 Gen3.
  - **Zero-Overhead Auto-Fallback at High Concurrency (`VX_DMTP_BATCH_MIN_CAP=4`) & `MTPHID1` Distillation Support (`VX_DFLASH2_DUMP_MTP_HID=1`)**: Automatically falls back to Native MTP with zero D2H/ingest overhead (`dmtp_multi_bypass`) when per-request draft budget `cap < 4` (`N=4` `486.95 → 498.37 tok/s`, `N=8` `529.23 → 551.89 tok/s`, matching Native MTP `557.01 tok/s` within `<1%`). With bilingual KO+EN distilled `vx-p6-ko-dmtp`: `#120` Relax **`299.32 tok/s`** (`τ = 4.294`), `512..12K` S4 6-range Relax avg **`222.07 tok/s`**, `N=2` Strict **`398.57 tok/s`**.
  - **Serving Contiguity & Edge-Case Hardening**: Added `dflash2::invalidate_req()` and per-slot KV contiguity tracking (`slot_kv_valid`/`slot_kv_end`) hooked into `load_slot_local()`, `restore_prefix_checkpoint()`, `prefill_hch()` (explicit `PrefillRoute::S4` unsupported topology / `R.ride` completeness guard), `step_certain()`, and `N >= 2` single-slot bypass; preserved multi-slot DMTP slot 0 in `worker0` across `N=2 → N=1` transitions; separated non-chain single-request disarm from `multi_bypass`; added `vx --version`/`-V` aliases and portable `cpu_pause()`.
  - **Live 6× V100 Final Audit Verification**: `vx bench --mode reproducible --check-invariance --cancel-after 8 --turns 2` passed with **`0 mismatch(es)`** across `N=1,2,4,8` (`1/1`, `2/2`, `4/4`, `8/8`, cancel `7/7`, parked/radix turn reuse `tokens same`) on both `vx-p6-ko-dmtp` and `vx-p6-ko-dflash2-gen3`; live `vx serve` HTTP audit verified Cold `4.9K` S4 → Warm Radix Cache hit (**`6,033 → 198.2 ms`**, **`30.4×`** faster), multi-turn parked reuse, asymmetric `N=2 → N=1`, `N=4/8` SSE, mid-stream abort recovery (`errors: 0`, `active: 0`), `json_object`, sampling, Ollama `/api/generate` & `/api/chat`, `vx gpu-kcheck` (`0 failure(s)`), `vx sim` (`21/21`, `0` violations), ASan+UBSan (`9/9 CTest`), and `ECC 0` / `Xid 0`.
  - *Experimental status*: activated automatically only when `VX_DFLASH2_MODEL` points to a DMTP checkpoint (e.g. [`karwin7664/vx-p6-ko-dmtp`](https://huggingface.co/karwin7664/vx-p6-ko-dmtp); standard Native MTP and `4+1` DFlash2 paths are completely unchanged).

### 한국어 요약 (`v0.1.7` — 30라운드 + 공개 전 최종 감사 하드닝 및 실험 기능 마감)
- **보안·파서·런타임·패키징 전면 하드닝**:
  - **HTTP/1.1 · WebSocket · 서빙 계층**: `cpp-httplib` 사전 인증 헤더 읽기 타임아웃(`Server::set_header_read_timeout`, 기본 10초, 408 반환), RFC 9112 §6.3 무길이 요청 본문 0바이트 고정, 미소비 본문 드레인 상한(`<= 64 KiB` / `50 ms`), 원자적 `Server::stop()` 종료 및 WebSocket 부분 I/O·크기 상한 강화; OpenAI/Ollama 공통 선형 시간 사전 DOM JSON 키·노드 상한, SSE 느린 소비자 전용 `4 MiB` 백로그 취소(`EventQueue`), CLI/HTTP 검증·RAII 체크포인트 가드·루프백 보안(`403`/`415`) 보강.
  - **채팅 템플릿(`minja`) 및 구조화 출력(`GBNF` / `JSON Schema`)**: `minja` 렌더당 공유 누적 작업 예산(`kMaxRenderWork = 2,000,000`) 및 재귀 깊이 상한(`24`/`32`/`48`)·스냅샷 순회·순환 참조 차단·`16 MiB` 출력 제한·64비트 정수/NaN 안전 비교 도입; `vx_gbnf`·`vx_json_schema_to_grammar` 깊이/규칙/원소/복사 예산 상한, 원격 `$ref` 비허용 RFC 6901 포인터 해석, `std::regex` 제거 반복 이스케이프, UTF-8/서로게이트 안전 `_not_strings()` 및 CSR 규칙 확장 하드닝.
  - **코어·멀티GPU·DFlash2/DMTP·플래너·다운로더·패키징**: 로드/프리필 시점 PLE 행 범위 및 TP+EP GDN 샤드 경계 검증, `SafetensorsFile` 파일 크기/예상 바이트 선검증, 단일 `dlerror()` 안전 처리, DFlash2 조기 인제스트 실패 추적/무효화, `KvPagePool` 예외 안전 사전 예약 및 접두사 체크포인트 RAII 가드, 플래너/엔진 공통 KV 모드·`--max-context` 검증, `VX_WERROR=ON` CUDA 경고 승격(`-Werror=all-warnings`, `-Xcompiler=-Werror`), `scripts/cx_verify.sh` Volta `70-real` 기본값 보존, `share/licenses/voltaxceed/` 라이선스 설치, 공식 `https://huggingface.co` 한정 `HF_TOKEN` 전송(`VX_MTP_MIRROR_TOKEN` 분리)·미러 핀드 해시 유지(`--allow-custom-manifest-hashes` 명시 시만 우회)·`.part` 해시 선검증 후 원자적 교체, GitHub Actions 호스트 CI + 설치본 아웃오브트리 스모크 테스트(`.github/workflows/ci.yml`) 및 `SECURITY.md` 추가.
- **DMTP (`T1` 조건부 병렬 드래프터) 최적화(Phase 1C–3), S4 텐서 코어 5-레이어 탭 프리필 및 서빙 연속성 하드닝**:
  - `VX_DFLASH2_MODEL`에 DMTP 체크포인트(`mtp_prefix_conditioner.*`) 지정 시 자동 활성화되며 기존 Native MTP 및 DFlash2 경로에는 영향이 없음.
  - `M=1` 전용 퓨즈드 Q8 GEMV+Residual 커널, Pass 0 `mixed` 비동기 P2P/고정 메모리 스테이징 + `Worker 0` 조기 발사(`kick_dmtp_async`), `T1` 신뢰도 게이트(`VX_DMTP_MIN_T1_P`), 이산 버킷(`R=2/4/8/16`) 컷오프(`VX_DMTP_BUCKET_COST`), 장기 컨텍스트 `max_ctx` 전파 수정 및 멀티슬롯 배치 DMTP(`N=1..8`) 구현.
  - **S4 텐서 코어 프리필 5-레이어 탭 추출(`VX_DFLASH2_S4_PREFILL=1`)**: `12K` TTFT **`26.25 s → 5.89 s` (`4.46×` 단축)**, 홀수 비정렬 길이(`257`/`513`/`2,051`/`4,099`) `S1 == S2` **`0 mismatches`** 실증(DMTP·DFlash2 Gen3 양쪽).
  - **고동시접속 무오버헤드 자동 폴백(`VX_DMTP_BATCH_MIN_CAP=4` + `dmtp_multi_bypass`) 및 한/영 증류 `vx-p6-ko-dmtp`**: `N=4` **`498.37`**, `N=8` **`551.89 tok/s`**(Native MTP `557.01` 대비 무오버헤드), `#120` Relax **`299.32 tok/s`** (`τ=4.294`), `512..12K` S4 6구간 평균 **`222.07 tok/s`**, `N=2` Strict **`398.57 tok/s`**.
  - **서빙 무결성 수정 및 6× V100 최종 검수 통과**: `dflash2::invalidate_req()` 및 슬롯별 KV 연속성 추적(`slot_kv_valid`/`slot_kv_end`)으로 Radix Prefix Cache·스냅샷 복원·`N=2→N=1` 전환·비체인 단일 트리·명시적 S4 프리필 전 경로를 보호하고, `vx bench --mode reproducible --check-invariance` **`0 mismatch(es)`**(DMTP `N=1..8` + DFlash2 Gen3 `N=1..2`, cancel·Radix/Parked turn 재사용 포함), 라이브 `vx serve` HTTP(`4.9K` Cold → Warm Radix `198.2 ms` `30.4×`, `N=2→1`/`N=4`/`N=8` SSE, Abort 복구, `json_object`, Ollama), ASan+UBSan `9/9 CTest`, `vx gpu-kcheck` `0 failure(s)`, `ECC 0`/`Xid 0` 실측 완료.

---

## [0.1.6] - 2026-12-01

### Hybrid / Multi-Group `StageGroup` Tensor Core S4 Prefill, `TP+EP`/`Hybrid` Radix Prefix Cache & Live HTTP Load Verification
- **Generalized Hybrid / Multi-Group `StageGroup` S4 Chunked Prefill (`src/prefill/pf_engine.cuh`, `src/prefill/engine_track.cuh`, `src/spec/prefill_bridge.h`, `src/spec/spec_step_runtime.cuh`, `src/multi/multi_engine.{h,cpp}`, `src/multi/split_plan.cpp`)**:
  - Enabled full Tensor Core S4 chunked prefill across arbitrary ordered `StageGroup` chains (`1PP + TP-4`, `Dual TP-2 -> TP-2`, `Dual TP-4 -> TP-4`, `1PP + Dual TP-2 -> TP-2`, `TP-4 -> 1PP`) via `run_hch_prefill_hybrid()` and multi-rank `PfPipe::Stage` (`in_done_ranks` / `in_rec_ranks`, `pp_rank`, `pp_is_sender`, `balanced_passes`).
  - Uses double-buffered NUMA-local pinned host staging (`pipe.host_link = true`, zero cross-group P2P DMA, strict `AMD-Vi`/`VT-d` IOMMU safe) for inter-group 1-to-W broadcast while preserving per-group NVLink P2P or Host-L3 `PfTpEp` AllReduce (`MultiEngine::group_tp_ep_host_link()`), synchronized terminal multi-rank `VX_S4_MTP_BATCH`, and non-terminal `TP+EP` head/workspace guards.
  - Preserves **zero deferred S4 reservation** (`prefill_workspace_bytes = 0`, `ws_lend` disabled at load) on Hybrid prefix `PP` stages and `TP+EP` ranks so **100% decode expert VRAM residency (`0` misses)** stays intact, lazily sizing S4 workspaces within live free VRAM with automatic `PfWorkspaceOom` fallback down to `chunk = 128`.
- **Copy-on-Write Radix Prefix Cache & Multi-Rank Snapshots on `TP+EP` and `Hybrid` (`src/serve/gpu_backend.cpp`, `src/spec/spec_step_runtime.cuh`)**:
  - Unlocked CoW Paged KV + Radix Prefix Cache + GDN/MTP prefix checkpoints (`info_.radix_cache` & `info_.snapshots`) across both pure `TP+EP` and `Hybrid` modes (`paged_ckpt_ok = se_->paged_kv_enabled()`).
  - Fixed `restore_prefix_checkpoint()` to restore `n_mtp` & `pend` across all `m_tp_active` terminal `TP+EP` ranks (with explicit `cudaStreamSynchronize(stg->E->st)` after `install_request_kv_pages`), and fixed `slot_regions()` / `mtp_regions()` to index `d_pend` by `pend_stride()` instead of `Rm + 1` for safe multi-slot serving when `pend_cap > Rm + 1`.
- **Live 6× Tesla V100 (`2 PIX x8 + 4 NV2`, `1,053 MHz`) Verification (`tests/plan_fixture.cpp` `PASS 33.8`)**:
  - **Build & Unit Hygiene**: Both CUDA `sm_70` (`build-volta`) and host-only (`-DVX_CUDA=OFF`) build with `-DVX_WERROR=ON` (`0` warnings), **CUDA `CTest 9/9 PASS` (`12.49 s`)**, **host `CTest 9/9 PASS` (`9.12 s`)**, and **`vx sim` (`21/21` rigs, `0.15%` mean regret, `0` violations)**.
  - **Live `Dual TP-2 -> TP-2` (`NL3-CNY256`, `27@2+2`, `4× NV2`)**: 4,096-token Hybrid S4 prefill (lossless `hilo`) at **`2,516.4 tok/s`** (`1.628 s`, `4` passes of `chunk 1024`, `0` misses, MTP batch `4,095` rows in `0.023 s`, **`25.4×`** faster than S1 4K baseline) + decode **`231.85 tok/s`** (`0` misses, `S1 == S2` `0 mismatches`).
  - **Live `vx serve` HTTP Concurrent `N=4` SSE + Radix Prefix Cache + Mid-Stream Abort Load Tests**:
    - **`TP+EP-4` (`NL3-CNY256`, `--stages 2,3,4,5 --ctx 4096 --slots 4`)**: Cold `N=4` (`~2,914`-tok shared prompt) `7.059 s` (`tp_ep` S4 up to **`3,205.0 tok/s`**) → Warm Radix Cache Hit `N=4` **`1.430 s`** (**`4.94×` wall speedup**); mid-stream socket abort + concurrent clean completion + follow-up recovery **`errors: 0`**, `cancelled: 1`, `active: 0`.
    - **`Hybrid 1PP+TP-4` (`T4-IQ4XS`, `--stages 0,2,3,4,5 --ctx 4096 --slots 4`)**: Zero deferred S4 reservation (`0` OOM, `0` expert spills; lazy S4 workspaces `300–378 MB`), `hybrid` S4 prefill **`1,952.6–2,281.0 tok/s`**, Cold `N=4` `9.919 s` → Warm Radix Cache Hit `N=4` **`1.656 s`** (**`5.99×` wall speedup**); mid-stream abort + clean slot recovery **`errors: 0`**, `cancelled: 1`, `active: 0`.

### 한국어 요약 (`v0.1.6`)
- **일반화 `Hybrid` / 멀티-그룹 `StageGroup` 텐서 코어 S4 청크드 프리필 구현**:
  - `1PP + TP-4`, `Dual TP-2 -> TP-2`, `Dual TP-4 -> TP-4`, `1PP + Dual TP-2 -> TP-2`, `TP-4 -> 1PP` 등 임의의 `StageGroup` 시퀀스에서 풀 텐서 코어 S4 프리필(`run_hch_prefill_hybrid`)과 그룹 간 이중 버퍼 NUMA 고정 호스트 브로드캐스트(엄격 IOMMU 호환), 그룹별 NVLink/Host-L3 `PfTpEp`, 다중 랭크 종단 `VX_S4_MTP_BATCH`를 지원.
  - Hybrid 접두사 `PP` 스테이지와 `TP+EP` 랭크 모두 **지연 S4 예약 0바이트**(`prefill_workspace_bytes = 0`)를 유지해 디코드 전문가 **100% VRAM 상주(`0` misses)**를 보존하며, 첫 S4 프리필 시 실시간 여유 VRAM 내에서 안전하게 워크스페이스를 산정(`PfWorkspaceOom` 시 `chunk = 128`까지 자동 폴백).
- **`TP+EP` 및 `Hybrid` CoW Radix Prefix Cache · 다중 랭크 스냅샷 활성화**:
  - `gpu_backend.cpp`의 `TP+EP`/`Hybrid` Radix Prefix Cache 및 스냅샷 차단을 해제하고, `restore_prefix_checkpoint()`가 모든 `m_tp_active` 종단 랭크의 `n_mtp`/`pend`와 페이지 테이블 업로드를 동기 복원하며, `slot_regions()`/`mtp_regions()`의 `d_pend` 오프셋을 `pend_stride()`로 통일.
- **실기 `6× V100` (`2 PIX x8 + 4 NV2`, `1,053 MHz`) 최종 검증 통과**:
  - CUDA 및 호스트 `-DVX_WERROR=ON` 경고 `0`건, **`CTest 9/9 PASS`**, `vx sim` `0` 위반.
  - **`Dual TP-2 -> TP-2` (`NL3-CNY256`)** 4K Hybrid S4 프리필 **`2,516.4 tok/s`** (`1.628 s`, `0` misses, S1 대비 **`25.4×`**) + 디코드 **`231.85 tok/s`** (`0 mismatches`).
  - **`vx serve` 동시접속 `N=4` SSE + Radix Prefix Cache + 스트림 중도 중단 복구**: `TP+EP-4`(`NL3`) Cold `7.059 s` → Warm **`1.430 s`** (**`4.94×` 단축**, S4 최대 `3,205.0 tok/s`), `Hybrid 1PP+TP-4`(`T4`) Cold `9.919 s` → Warm **`1.656 s`** (**`5.99×` 단축**, S4 `1,952.6–2,281.0 tok/s`), 양쪽 모두 중도 중단(abort) 후 `errors: 0`·슬롯 누수 `0` 확인.

---

## [0.1.5] - 2026-12-01

### Multi-Island NVLink + Mixed-PCIe Topology Planner, Multi-Group `TP+EP` Chaining & NVLink-Aware DP Replicas
- **NVLink Island Pair Disambiguation & Bidirectional P2P Calibration (`src/probe/probe_cuda.cu`)**:
  - Queries per-GPU active NVLink remote PCI bus IDs via runtime `nvmlDeviceGetNvLinkRemotePciInfo_v2` (with legacy fallback) and evaluates `PairTopo::NvLink` **after** `measure_p2p_pair_bandwidth()`, requiring direct NVLink remote-PCI match or sustained NVLink P2P bandwidth (`>= 40 GB/s` bi-dir or `>= 28 GB/s` uni-dir) so cross-island PCIe P2P between two disjoint NVLink islands is never misclassified as NVLink.
  - Fixed `measure_p2p_pair_bandwidth()` bidirectional byte accounting (`2*bytes` A→B + `2*bytes` B→A = **`4.0 * bytes`** instead of `2.0 * bytes`), restoring true `NV2` bidirectional bandwidth (`~88 GB/s` instead of halved `~44 GB/s < 50 GB/s`) so `find_nvlink_islands()` detects live `NV1`/`NV2` V100 cliques accurately.
- **`K = 8` Dense TP Sharding Parity (`src/multi/split_plan.cpp`, `src/spec/spec_env_config.cuh`)**:
  - Aligned dense TP sharding eligibility with `src/gpu/engine_impl.cuh` (`(!shc_want || D_full.HC % tp_world == 0)`), ensuring `qwen4exp` (`hc_count = 4`) keeps full dense `TP` sharding active on `8× V100` (`NV8`) instead of unnecessarily dropping `tp_dense_on`.
- **Generalized Multi-Group `TP+EP` Runtime Chaining (`src/gpu/engine_impl.cuh`, `src/multi/`, `src/spec/`)**:
  - Generalized `ParallelMode::Hybrid` from a single terminal `tp_stage_begin` group to an ordered sequence of `StageGroup`s (`PP` size `1` and `TP+EP` size `W ∈ {2, 4, 8}` in any order: `Dual TP-4 -> TP-4`, `Dual TP-4 -> TP-2`, `1PP + Dual TP-2 -> TP-2`, `1PP + TP-4`, `TP-4 -> 1PP`) with dedicated per-group `TpLaunchPool`s, non-terminal `TP+EP` `s7` forward handoff (`pp_out` + separate `pp_in_host_link`), group-level L1 pipeline wavefront (`VX_L1_PW`) overlap, and explicit `--parallel hybrid --split CUTS@G0+G1+...` CLI syntax (e.g., `--split 24@4+4`, `--split 27@2+2`, `--split 10,29@1+2+2`).
- **Unified Clique-Aware Multi-GPU Planner & Exact `TP+EP` S2 Sizing (`src/multi/split_plan.h`, `src/multi/split_plan.cpp`)**:
  - Extracts maximal NVLink cliques (`find_nvlink_islands`, supporting `NV1`/`NV2` `PairTopo::NvLink` edges) over the full GPU pool **before** subset truncation and compares Single-Clique `TP+EP`, Multi-Island `Dual TP+EP`, Clique-Aware `Hybrid` (heterogeneous DP prefix + terminal NVLink `TP+EP`), `PP + Dual TP+EP`, and `PP` under calibrated `0.90 GB` fixed TP+EP headroom, `< 0.85 GB` starvation guard, and L1 pipeline cadence scoring (`0 / 60` suboptimal full-VRAM `PP` fallbacks across 60 simulated multi-island/mixed-PCIe topologies).
  - Added exact CPU-side `PlanIn::spec_measure_tp_fn` (`spec::internal::measure_stage` with actual `ep_world = K` and `is_hybrid` `l1_pw`) so `plan_tp_ep_range()` no longer overestimates `TP+EP` S2 scratch using unsharded `ep_world = 1` entries (`PASS 33.7`).
- **NVLink-Island-Preserving DP Replica Partitioning (`src/serve/cli.h`, `src/serve/cli.cpp`, `src/serve/gpu_backend.cpp`)**:
  - Added `probe_multi_topology` to `GpuHooks` and `group_dp_replicas_by_topology()` so `--replicas N` keeps NVLink islands intact instead of slicing contiguous GPU indices across separate replicas.
- **Live 6× Tesla V100 (`2 PIX x8 + 4 NV2`) & Unit Verification (`tests/plan_fixture.cpp` `PASS 33`)**:
  - **Live CUDA `CTest 9/9 PASS`** (`14.97 s`, including GPU `PASS 32` and `PASS 33.1–33.7`), host-only `-DVX_CUDA=OFF -DVX_WERROR=ON` **`CTest 9/9 PASS`**, `0` warnings, and `vx sim` (`21/21` rigs, `1200/1200` asymmetric DP, `0` violations).
  - **Live Multi-Group `Dual TP-2 -> TP-2`** (`NL3-CNY256`, `27@2+2`, `VX_L1_PW=1`, `0` misses, `1.03–1.76 GB` free): **`218.08 tok/s`** lossless greedy (`S1 == S2` `0 mismatches`, `7.9 μs` send / `12.3–13.3 μs` recv).
  - **Live Zero-Flag `5×` (`1 PIX + 4 NV2`) & `6×` (`--stages auto`) `T4-IQ4XS` (`70.6 GB`)**: automatically selects **`Hybrid PP[0,10) -> TP-EP-4[10,48)`** (`0` misses, `0.61–1.44 GB` free) reaching **`190.83 tok/s`** (`S1 == S2` `0 mismatches`, `3.38×` vs `56.48` spilling `PP-5`) and **`202.68 tok/s`** (`+21.7 tok/s` vs `180.99` `PP-5`); zero-flag `6×` `NL3-CNY256` automatically picks `TP-4(2,3,4,5)` at **`243.77 tok/s`** (`0 mismatches`).

### 한국어 요약 (`v0.1.5`)
- **다중 NVLink 아일랜드 + 혼합 PCIe 토폴로지 프로브·플래너·멀티-그룹 `TP+EP` 체이닝 전면 구현 및 실기 6× V100 검증 완료**:
  - `probe_cuda.cu`에 NVML 원격 PCI 버스 ID 조회(`nvmlDeviceGetNvLinkRemotePciInfo_v2`) + 실측 P2P 대역폭 기준(`>= 40 GB/s` 양방향 / `>= 28 GB/s` 단방향)을 도입하고, 양방향 P2P 바이트 계산(`4.0 * bytes`) 오차를 수정해 실기 `NV2`(`~88 GB/s`) 아일랜드 오인식 및 누락을 모두 해결.
  - `K=8`(`8× NV8`) 밀집 `TP` 샤딩 조건 통일, 임의 순서 `StageGroup` 체인(`Dual TP-4 -> TP-4`, `Dual TP-2 -> TP-2`, `1PP + TP-4` 등) + 그룹 단위 L1 웨이브프런트 중첩 + `--split CUTS@G0+G1+...` CLI 지원, `PlanIn::spec_measure_tp_fn` 정확한 `TP+EP` S2 용량 실측 콜백 추가, `--replicas N` NVLink 아일랜드 보존 분할(`group_dp_replicas_by_topology`) 구현.
  - **실기 `6× V100` (`2 PIX x8 + 4 NV2`) 최종 검증 통과**: CUDA **`CTest 9/9`**(`PASS 32`/`33` 포함), 실기 **`Dual TP-2 -> TP-2`** (`27@2+2`, **`218.08 tok/s`**, `0` misses, `0 mismatches`), 무플래그 `6×` `NL3-CNY256` 자동 `TP-4(2,3,4,5)` (**`243.77 tok/s`**, `0 mismatches`), 무플래그 `5×`/`6×` `T4-IQ4XS` 자동 **`Hybrid PP[0,10) -> TP-4[10,48)`** (**`190.83`** / **`202.68 tok/s`**, `0` misses, `0 mismatches`) 실측 확인.

---

## [0.1.4] - 2026-12-01

### Multi-Stage High-Bit Offload OOM Fix & Verified `2.96 → 16.00 bpw` `6× V100` Roofline Sweep
- **Multi-Stage Offload `s3:grow` Margin Fix (`src/offload/engine_track.cuh`)**:
  - Raised post-capture multi-stage `s3:grow` VRAM reserve from `96 / 32 MB` to **`192 / 128 MB`**, preventing `check_link()` `probe_alloc` out-of-memory failures on tight high-bit multi-GPU offload pipelines (`build-volta` `0` warnings, `CTest 9/9 PASS`).
  - Unblocked `4× V100 NVLink` RAM-offload inference on **`T6-Q6K-Q80` (`95.02 tok/s`)** and full 16-bit **`BF16` (`32.29 tok/s`, 32K S4 prefill `333.6 tok/s`)**. *(Note: `6×` heavy offload on `Q8_0`/`BF16` remains constrained by shared single-PLX uplink + 6-stage `probe_alloc` headroom; `4× NVLink` is the recommended offload topology for `8.5–16 bpw`.)*
- **Verified Full Precision-Spectrum (`2.96 → 16.00 bpw`) Physical `6× Tesla V100-SXM2-16GB` (`96 GB`, `2 PIX x8 + 4 NV2`, `1,053 MHz`, `ECC 0/0/0/0/0/0`) Benchmarks**:
  - **`NL3-XXS` (`2.96 bpw`, `46.5 GB`)**: `3× NV2` **`187.24 tok/s`** (32K `3,528.2`) · `4× NV2` **`272.70 tok/s`** (`chain7c0.5`; 32K `5,841.5`).
  - **`NL3-CNY256` (`3.55 bpw`, `55.5 GB`)**: `4× NV2` S4 32K record **`5,850.1 tok/s`** (`5.61 s`, 16K `5,884.3`) · `4+1 PIX` DFlash2 `B=16` Base **`301.56`** / Uncensored **`276.16 tok/s`** (`commit 0.0065–0.0072 ms`, `poll_nr=0`; dedicated PCIe root port `318.64` / `315.47`).
  - **`T4-IQ4XS-IQ4NL` (`4.36 bpw`, `70.6 GB`) & `NL4` (`4.36 bpw`, `71.3 GB`)**: `5×` (`0` misses) `T4` `Hybrid 1+4` **`183.22`** (`PIX`: `174.15`) / `PP-5` `165.92` / 32K **`4,140.4`** · `NL4` `PP-5` **`173.58`** (`+7.7 tok/s` vs `T4` `PP-5`) / `Hybrid 1+4` `164.59` / 32K **`3,680.2 tok/s`**.
  - **`T5-Q5K-Q51` (`5.72 bpw`, `90.8 GB`)**: `4× NV2` offload `65.50` (32K `829.6`) → **`6×` (`96 GB`, `99.1%` VRAM) `151.89 tok/s` (`2.32×`)** · 32K **`1,185.5 tok/s`**.
  - **`T6-Q6K-Q80` (`7.21 bpw`, `114.2 GB`)**: `4× NV2` offload **`95.02 tok/s`** · `6×` offload **`87.28 tok/s`** · 32K **`659.9 tok/s`**.
  - **`Q8_0` (`8.50 bpw`, `133.7 GB` sharded)**: `4× NV2` single-PLX **`78.69 tok/s`** (multi-root PCIe x8 `877.5 MHz` baseline: **`88.14 tok/s`**, 32K `742.3`).
  - **Full 16-Bit `BF16` (`16.00 bpw`, `251.5 GB`)**: `vx gpu-kcheck` **`0 failure(s)`** · `4× NV2` offload **`32.29 tok/s`** · S4 `4K/16K/32K` **`171.9 / 271.9 / 333.6 tok/s`** (`98.3 s` for 32K, zero OOM).

### 한국어 요약 (`v0.1.4`)
- **멀티-스테이지 고비트 오프로드 OOM 수정 (`src/offload/engine_track.cuh`)**: 멀티-스테이지 `s3:grow` 여유 마진을 `96/32 MB → 192/128 MB`로 상향(`CTest 9/9 PASS`)해 고비트 `4×` 오프로드(`T6 95.02 tok/s`, 원본 16비트 `BF16 32.29 tok/s`)를 안정화.
- **실기 `6× Tesla V100-SXM2-16GB` (`96 GB`, `1,053 MHz`, `ECC 0`) 전 비트폭(`2.96 → 16.00 bpw`) 최종 실측 완료**: `NL3-XXS` `272.70`, `NL3-CNY256` 32K **`5,850.1` 신기록**, `T4`/`NL4` `5×` `183.22`/`173.58`, `T5` `6×` **`151.89` (`2.32×`)**, `T6` `4×` **`95.02`** / `6×` `87.28`, `Q8_0` `78.69`(`88.14`), 그리고 원본 16비트 **`BF16` `32.29 tok/s` · 32K `333.6 tok/s`** 실측 달성.

---

## [0.1.3] - 2026-11-30

### Full Precision-Spectrum (`1.5–16 bpw`) Volta `sm_70` Optimization & Pure-Volta Documentation Overhaul
- **AVX2 Inline High-Bit Offload Decoders (`src/offload/cpu_kernels.cpp`)**:
  - Replaced scalar `quant::dequant_row` fallback in `gu_rows_t` with bit-exact inline AVX2 decoders `dec_q4k`, `dec_q5k`, and `dec_q6k` (`max_abs = 0.000e+00`, 0 ULP vs reference).
  - Verified single-core EPYC speedups: **`Q4_K` `365.3 → 49.0 μs` (`7.46×`)**, **`Q5_K` `387.3 → 70.7 μs` (`5.48×`)**, **`Q6_K` `704.5 → 58.9 μs` (`11.96×`)**, alongside verified AVX2 `Q8_0` (`4.06 GB/s/core`) and `BF16` (`8.58 GB/s/core`) lanes.
- **Volta `sm_70` High-Bit GPU Kernel Coverage (`src/kern/dense_expert.cuh`, `src/arch/volta/arch_pf_gemm_hook.cuh`)**:
  - Added **`DN4<T_BF16>`** and **`DN4<T_F16>`** (`GB=256, AL=4, NC=17`, `44.16 KB` SMEM `< 48 KB`) to v4 `expert_down4_kernel`.
  - Extended Volta `sm_70` `T64` shared-unpack dynamic-`NB` MoE prefill hooks to **`Q5_0`, `Q6_K`, `Q8_0`, `BF16`, `F16`, `MXFP4`, `NVFP4`, `NL4_32`, and `NL4_16`**.
  - Verified live V100 `vx gpu-kcheck` (`0 failure(s)`), `-DVX_WERROR=ON` (`0` warnings), `CTest 9/9`, and `vx sim` (`21/21` rigs, `0` violations).
- **Zero-Flag 5-GPU Auto-Hybrid Planner (`src/multi/split_plan.cpp`)**:
  - Improved `--parallel auto` Auto-Hybrid split search so 5× V100-16GB (`1 PCIe + 4 NVLink`, `80 GB`) running `70.6 GB` 4-bit models (`T4-IQ4XS-IQ4NL` / `NL4`) automatically selects **`Hybrid 1+4`** (`[0,10) + [10,48)`) with zero manual flags.
- **Companion High-Bit Custom Quantizations (`karwin7664`) & Pure-Volta Documentation Audit**:
  - Built 300K-calibrated, `llama.cpp`-compatible high-bit Uncensored quantizations (`VX-P6-Uncensored-T5-Q5K-Q51`, `VX-P6-Uncensored-T6-Q6K-Q80`, sharded `VX-P6-Uncensored-Q8_0` with 2D `F32→BF16` upgrade) plus `VX-P6-Uncensored-NL4` and universal `mtp.vxd`.
  - Rewrote `README.md`, `docs/ARCHITECTURE.md`, `docs/ARCH_FORK_GUIDE.md`, `CONTRIBUTING.md`, and `profiles/volta/README.md` to reflect **VoltaXceed** exclusively as a dedicated **NVIDIA Volta (`sm_70`) Linux `x86_64` + CUDA 12.8/12.9** engine across the full **`1.5–16 bpw`** precision spectrum.

### 한국어 요약 (`v0.1.3`)
- **전 비트폭(`1.5–16 bpw`) Volta `sm_70` GPU/CPU 커널 최적화**: CPU 오프로드 AVX2 inline `Q4_K` (`7.46×`)·`Q5_K` (`5.48×`)·`Q6_K` (`11.96×`) 디코더 추가(`0.000e+00` bit-exact), `DN4<T_BF16>`/`DN4<T_F16>` 추가, Volta `T64` 공유 메모리 프리필 커널을 `Q5_0`/`Q6_K`/`Q8_0`/`BF16`/`F16`/`MXFP4`/`NVFP4`/`NL4`까지 전면 확장.
- **무플래그 5× V100 `Auto-Hybrid 1+4` 플래너 개선**: 4비트(`T4`/`NL4`, `70.6 GB`) 구동 시 별도 플래그 없이 `Hybrid 1+4` 자동 선택.
- **고비트 자체 양자화(`T5-Q5K-Q51`, `T6-Q6K-Q80`, 샤딩 `Q8_0`, `NL4`) 구축 및 순수 Volta(`sm_70`) 전용 문서 전면 개편**: 비-Volta 범용 보일러플레이트 및 `3~4 bpw` 한정 문구를 전면 제거하고 `1.5–16 bpw` 전 대역 지원·실측 자료를 반영.

---

## [0.1.2] - 2026-11-30

### Speculative Decoding (`DFlash2` Hybrid Fix) & Companion Model Benchmarks
- **DFlash2 Worker NUMA Affinity Fix (`src/spec/dflash2_cuda.cu`)**:
  - Updated `pin_thread_to_device_numa()` to parse the full PCIe `local_cpulist` range mask (e.g. `24-31,88-95`) instead of pinning solely to the node's first core (`std::atoi`), preventing single-core RT IRQ threads (such as PCIe `aerdrv`) from starving the DFlash2 background worker (`avg_main_commit_ms` `125.9 ms -> 0.010 ms`).
  - Enabled `nonblock_handoff = false` by default in single-auxiliary-GPU (`4+1`, `draft_device2 < 0`) hybrid mode unless `VX_DFLASH2_NONBLOCK` is explicitly overridden, eliminating `d=2` poll misses (`+8.5 tok/s` out-of-the-box).
- **Verified Base & Uncensored `NL3-CNY256` + Universal `mtp.vxd` + `vx-p6-ko-dflash2-gen3` Benchmarks**:
  - Verified `4× V100-SXM2 NVLink @ 1,053 MHz` (`#120` 12-prompt `512t`, quality-gated `relax 0.30`, `0` verifier mismatches vs S1 for committed policy): **Base `295.50 -> 318.64 tok/s`** (`2.78×`, Korean avg `290.7`), **Uncensored `297.48 -> 315.47 tok/s`** (`2.74×`, Korean avg `288.0`).

### 한국어 요약 (`v0.1.2`)
- **`dflash2_cuda.cu` 워커 NUMA 전체 코어 마스크 패치 및 `4+1` `nonblock_handoff` 자동 기본값 적용**: 단일 코어 IRQ 기아 스톨(`125.9 ms -> 0.010 ms`)을 근본 해결하고 무플래그 `4+1` 하이브리드에서 **Base `318.64 tok/s` · Uncensored `315.47 tok/s`** (`0 mismatches`) 달성.

---

## [0.1.1] - 2026-11-30

### Multi-GPU Serving & Volta 9-Topology Roofline Milestones
- **Async 2-Lane `PP` Concurrent Serving (`VX_PP_LANES`, zero-flag auto-probed)**:
  - Enabled `max_lanes() == 2` across `SpecEngine`, `GpuBackend`, and `Scheduler`, overlapping `Stage 0..N-2` and drafter execution behind `Stage N-1` in multi-GPU Pipeline Parallelism (`PP`) serving (`N >= 2`) with automatic 1L/2L contention probing (`+19%` to `+71%` throughput at unchanged `TTFT`).
- **Variable-bpw Tightest-Stage `PP` Prefill & OOM Guard**:
  - Raised `pc_avs` safety reserve (`0.35 GB`), raised `ws_lend` all-VRAM reserve tail (`240 MB`), capped `Prefiller` workspace via live `cudaMemGetInfo` (`cur_free - 144 MiB`), and enabled `sub = 512` on tight static-VRAM `PP` stages (`3.99×` 32K prefill recovery on `3×16 GB` `IQ3_XXS`).
- **Single-GPU & `PP` Prefill Acceleration & Exact-Mode Speculative Compatibility**:
  - Enabled runtime `libcublas` dense prefill GEMM on single-GPU and `PP` paths, vectorized `L4` staging, balanced prefill chunk splitting, RAII `cudaStreamEndCapture` unwind guards, and `--mode exact` MTP dispatch compatibility.
- **Verified 9-Topology Volta `sm_70` Milestones (Stock `877.5 MHz`)**:
  - `16+16+32 GB` Pure-PCIe `PP-3`: `N=8` **`192.4 → 329.7 tok/s` (`+71.4%`, forced 2L `334.7`)**, 32K `pf_hi` **`2,667 tok/s`**.
  - `2×16 GB` Pure-PCIe `PP-2`: `N=4` **`172.4`** / `N=8` **`160.1 tok/s`**.
  - `3×16 GB` NVLink `IQ3_XXS`: 32K `pf_hi` **`764 → 3,052 tok/s` (`3.99×`)**, `N=4` **`209.9`** / `N=8` **`187.5`** (forced 2L `200.0`).
  - `4×16 GB` NVLink `TP-4+EP-4`: 32K `pf_hi` **`5,437 tok/s`** (`IQ3_XXS` `5,611`), `N=8` **`527.8 tok/s`** (`TTFT 324 ms`).

### 한국어 요약 (`v0.1.1`)
- **무플래그 비동기 2-레인 `PP` 동시 서빙 (`VX_PP_LANES`)**, **가변 비트폭 최밀 스테이지 `PP` 프리필·OOM 가드**, **단일/`PP` `cuBLAS`·L4 벡터화 프리필**, **CUDA 그래프 캡처 RAII 예외 안전성 및 `--mode exact` MTP 호환 수정**, **Volta 9종 토폴로지 루프라인 검증 완료**.

---

## [0.1.0] - 2026-11-29

First public release of **VoltaXceed** — dedicated **NVIDIA Volta (`sm_70`)** 3-tier (`VRAM <-> RAM <-> SSD`) offloading inference engine for **Qwen3.8-Flash-Next**.

### Key Highlights
- **Hand-Tuned Volta `sm_70` Kernels (`src/arch/volta/`)**: `mma.sync.aligned.m8n8k4` FP16 Tensor Core kernels (`hc_tc_volta.cuh`, `l1x_tc2_volta.cuh`, `arch_pf_gemm_hook.cuh`, `arch_tc2_table.cuh`) with zero C++ compiler warnings under `-DVX_WERROR=ON` (`-Werror` / `/WX`) and zero `nvcc` warnings/remarks.
- **Zero-Flag Multi-GPU Parallelism (`--stages auto`)**: Full-VRAM `TP+EP` (NVLink 2.0 direct P2P & Pure-PCIe Zero-Bounce Host-L3 AllReduce with zero PCIe P2P DMA for strict `AMD-Vi`/`VT-d` IOMMU hosts), headroom-aware `PP`, and `Hybrid` (`PP` + NVLink `TP+EP`).
- **64K Long-Context Chunked Prefill & 3-Tier Offloading**: Verified up to `65,561` tokens (`ctx=67584`, `2,904.6 tok/s` on 4× V100-SXM2-16GB), 30+ GGUF formats from `IQ1_S`/`NL3` through `Q8_0` and `BF16`/`FP16`, OpenAI & Ollama HTTP server (`vx serve`) with loopback security hardening, `CTest 9/9`, `vx sim` (`0` violations), `ASan + UBSan` clean, and `--mode reproducible --check-invariance` (`0` mismatches).

### 한국어 요약 (`v0.1.0`)
- **VoltaXceed** (NVIDIA Volta `sm_70` 전용 3계층 오프로딩 추론 엔진) 최초 정식 릴리스.
- **제로-플래그 `--stages auto`**, **NVLink 2.0 및 순수 PCIe Host-L3 Zero-Bounce AllReduce**, **64K 롱컨텍스트 프리필**, **OpenAI·Ollama 호환 `vx serve` + 루프백 보안**, **`-DVX_WERROR=ON` 경고 0건 · `vx sim` 위반 0건 · `CTest 9/9` · `vx gpu-kcheck` 실패 0건 · 배치 불변성 불일치 0건** 검증 완료.
