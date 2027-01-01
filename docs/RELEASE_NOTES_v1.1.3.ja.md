# CUDAXceed v1.1.3 リリースノート — Volta・Ampere・Hopper（`sm_70` / `sm_86` / `sm_90a`）特化量子化フォーマット（`VXQ` / `ATXQ` / `TXQ` / `HXQ` / `XQ-KV v2` / `FITQ 2.0 MoE`）物理ルーフライン最適化

<p align="center">
  <a href="RELEASE_NOTES_v1.1.3.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.3.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.3.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

**CUDAXceed v1.1.3** は、CUDAXceed 専用特化量子化フォーマット（**`VXQ`**・**`ATXQ`**・**`TXQ`**・**`HXQ WGMMA+TMA`**・**`XQ-KV v2`**・**`FITQ 2.0 MoE & Dense`**）全般に対する 2 段階の実機物理ルーフライン最適化パッチです。**`Tesla V100-SXM2-16GB`（`sm_70`）**、**`RTX 3060 12GB`（`sm_86`）**、**`H100 80GB HBM3`（`sm_90a`）** の実機上で 6 アーキテクチャ（`sm_70/75/80/86/89/90a`）のローカルスピル `0 B` と全合成・E2E 無損失整合性（`0 failure(s)`）を検証済みです。

---

## 1. 主なハイライト

### 1.1 Hopper `sm_90a` 特化量子化ルーフライン（`1× H100 80GB HBM3`、`132 SMs`）

- **4 段 TMA 2D+1D `HXQ WGMMA`（`src/arch/hopper/hxq_wgmma_sm90.cuh`）**：
  - `ncu` で特定した K ループ内の 524 万回に及ぶ直列グローバルスケール `LDG`（`stalled_long_scoreboard 70.3%`）を 4 段 TMA 1D SMEM スケールパイプラインへ完全置換し、コンシューマ K ループのグローバル `LDG 0 回`・分岐 `0` を達成。Tensor Core 稼働率を `5.5×`（`6.75% → 37.22%`、GateUp ピーク約 `680 TOPS`）へ引き上げました。
  - `199 KiB` SMEM の 4 段 `128×256` 2× A 再利用スーパーカーネル（`k_hxq_wgmma_s8_128x256_tma_sm90<OutSegT, CONST_B_SCALE>`）、`2:2` `I2F:exact22` 昇格バランス、コンパクト `unroll 1` `OutSeg4` 境界エピローグ、および `TXQ` で K ループ `b_sc` TMA とタイル当たり 64 回の `FMUL` を省略する `CONST_B_SCALE=true` 高速経路を追加しました。
- **高 SM（`sm_cnt >= 80`）占有率およびクロスオーバー調整（`src/dense/kern/gpu_fitq_sm86.cuh`）**：
  - `kFitqLmArgmaxMaxChunks` を `256 → 1024` へ拡張（マルチパス `stage2` リダクション）、Hopper 2-pass WGMMA 切替点を `M >= 32 → M >= 128`（`VX_HXQ_HOPPER_MIN_M`）へ引き上げ、`M=1` 向けに 8-warp Split-K（`VXQ`/`ATXQ`）と 4× CTA 占有率（`TXQ` `GateUp`）を追加、`M=33..64` L2 常駐の A/B 実測最適既定値（`VX_XQ_M64_TILE`：`VXQ`/`ATXQ` は `mode=2`、`TXQ` は `mode=0`）を設定しました。
- **`1× H100 80GB HBM3`（`sm_90a`、`Qwen3-8B`、INT8 KV、`T=0.0`、`lossless=yes`）実測値**：

| フォーマット | シナリオ | ベースライン（Cycle 0） | v1.1.3（最終） | 改善幅 |
| :--- | :--- | ---: | ---: | ---: |
| **`VXQ_T2`**（`2.43 bpw`） | `M=1` Decode (agg / pure) | `308.3 / 347.6 tok/s`（`TTFT 49.4 ms`） | **`381.2 / 408.5 tok/s`**（`TTFT 13.2 ms`） | **+23.6% / +17.5%**（`3.74×` TTFT） |
| **`VXQ_T2`**（`2.43 bpw`） | `~5K` Prefill TTFT | `783.6 ms` | **`208.3 ms`**（`~24.0K tok/s`） | **`3.76×`** |
| **`VXQ_T2`**（`2.43 bpw`） | `C=64` Decode (agg / pure) | `1,903.8 / 2,237.3 tok/s` | **`3,229.9 / 5,597.6 tok/s`** | **`2.50×` pure_dec** |
| **`ATXQ_T2`**（`2.43 bpw`） | `M=1` Decode (agg / pure) | `259.4 / 286.9 tok/s`（`TTFT 49.5 ms`） | **`353.0 / 374.1 tok/s`**（`TTFT 12.4 ms`） | **+36.1% / +30.4%**（`3.99×` TTFT） |
| **`ATXQ_T2`**（`2.43 bpw`） | `~5K` Prefill TTFT | `785.1 ms` | **`209.1 ms`**（`~23.9K tok/s`） | **`3.75×`** |
| **`ATXQ_T2`**（`2.43 bpw`） | `C=64` Decode (agg / pure) | `1,445.3 / 1,636.0 tok/s` | **`3,416.5 / 6,137.5 tok/s`** | **`3.75×` pure_dec** |
| **`TXQ_T2`**（`2.32 bpw`） | `M=1` Decode (agg / pure) | `241.8 / 267.2 tok/s`（`TTFT 49.5 ms`） | **`297.4 / 312.8 tok/s`**（`TTFT 13.3 ms`） | **+23.0% / +17.1%**（`3.72×` TTFT） |
| **`TXQ_T2`**（`2.32 bpw`） | `~5K` Prefill TTFT | `791.8 ms` | **`216.1 ms`**（`~23.1K tok/s`） | **`3.66×`** |
| **`TXQ_T2`**（`2.32 bpw`） | `C=64` Decode (agg / pure) | `977.6 / 1,054.3 tok/s` | **`3,262.3 / 5,893.3 tok/s`** | **`5.59×` pure_dec** |

### 1.2 `XQ-KV v2` バッチ Tensor-Core プリフィルおよび決定論的マルチ CTA 平均（`gpu_xq_kv_v2.cuh`・`hybrid_engine.cu`・`tp2_engine.cu`）

- 8-CTA/head × 16-M-stripe 決定論的 FP32 `k_xq_kv2_compute_head_means_fast` / `_batch_fast`（`hybrid_engine.cu` と `tp2_engine.cu` の双方に接続）、Stage-0 マルチシーケンス因果 Tensor-Core バッチプリフィル、CUDA Graph `xq_kv` 長バケットハッシュ、Short-KV 低占有ガード、および `sm_80+` 1-launch バッチ展開 + `k_flash_batch_prefill_m16n8k16_d128_sm86` 融合経路（`n_seqs >= 4`、`max_seq_toks < 512`、`D=128`、非スライディング）を導入し、`C=64` の `7,056` 回ランチストーム（`31.3 ms`）を `72` 回（`1.34 ms`、**`23.3×`**）へ削減しました。
- **`XQ-KV v2`（`Qwen3-8B VXQ_T2 + --kv-xq3`、`T=0.0`、`lossless=yes`）実測値**：
  - **H100（`sm_90a`）**：`C=64` Decode `1,116.3 / 1,223.5 →` **`2,945.9 / 4,955.0 tok/s`（`4.05×` pure_dec）**、`C=16 ~2.5K` Batched PF `wall 6,436.5 / TTFT 362.7 ms →` **`1,579.9 / 79.2 ms`（`4.07× / 4.58×`）**、`C=4 ~5K` Batched PF `wall 3,465.2 / TTFT 751.3 ms →` **`919.1 / 172.1 ms`（`3.77× / 4.37×`）**。
  - **V100（`sm_70`、160W 制限）**：`C=16 ctx=4096` KO `635.27 →` **`774.36 tok/s`（+21.9%、`pure_dec 957.84`）**、EN `746.41 →` **`831.48 tok/s`（+11.4%、`pure_dec 975.19`）**、`C=16 ~2.5K` Batched PF `agg 13.96 / TTFT 4,335 ms →` **`63.24 tok/s`（+353%） / `828.3 ms`（`5.23×`）**、`C=4 ~5.1K` Batched PF `agg 5.87 / TTFT 10,131 ms →` **`28.56 tok/s`（+386%） / `1,821.2 ms`（`5.56×`）**。
  - **RTX 3060（`sm_86`）**：`C=16 ctx=4096` EN `458.17 →` **`628.83 / 750.48 tok/s`（+37.2%）**。

### 1.3 `FITQ 2.0 MoE & Dense` マルチアーキテクチャ・ルーフライン（`gpu_fitq2_moe.cu`・`gpu_fitq2.cu`・`ds41`/`qwen4`）

- `M=1` 2 段レジスタプリフェッチ二重バッファ + Gate↔Up ピンポン + Split-K 占有率向上、`sm_75`/`sm_80+` 2 段 `cp.async` XOR-Swizzle IMMA、Volta `sm_70` `HMMA.884` グループ化 MoE（`G_MAX=16`）、`32 MiB` L2-Strip 2 パスプリフィル（`M >= 128`）、Hopper `sm_90a` 3-WG `128×256` TMA+WGMMA（`M >= 128`）、`M=4..32` 4-warp Split-K（`k_fitq2_packed_a8_imma_splitk16`）、疎な `M=16` MoE グループ化ゲート（`VX_FITQ2_MOE_GRP_MIN_AVG=2`）、厳密な `gu_grid_y`/`dn_grid_y` 上限（`M=256` 時の空 CTA を 88–97% 削減）、`ds41`/`qwen4` のペア・トリプル射影向け共有 Block-128 A8 量子化、および `gpu_fitq2.cu` の Turing `sm_75` IMMA・Ada `sm_89` Block-128 FP8 プリフィルを追加しました。
- **`VX_FITQ2_MOE_BENCH=1` 実測値（全 3 GPU とも `0 failure(s)`）**：
  - **H100（`sm_90a`、`132 SMs`）**：`MoE Qwen4-35B-A3B` `M=16` `0.274 →` **`0.216 ms`（`667.4 GB/s`、+26.9%）**、`M=256` `0.390 →` **`0.325 ms`（`546.5 GB/s`、`39.6 TOPS`、+20.0%）**、`Dense 4096×4096 fq3` `M=1 / 16 / 256` **`0.018 / 0.021 (3.19×) / 0.055 ms (156.2 TOPS, 1.78×)`**、`fq4` **`0.018 / 0.019 (3.05×) / 0.056 ms (153.0 TOPS, 1.77×)`**。
  - **V100（`sm_70`、160W 制限）**：`MoE` `M=1` `0.120 →` **`0.090 ms`（+33.8%）**、`M=16` `1.066 →` **`0.849 ms`（+25.5%）**、`M=256` `2.275 →` **`1.239 ms`（`10.40 TOPS`、+83.7%）**、`Dense fq3` `M=256` `15.5 →` **`20.28 TOPS`（+30.8%）**。
  - **RTX 3060（`sm_86`）**：`MoE` `M=1` `0.293 →` **`0.173–0.198 ms`（+48–69%）**、`M=16` `1.661 →` **`0.932 ms`（+78.4%）**、`M=256` `2.250 →` **`1.432 ms`（+57.1%）**、`Dense fq3` `M=1` `0.142 →` **`0.050 ms`（`2.83×`）**、`M=256` `8.55 →` **`19.93 TOPS`（`2.33×`）**、`fq4` `M=256` `7.89 →` **`19.71 TOPS`（`2.50×`）**。

### 1.4 `XQ v4.0`（`VXQ` / `ATXQ` / `TXQ`）Volta・Ampere 改善（`gpu_xq_v22.cuh`・`ada_*.cuh`・`turingq_imma4_sm75.cuh`）

- `VXQ` 2 段 `cp.async`（`sm_80+`、`sm_75` 4 B スピル同時解消）、Volta `sm_70` `ATXQ` `M=2..47` `HMMA.884` 接続、Ada FP8 の `sm_90a` デッドスピル除去（`56 B / 8 B`）とホスト fail-closed ガード、マルチ GPU・グラフキャプチャ安全な `turingq_device_sm_count()` を適用しました。
- **`Qwen3-8B`（INT8 KV、`T=0.0`、`lossless=yes`）実測値**：
  - **RTX 3060（`sm_86`）**：`VXQ_T2` `C=16` `501.78 →` **`721.00 / 869.86 tok/s`（+43.7%）**、`~5K` PF `1,718.7 →` **`2,126.5 tok/s`（+23.7%）**、`ATXQ_T2` `C=16` `689.89 →` **`776.05 / 950.42 tok/s`（+12.5%）**、`TXQ_T2` `M=1` `78.99 →` **`84.57 tok/s`（+7.1%）**。
  - **V100（`sm_70`、160W 制限）**：`ATXQ_T2` `C=16` `579.91 / 660.85 →` **`796.20 / 967.60 tok/s`（+37.3% / +46.4%）**、`VXQ_T2` `C=16` **`843.86 / 1,035.65 tok/s`**。

---

## 2. ビルド・スピル・自己監査・クロスプラットフォーム検証マトリクス

| 検証対象 | ハードウェア / ツールチェーン | 検証結果 |
| :--- | :--- | :--- |
| **4 ドメイン行単位自己監査（Self-Audit）** | 全 17 コード変更ファイル（`+9,287 / -865` 行） | P0 1 件（`k_hxq_wgmma_fp8_sm90` 未宣言ストライド）、P1 3 件（`axd_kcheck` Test 7e Path 0a カバレッジ、`Fitq2ActScratch::ensure_mid_a8` デバイス追跡、Hopper WGMMA 先行確保・フォールバックエラー伝播）、P2/P3 ハードニング 10 件を全修正 |
| **Codex PR レビューゲート（`gpt-6.3-astra`）** | 読み取り専用 R1（`max`）→ R2（`high`）、`origin/main..d1ae21b` | R1 で P1 1 件（`k_hxq_wgmma_s8_sm90` 非 TMA フォールバックのパディング済みスケールストライド不整合）を検出 → `d1ae21b` 修正（HXQ `sm_90a` 5 カーネル全 `0 B` スピル）→ R2 **`# READY TO MERGE`（`P0=0 / P1=0`）** |
| **Linux CUDA 12.9（`70;90a`、`-DVX_WERROR=ON`）** | `epyc-server` GCC 13 + CUDA 12.9 | 警告 0 / エラー 0、**`39/39` CTest 100% PASS**（`vx-audit-ptxas-spills`・`vx-kernel-stack-ratchet`・`vx-export-fork-selftest` 含む） |
| **6 アーキテクチャ `ptxas -v`・`cuobjdump` スピル監査** | `sm_70 / 75 / 80 / 86 / 89 / 90a` | `gpu_fitq2_moe.cu` 6/6 アーキテクチャ **`0 bytes spill`**、Phase 2 新規カーネル全種 **`LOCAL:0`** |
| **実機 GPU カーネル整合性（`kcheck`）** | `H100 80GB`（`sm_90a`）・`V100`（`sm_70`）・`RTX 3060`（`sm_86`） | `vx gpu-kcheck --synthetic` + `vx dense kcheck` 全 3 アーキテクチャで **`0 failure(s)`** |
| **Windows MSVC（`/W4 /WX`、`sm_86`）** | VS 2022 BuildTools + CUDA 12.9 | `vx.exe`・`axd-host-tests.exe` **ALL HOST TESTS PASS（`0 failures`）** |
