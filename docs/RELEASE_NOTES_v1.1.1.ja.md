# CUDAXceed v1.1.1 リリースノート — Hopper `sm_90a` Cycle 11b・`2× H200` フル VRAM Cycle 2、`DeepSeek-V4.1` 真のマルチスロット連続バッチ処理、`XQ v4.0` / `XQ-KV v2` およびコミュニティ PR（`#21`・`#24`）

<p align="center">
  <a href="RELEASE_NOTES_v1.1.1.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.1.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.1.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

**CUDAXceed v1.1.1** は、Hopper `sm_90a` アーキテクチャパックを **1× H100 80GB SXM5 Cycle 11b** および **2× H200 141GB HBM3e NV18 100% フル VRAM Cycle 2** ルーフライン収束段階へ引き上げ、`DeepSeek-V4.1-Flash`（`ds41`）向けの **真のマルチスロット連続バッチ処理（`M = B` 常駐 KV、最大 `16` スロット）** を正式実装し、**`XQ v4.0`** と **`XQ-KV v2`**（`#25`・`#26`）、`@USSUERNAME` 氏による **コミュニティ PR 2 件**（`#21`・`#24`、マルチアーキテクチャガード付き）、ならびに CUDA 12.8/12.9 および CUDA 13.x 対応の `nvcc --list-gpu-code` 自動プローブを統合したパッチリリースです。

---

## 1. リリースハイライト

### 1.1 Hopper `sm_90a` Cycle 11b（`1× H100 80GB SXM5`）および `2× H200 141GB HBM3e` フル VRAM Cycle 2

- **ネイティブ `MXFP8` WGMMA（`VX_HOPPER_MXFP8_WGMMA=1`、`0 B` スピル）**：
  - `GgmlType::MXFP8`（`33 B / 32 要素`）を厳密な指数シフト Block-128 E4M3 ストリッピングで `128×128` / `128×256` FP8 WGMMA（`TMA 2D + PDL`）へ供給し、`1× H100 80GB SXM5` で **`667.0 TFLOPS`**（`0.32 ms`）、`2× H200 141GB SXM5` GPU 0 / GPU 1 で **`695.9 / 700.8 TFLOPS`**（`0.31 ms`）を実測しました（`4096×5120×5120`、`vx gpu-kcheck --synthetic` Test 17 および `vx dense kcheck` `0 failures`）。
- **1× H100 80GB HBM3 SXM5 Cycle 11b ルーフライン（`CUPTI dropped=0`、`STL=0`）**：
  - **`Muse-Glimmer-1.5-30B-FITQ2-16G-32k`** *（W1、100% HBM3、INT8 KV）*：4K/16K/32K プリフィル **`11,951.1 / 10,899.1 / 9,839.0 tok/s`**（C0 比 `7.01× / 6.51× / 6.00×`）、`M=1` RAW **`133.58 tok/s`**、`C=16` RAW 合計 **`908.65`** / 純粋 **`1,036.84`**（C0 比 `6.59×`）。
  - **`AX-Muse-Glimmer-1.5-30B-NVFP4`** *（W2、`W4A8-FP8` WGMMA、100% HBM3、INT8 KV）*：4K/16K/32K プリフィル **`12,235.0 / 10,956.6 / 9,896.4 tok/s`**（`6.58× / 6.01× / 5.57×`）、`M=1` RAW **`127.74 tok/s`**（`5.81×`）、`C=16` RAW 合計 **`1,106.24`** / 純粋 **`1,248.65`**（C5 比 `+40.2% / +43.4%`）。
  - **`VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw`** *（W3、QSA `br4/br8` ITS デッドロック修正 + V2 Q8 GEMV/Q8S HC、`VX_HOPPER_W3_Q8_V2=1`）*：4K/16K/32K プリフィル **`23,262.9 / 20,747.8 / 19,212.5 tok/s`**、ロスレス `DFlash2-B16` `T=0.0` EN Struct **`826.59 tok/s`**（`E[τ]=9.07`）、EN Code **`690.58`**（`8.94`）、KO Struct **`742.73`**（`8.47`）、`T=0.7` EN Code **`667.92`**（`9.81`）、`C=16` RAW **`1,260.41`** steady / **`1,328.43`** overlap-dec。
  - **`BX-NemoChonk-Nano-95B-Uncensored-MXFP4`** *（W4、100% HBM3）*：4K/16K/32K プリフィル **`13,189.2 / 13,254.0 / 12,175.6 tok/s`**（`6.68× / 6.75× / 6.31×`）、`M=1` RAW **`209.61`**（任意 `VX_HOPPER_M5_MOE_R1=1` で `213.30`）、ロスレス `MTP` `T=0.0` EN Struct **`373.41`**（`E[τ]=2.90`）、`C=16` RAW **`1,252.93`** steady / **`1,316.92`** overlap-dec。
  - **単一 H100 大規模 MoE オフロード（`W5` / `W6`）**：`NemoChonk-422B-MXFP4` 32K プリフィル **`2,816.2 tok/s`**、`MTP` Struct **`62.71`**、`C=16` RAW **`152.04`**；`DeepSeek-V4.1-Flash-1214-VTQ-T3`（自動コールドスティール）ロスレス `DSpark` KO Struct **`49.08 tok/s`**（`E[τ]=6.35`）、EN Struct **`44.46`**（C0 比 `+18.8%`）。
- **`2× NVIDIA H200 141GB HBM3e SXM5 NV18` 100% フル VRAM Cycle 2（`CUPTI dropped=0`）**：
  - **`NemoChonk-Flash-422B-Pruned-MXFP4`** *（W5、`TP+EP-2` NV18、100% HBM3e `179.95 GB`、事前逆量子化 FP16 密シャドウプール `VX_M5_HOPPER_DENSE_F16=1`、フラグ不要 `mistral5` Auto-DP バイパス）*：4K/16K/32K プリフィル **`6,023.7 / 6,235.8 / 6,103.9 tok/s`**（厳密 `next=1095/1009/27602`）、`M=1` RAW **`115.33`**（`45 ms` TTFT）、ロスレス `MTP` EN Struct **`166.72`**（C1 全 7 種 KO Code **`229.33`**）、フラグ不要 `C=16` RAW Struct **`578.54`** steady / **`642.69`** overlap-dec（C1 自動 DP `168.75` 比 `3.81×`、C1 TP+EP 比 `+34.0% / +32.0%`）。
  - **`VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3`** *（W6、`TP+EP-2` NV18、100% HBM3e `15,360/15,360` エキスパート、`lamport2=0ULP`、`P4B coop4`、自動 `pf_super=16384`、`PINNED_RAM` Engram-FP8 + `VRAM` DSpark）*：4K/16K/32K プリフィル **`6,241.0 / 7,920.9 / 8,227.0 tok/s`**（C1 比 `+55.5% / +56.3% / +52.3%`、既定 `VX_HOPPER_DS41_MHC_TF32=0`、厳密 `next=223/685/4693`）、`M=1` RAW **`130.00`**（`38 ms` TTFT）、ロスレス `DSpark` `T=0.0` EN Struct **`320.41`**（`E[τ]=6.35`）、KO Struct **`322.38`**（`6.35`）、KO Code **`305.03`**（`6.51`）、`T=0.7` EN Struct **`295.26`**（`6.35`）。

### 1.2 `DeepSeek-V4.1-Flash`（`ds41`）真のマルチスロット連続バッチ処理（`M = B` 常駐 KV、最大 `16` スロット）

- **アーキテクチャおよびカーネル（`src/ds41/`、`src/arch/hopper/hopper_ds41_sm90.cu`、`src/serve/ds41_backend.cpp`）**：
  - 従来の直列 1 スロット KV スワップデコードをストライド `[S, ...]` GPU 常駐スロット別 CSA2 KV（`win_kv_cache`、`compress_kv`、`index_k`、L2/L8/L14 `r=2` キャリーオーバー）へ刷新し、`ds41_select_resident_kv_slots()`（`VXDS_RESIDENT_KV_SLOTS` 上書き対応、最大 `kDs41MaxSlots = 16`）で自動決定することで、フル VRAM 環境では 16 スロット全常駐を実現しつつオフロード環境での `GpuExpertPool` 圧迫を防止しました。
  - 1-GPU / PP / `TP+EP-2`（`lamport2=0ULP`） / `TP+EP-4`（`lamport4`）の全トポロジーで単一パス `forward_decode_batch(M = B)` を実装し、スロット別バッチ RoPE・window-KV・圧縮器・scatter・indexer・CSA2 スパースアテンションカーネル（Hopper `sm_90a` `k_hop_ds41_csa2_sparse_attn_d512_sm90`：`108–110 regs`、`0 B` スピルを含む）を搭載しました。
  - `Ds41Backend` の既定サービングスロットを `8` に引き上げ（`--slots` / `--max-active` 最大 `16` 対応、`vx chat` は明示的に `slots=1` 維持）、O(1) ゼロコピー `ensure_slot_resident_locked`、ピン留め LRU 退避、`dspark_kv_stale` ガード、さらに Codex 検証済みのスロット 0 プリフィル復旧分離および `kv_global_reset_epoch_` 同期を導入しました。
- **実機 GPU 統制 A/B 検証（`VX-DeepSeek-V4.1-Flash-1214-VTQ-T2`、`ctx=4096`、`T=0.0`、`PINNED_RAM` Engram-FP8）**：
  - **`4× Tesla V100-SXM2 16GB`（`sm_70`、PP-4、VRAM 常駐 `37.4%` + CPU AVX2 オフロード）**：`C=1` **`30.14 tok/s`**、旧直列 `C=8`（`VXDS_RESIDENT_KV_SLOTS=1`）**`29.09 tok/s`**（`0.97×`）、新真 `M = B` バッチ `C=4` **`61.60 tok/s`**（`2.04×`）、`C=8` **`78.45 tok/s`**（**`C=1` 比 `2.60×` / 旧直列 `C=8` 比 `2.70×`**）、`C=16`（`kv_slots=16`）**`80.40 tok/s`**（`34.94` `C=1` 比 `2.30×`）、ピン留め LRU 退避（`8` スロット / `4` 常駐）**`52.80 tok/s`**（`36.60` 比 `1.44×`）、`DSpark` `C=1`（`63.66`）→ `C=4` バッチ（`61.38`）→ `C=1`（`63.54`、完全一致復帰）。
  - **`2× Tesla V100-SXM2 16GB` `TP+EP-2`（`lamport2=0ULP`、VRAM 常駐 `13.9%`）**：`C=1` `32.27` → `C=8` バッチ **`51.01 tok/s`**（`1.58×`、`8/8` 正常出力）。
  - *注記*：`docs/BENCHMARKS.ja.md` の `2× H200` Cycle 2 `C=8` 値（`80.14 tok/s`）はバッチ化前の直列 1 スロットスワップ経路での記録であり、`2× H200` での真 `M = B` バッチ再測定は未計測です。

### 1.3 `XQ v4.0`・`XQ-KV v2` および CUDA 13 互換性

- **ネイティブ `XQ v4.0` および `XQ-KV v2`（`#25`・`#26`）**：ゼロバリア 4-warp `dp4a`、1 ローンチ FA+Rot128、144 グループ混合 VXQ（`VXQ v2.1` / `ATXQ v2` / `TXQ v1`）、ネイティブ `XQ-KV v2`、`sm_75+` VXQ IMMA プリフィルおよび MoE AVX2 INT8 オフロードを統合しました。
- **CUDA 12.8/12.9・CUDA 13.x 自動プローブ（`CMakeLists.txt`）**：`enable_language(CUDA)` の前に `nvcc --list-gpu-code` を照会し、CUDA 13.x では廃止済み `sm_61`/`sm_70` フラグなしで `sm_75..sm_121a` をビルドしつつ、CUDA 12.8/12.9 では Volta `sm_70` を含む全アーキテクチャをビルドします。

---

## 2. 統合されたコミュニティ PR

`CUDAXceed v1.1.1` へ Volta `sm_70` 最適化 PR 2 件をご貢献いただいた **`@USSUERNAME`** 氏に感謝いたします（コミット作成者履歴を保持し、全 7 アーキテクチャで `cc==70` ガードを検証済み）：

- **`@USSUERNAME`**（**`CUDAXceed#21`**）：Volta `sm_70` FP16 デコード（`dp4a` / `HMMA.884`）およびバッチサービング改善。
- **`@USSUERNAME`**（**`CUDAXceed#24`**）：Volta `sm_70` `Q4_K` / `Q6_K` / `Q8_0` Tensor Core プリフィル・デコード最適化。

---

## 3. ビルド・テスト・レビュー検証マトリクス

| 検証項目 | ハードウェア / ツールチェーン | 検証結果 |
| :--- | :--- | :--- |
| **Linux CUDA 12.9（`70-real;90a-real`、`-DVX_WERROR=ON`）** | `epyc-server` GCC 13 + CUDA 12.9 | **`257/257` ターゲット**、警告・エラー 0、**`39/39` CTest 100% PASS**、`vx-export-fork-selftest` **`12/12` PASS** |
| **Windows MSVC 19.44（`/W4 /WX`）+ CUDA 12.9** | Windows x64（`86-real`、`-DVX_WERROR=ON`） | 警告・エラー 0、`vx-ds41-rdma-fixture` PASS（既定および `VXDS_RESIDENT_KV_SLOTS=1`）、RTX 3060 `ds41_multislot_kcheck` **0 failures** |
| **スピル監査（`cuobjdump -res-usage`）** | `sm_70` + `sm_90a` オブジェクト | `hopper_ds41_sm90`：**0 / 143** non-zero stack/local（`108–110 regs`）；新規・変更 `ds41_kernels` 全件 **0 B** spill/stack |
| **実機 Volta `sm_70` カーネル検証** | Tesla V100-SXM2 16GB（`vx gpu-kcheck --synthetic`） | **0 failure(s)**（`ds41_multislot_kcheck` `S=8 B=8 pos=0..16385`、`worst_max_abs=6.104e-05`、`worst_relL2=9.121e-05`） |
| **リリース前 PR レビューゲート** | Codex PR Review Gate v2.1（`gpt-6.3-astra`、`-s read-only`） | Round 1（`max`）P1 2 件解消（`7d1b788`）→ Round 2（`high`、スコープ固定）**`# READY TO MERGE`（`P0=0 / P1=0`）** |
