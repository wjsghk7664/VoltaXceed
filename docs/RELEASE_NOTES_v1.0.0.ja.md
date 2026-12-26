# CUDAXceed v1.0.0 リリースノート — 全エコシステム統合 & 物理ルーフライン GA

<p align="center">
  <a href="RELEASE_NOTES_v1.0.0.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.0.ko.md">한국어</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.0.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

**CUDAXceed v1.0.0** は、**全 5 世代ネイティブ NVIDIA GPU アーキテクチャ**（**Volta `sm_70`**、**Turing `sm_75`**、**Ampere `sm_80/86`**、**Ada Lovelace `sm_89`**、**Blackwell `sm_100a/120a/121a`**）および **Pascal `sm_61`** ポータブル互換、すべての**フロンティア MoE/ハイブリッド & 汎用 Dense/VLM** モデルファミリー、さらに **10 個の特化ハブ・アンド・スポーク派生リポジトリ**すべてを単一の MIT ライセンス C++20/CUDA 単一信頼ソース（SSOT）へ統合した GA（一般提供）リリースです。

---

## 1. リリースハイライト

- **全 5 世代ネイティブアーキテクチャ + Pascal ポータブル互換**：
  - **Volta（`sm_70`）**：ネイティブ `HMMA.884`（`m8n8k4`）+ `VTQ 1.0`、TP=2/TP=4 Extreme Collectives、`Hy4.1-flash`（`6× V100`）、`DeepSeek-V4.1`、`NemoChonk-Flash-422B`、ゼロスピル `sm_70` Tensor Core プリフィル。
  - **Turing（`sm_75` — 新規専用パック & フォーク）**：`IMMA.8832` によるネイティブ **TuringQ（`TQ4`）** ビットスライス `W4A8`/`W4A4`（`cos >= 0.999978`、スピル `0 B`、Quadro RTX 6000 GEMM `190.3 T` / E2E `156.5 T`）、`IMMA.8816`、`HMMA.1688`、`<= 64 KiB` 静的 SMEM 上限厳守、新規 **`TuringXceed`**（`vx`）および軽量 **`TuringXceed-Dense`**（`txd`）フォーク追加。
  - **Ampere（`sm_80` / `sm_86`）**：ネイティブ `FITQ 1.0` & `FITQ-128` `IMMA` + INT4 TC プリフィル（`m16n8k64`）、`82-SM` Split-K、`Lamport` NVLink AR+RMSNorm、`100%` CUDA Graph デコード、Windows 11 WDDM コミットガードおよびデュアル NUMA CPU AVX2 ハイブリッドオフロード。
  - **Ada Lovelace（`sm_89`）**：テレメトリ駆動の **`Ada-Dual-8`**（`AdaPair-S8` Direct-IMMA + ゼロスクラッチ融合 & L2 常駐 `FP8 E4M3/128` QMMA + 適応型 L2 永続化、GPU 名ハードコーディング 0）。
  - **Blackwell（`sm_100a` / `sm_120a` / `sm_121a`）**：第 5 世代ブロックスケール `NVFP4`/`MXFP4`（`m16n8k64.kind::mxf4nvf4`）および `MXFP8`（`mxf8f6f4`）、ARM64 DGX Spark（`sm_121a`）UMA 対応、PCIe 5.0 ピン留め RAM+VRAM ゼロスワップ・マルチ GPU オフロード。
- **新規統合・ルーフライン収束モデルファミリー**：
  - **`Hy4.1-flash`（`220B` ハイブリッド Gated-MLA DSA+SWA + LatentMoE + 0-VRAM Engram RAM + `DFly2.1`）**：全 5 世代アーキテクチャ（`Volta`、`Turing`、`Ampere`、`Ada`、`Blackwell`）すべてでネイティブ特化。
  - **`NemoChonk-Nano-95B` & `NemoChonk-Flash-422B-Pruned`（`mistral5`）**：デュアルエンジン `FITQ 1.0` + `VTQ-mixed` + Blackwell `MXFP4` + ネイティブ `MTP`、可変長 `ffn_exp_ff`、ゼロスワップ・マルチ GPU オフロード。
  - **`DeepSeek-V4.1-Flash-1214`（`ds41`）**：CED MoE + `Engram-FP8` + ロスレス `DSpark` 投機デコード、`<｜DSML｜calls>` ツールパーサ、無変換生 SafeTensors / VTQ GGUF / `.vxds` 直読。
  - **`Qwen4-35B-A3B` & `Qwen3.8-Flash-Next 125.7B`（`qwen4exp`）**、**`Gemma 4 26B-A4B` MoE（`gemma4`）**、**汎用 Dense/VLM**（`Muse-Glimmer-1.5-30B`、`Gemma 4 12B/31B`、`Llama-3.3-70B`、`Qwen3-32B`、`Phi-3/4`、`EXAONE`、`Mistral`、`Command-R`）。
- **アーキテクチャ専用量子化コーデック & `FITQ 2.0` ロードマップ**：
  - `v1.0.0` は検証済みネイティブコーデック **`VTQ 1.0`**、**`TuringQ TQ4`**、**`FITQ 1.0`**、**`FITQ-128`**、**`NVFP4`**、**`MXFP4`**、**`MXFP8`**、**`NL3`/`NL4`** および 30 種以上の標準 GGUF フォーマットを提供します。
  - > [!NOTE]
    > **次期 `v1.1` ロードマップ**：専用 **`FITQ 2.0`** 量子化フォーマット対応は、次期 **`v1.1`** パッチ/マイナーリリースにて `CUDAXceed` および全 10 アーキテクチャフォークへ導入予定です。

---

## 2. 物理ルーフライン実機検証ベンチマークハイライト

全 12 実機リグ（13 マスターサマリープロファイル）の完全データ・計測条件・`E[τ]` 実測表：**[docs/BENCHMARKS.ja.md](BENCHMARKS.ja.md)**。

すべての実測は標準 TensorFold `sparkDash`（EN）+ `sparkDash-KO`（KO）、TTFT 分離 `vx-prefill`、ウォームアップ除外 Best-of-3（`--reps 4`）、厳密ロスレス検証（`--no-relax`）で計測しています。

| ハードウェアリグ（`SM`） | モデル・量子化 | 純粋プリフィル（`4K / 16K / 32K`、`tok/s`） | ロスレス RAW `T=0.0`（`平均 / 最大 tok/s`） | ロスレス投機 `T=0.0`（`平均 / 最大 tok/s`、`E[τ]`） | マルチユーザーサービング / 収束実証 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **6× Tesla V100-SXM2-16GB**（`sm_70`） | **`Hy4.1-flash`（`220B`）** `VTQ 3.1 bpw`（100% HBM2 + RAM Engram） | **`1,741.8 / 1,585.3 / 1,488.6`** *（8K：`1,656.2`）* | **`85.47 / 87.55`** *（C1：`14.88`）* | `DFly2.1`：**`130.46 / 180.91`**（`E[τ]` `3.51 / 5.77`） | 6 サイクル収束、`CUPTI dropped=0` |
| **1× Tesla V100-SXM2-16GB / PCIe-32GB**（`sm_70`） | **`Muse-Glimmer-1.5-30B`** `VTQ T3.5`（16G）/ `VTQ T4`（32G） | 32G：**`1,351.4 / 1,265.4 / 1,100.1`** | 16G：**`41.89 / 42.50`** *（C1 比 +65.4%）* | `DFlash2`：16G **`192.72 / 322.72`** · 32G **`180.38 / 339.94`**（`E[τ]` 最大 `15.94`） | 32G `C=16` 合計 **`420.29`** / 純デコード **`544.76`** |
| **1× / 2× Quadro RTX 6000 24GB**（`sm_75`） | **`Gemma-4-12B`** `VTQ`（1×）· **`NemoChonk-Nano-95B`** `VTQ 3.4 bpw`（2×） | 12B：**`1,623.4 / 1,250.7 / 940.6`** · 95B：**`2,032.8 / 2,007.7 / 1,970.7`** | 12B：**`56.64 / 57.77`** · 95B：**`127.39 / 137.63`** | 12B `DFlash2`：**`218.13 / 358.35`**（`E[τ]` 最大 `11.55`）· 95B `MTP`：**`138.12 / 161.68`**（`E[τ]` 最大 `3.18`） | `TuringQ TQ4` `W4A4` GEMM **`190.3 T`** / E2E **`156.5 T`**（`cos >= 0.999978`、スピル `0 B`） |
| **2× A100-SXM4-80GB NV12**（`sm_80`） | **`NemoChonk-Flash-422B`** `FITQ 1.0 + MTP-MXFP4`（100% HBM2e） | **`4,124.2 / 3,856.9 / 3,845.5`** *（C1：`1,266.1`）* | **`81.27 / 82.98`** *（C1：`42.19`）* | `MTP`：**`176.18 / 254.28`**（`E[τ]` `4.45 / 7.29`） | `C=16` steady **`1,194.81`** / overlap **`1,282.02`**、`CUPTI dropped=0`、スピル `0 B` |
| **2× A100-SXM4-80GB NV12**（`sm_80`） | **`Hy4.1-flash`（`220B`）** `VTQ 3.1 bpw`（`1×` / `2×`） | 1×：**`2,444.0 / 2,358.4 / 2,298.0`** · 2×：**`3,980.1 / 3,791.1 / 3,636.6`** | 1×：**`75.80 / 76.44`** · 2×：**`94.59 / 95.97`** | `DFly2.1 v2`：1× **`101.05 / 157.11`** · 2× **`137.55 / 217.53`**（`E[τ]` 最大 `6.27`） | 10 サイクル、100% CUDA Graph、`CUPTI dropped=0` |
| **2× A100-SXM4-80GB NV12**（`sm_80`） | **`DeepSeek-V4.1-Flash`** `VTQ-T3 + Engram-FP8 + DSpark` | **`2,075.6 / 2,582.8 / 2,662.8`** | **`70.75 / 106.22`** *（C1：`35.62`）* | `DSpark`：**`128.02 / 160.84`**（`E[τ]` `5.58 / 6.54`） | C5 収束（C4→C5 `<0.5%`）、`CUPTI dropped=0` |
| **1× RTX 3090 24GB**（`sm_86`） | **`Qwen4-35B-A3B-KO`** `FITQ 4.2 bpw` · **`Gemma-4-26B-A4B`** `UD-Q4_K_M` | G4-26B：**`2,555.9 / 2,026.8 / 1,556.7`** *（C1 比 8.72×/11.74×）* | Q4-35B：**`174.69 / 228.75`** · G4-26B：**`89.83 / 104.36`** | Q4 `DFlash2/DMTP`：**`331.72/508.00`** & **`356.09/482.89`** · G4：**`118.97 / 221.54`** | Q4 `C=16` steady **`1,803.87`** / overlap **`1,999.37`** |
| **1× RTX 3060 12GB Win11 WDDM**（`sm_86`） | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Muse-30B`** `FITQ 1.0` ハイブリッド | Q4：**`3,120.3 / 3,415.5 / 3,410.7`** · Muse：**`1,043.1 / 936.4 / 847.0`** | Q4：**`68.66 / 69.86`** · Muse：**`16.31 / 16.48`** *（+55.8%）* | Q4 `DFlash2`：**`140.35 / 203.38`** · Muse `DFlash2`：**`75.69 / 125.91`**（`E[τ]` 最大 `15.94`） | デュアル NUMA CPU AVX2 ハイブリッドオフロード + WDDM 安全 |
| **1× RTX 4090 24GB**（`sm_89`） | **`Qwen4-35B`** `FITQ 4.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Ada-NVFP4` | Q4：**`14,407.3 / 16,522.1 / 17,272.2`** · G12B：**`9,258.1 / 7,825.8 / 6,544.4`** | Q4：**`222.97 / 296.30`** · G12B：**`111.58 / 112.39`** · Muse：**`55.67 / 55.76`** | Q4 `DFlash2`：**`490.15 / 772.35`** · G12B：**`603.87 / 916.40`** · Muse：**`404.29 / 687.88`** | `C=16` Q4 **`2,894.87/3,178.73`** · G12B **`2,916.33/3,087.22`** · Muse **`1,888.63/2,591.13`** |
| **1× RTX 4060 Ti 16GB**（`sm_89`） | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Win16G` | Q4：**`4,786.2 / 5,263.2 / 5,294.9`** · G12B：**`2,615.7 / 2,192.8 / 1,802.8`** | Q4：**`96.92 / 134.98`** · G12B：**`37.26 / 37.43`** · Muse：**`19.53 / 19.54`** | Q4：**`221.31 / 322.25`** · G12B：**`218.97 / 312.34`** · Muse：**`150.38 / 238.36`** | G12B `C=16` 合計 **`987.41`** / 純デコード **`1,054.13`** |
| **1× RTX 5090 32GB**（`sm_120a`） | **`Qwen4-35B`** `FITQ 4.5 bpw` · **`Gemma-4-31B`** `NVFP4` · **`Llama-3.3-70B`** `Win32G` | Q4：**`20,603.3 / 23,962.8 / 25,670.0`** · G31B：**`8,084.9 / 5,920.4 / 4,248.4`** | Q4：**`282.96 / 369.35`** · G31B：**`76.23 / 76.79`** · 70B：**`47.01`** *（+52.5%）* | Q4 `DFlash2/DMTP`：**`552.28/866.72`** & **`590.16/818.73`** · G31B：**`496.00 / 870.27`** | `C=16` Q4 **`3,449.58/3,984.34`** · G31B **`3,849.86/4,133.64`** |
| **1× RTX 5060 Ti 16GB**（`sm_120a`） | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Win16G` | Q4：**`5,890.7 / 6,542.6 / 6,606.4`** · G12B：**`4,967.3 / 3,746.6 / 2,527.3`** | Q4：**`128.58 / 175.95`** · G12B：**`56.18 / 56.56`** · Muse：**`30.62 / 30.65`** | Q4：**`253.45 / 372.90`** · G12B：**`302.08 / 441.16`** · Muse：**`204.66 / 320.96`** | G12B `C=16` **`2,217.32 / 2,347.56`** · Q4 `C=16` **`1,482.06 / 1,649.53`** |
| **2× RTX 5090 64GB**（`sm_120a`、PCIe 5.0 x8） | **`NemoChonk-Flash-422B`** `MXFP4`（`184.2 GiB` + `MTP-MXFP4`、swap=0） | **`1,427.9 / 2,626.1 / 3,010.0`** *（4K ctx4k：`1,487.8`、C1 比 2.50×）* | C4B-LRU：**`30.52`** Struct / **`29.25`** Code *（C1 比 6.02×）* | `MTP`：**`36.46`** Struct（`8.10×`）/ **`34.24`** Code（`7.54×`）/ **`30.87`** JSON-Guided | `C=16` RAW steady **`76.11`** / overlap **`96.39`**、`CUPTI dropped=0` |

---

## 3. 実運用ユーザビリティおよび主要/破壊的統合変更

- **統合 `vx` エントリポイント & 透過的 Dense 自動委譲**：`vx serve` および `vx chat` は Dense 許可リストに適合する Dense モデルをフル DFlash-2 + プレフィックスキャッシュ経路へ透過的にルーティングし、スタンドアロン `*-Dense` リポジトリは `<alias>`（`vxd`/`txd`/`axd`/`adx`/`bxd`）と `vx` の両方を出力します。
- **全 11 ルートでのアトミック Router モード自動切替**：統合 `vx serve --models-dir` は `/v1/chat/completions`、`/v1/completions`、`/v1/messages`、`/v1/messages/count_tokens`、`/v1/responses`、`/api/chat`、`/api/generate`、`/v1/embeddings` の全ルートでアトミックな `acquire_api_for_request()` を採用し、ロック順序逆転や古いリース競合を解消しました。
- **厳密ロスレス既定（`--mode default`）およびコンテキスト超過時 HTTP 400**：ストリーミング時のコンテキスト超過で SSE ヘッダ送出前に HTTP `400 invalid_request_error` を返すことで、Claude Code / Cline / Roo Code / Open WebUI の自動圧縮（auto-compact）が正しく動作します。
- **Anthropic `/v1/messages` & エージェントコーディング完全整合**：非ストリーミングおよび SSE `message_start`/`message_delta` 双方で非重複の `input_tokens` と `cache_read_input_tokens` を正確に報告、閉じタグ必須の DeepSeek-V4.1 `<｜DSML｜calls>` パーサ、`"role": "developer"` 正規化、ターゲット KV と分離した DFlash-2 SWA ロールバック + `--reasoning-replay`（`VoltaXceed-Dense#10` および `#9`）、`presence_penalty`/`frequency_penalty` 伝播、Windows UTF-8 コンソール（`ReadConsoleW`）+ `SetConsoleCtrlHandler`。
- **Fail-Closed 安全性強化**：`scripts/fitq_strip_vision.py` は完全検証後に旧マニフェスト所有の古いシャードのみを削除、`Hy4` / `DS4.1` コンバータは不一致エキスパート型を拒否、`Hy4Engine::load` は 60 以上のランク別スクラッチ確保を全件検証、正規化マルチ GPU Lamport FP16 リダクションにより 6 GPU 間のビット完全一致を保証します。

---

## 4. 検証およびリリースゲート結果

| 検証ゲート | 検証結果 |
| :--- | :--- |
| **Linux 6 アーキテクチャ CUDA 12.9 ビルド（`70;75;80;86;89;120a`、GCC 13.3、`-DVX_WERROR=ON`）** | **247/247 ターゲット**、エラー 0、警告 0、**30/30 CTest**、`119,938` カーネル、64 KiB 超静的 SMEM カーネル `0` 件 |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9（`sm_86`）** | **236/236 ターゲット**、エラー 0、警告 0、**30/30 CTest** |
| **合成 GPU カーネル自己診断（`vx gpu-kcheck --synthetic` & `vx dense kcheck`）** | 実機 Tesla V100（`sm_70`）および RTX 3060（`sm_86` WDDM）で **0 failures** |
| **3 レーン実運用 E2E QA（`0 failed`）** | **178/178 合格**：Lane A Mock Linux+Win（`39/39`）、Lane B 実機 V100（`48/48` Gemma 4 31B+Vision+DFlash2 & `44/44` Qwen4-35B+DFlash2）、Lane C 実機 Win11 RTX 3060 WDDM（`47/47` Muse 30B+DFlash2） |
| **Codex PR レビューゲート v2.1（`gpt-6.3-astra`）** | 3 ラウンド上限（`max`/`high`、`-s read-only`）+ 最終 P1 5 件クローズ（`85c201a`）および行単位自己監査 → **`P0=0 / P1=0`** |
| **ライセンス & 帰属表示コンプライアンス** | MIT `LICENSE` + 更新済み `THIRD_PARTY_NOTICES.md` + `SPDX-License-Identifier: MIT` + 禁止ライセンス検査 **0 件** |

---

## 5. 10 フォークエコシステム メジャーバージョンアップ一覧

全 10 派生リポジトリは `scripts/export_fork.py --target all` により `CUDAXceed v1.0.0` SSOT から決定論的に同期され、統一メジャーバージョン **`v1.0.0`** へ引き上げられます：

| リポジトリ | スコープ | 対象 SM（`CX_ARCH_PACKS`） | バイナリ / エイリアス | 旧バージョン → 新バージョン |
| :--- | :--- | :--- | :--- | :--- |
| **`VoltaXceed`** | MoE + Dense | `sm_70`（`volta;portable`） | `vx`（+ スイート） | `v0.4.x` → **`v1.0.0`** |
| **`VoltaXceed-Dense`** | 軽量 Dense/VLM | `sm_70`（`volta;portable`） | `vxd` + `vx` | `v0.1.6` → **`v1.0.0`** |
| **`TuringXceed`** *（新規）* | MoE + Dense | `sm_75`（`turing;portable`） | `vx`（+ スイート） | *（初回）* → **`v1.0.0`** |
| **`TuringXceed-Dense`** *（新規）* | 軽量 Dense/VLM | `sm_75`（`turing;portable`） | `txd` + `vx` | *（初回）* → **`v1.0.0`** |
| **`AmpereXceed`** | MoE + Dense | `sm_80;sm_86`（`ampere;portable`） | `vx`（+ スイート） | `v0.7.3` → **`v1.0.0`** |
| **`AmpereXceed-Dense`** | 軽量 Dense/VLM | `sm_86;sm_80`（`ampere;portable`） | `axd` + `vx` | `v0.8.2` → **`v1.0.0`** |
| **`AdaXceed`** | MoE + Dense | `sm_89`（`ada;ampere;portable`） | `vx`（+ スイート） | *（初回）* → **`v1.0.0`** |
| **`AdaXceed-Dense`** | 軽量 Dense/VLM | `sm_89`（`ada;ampere;portable`） | `adx` + `vx` | `v0.1.0` → **`v1.0.0`** |
| **`BlackwellXceed`** | MoE + Dense | `sm_100a/120a/121a`（`blackwell;ampere;portable`） | `vx`（+ スイート） | *（初回）* → **`v1.0.0`** |
| **`BlackwellXceed-Dense`** | 軽量 Dense/VLM | `sm_120a/121a`（`blackwell;ampere;portable`） | `bxd` + `vx` | `v0.4.0` → **`v1.0.0`** |

---

## 6. コミュニティコントリビューターへの感謝

`v1.0.0` エコシステムの品質向上に協力してくださった外部コントリビューターの皆様に感謝いたします：

- **`@moamoa-code`**：`AmpereXceed-Dense#3`（`kCodeT6` 向け `kWTiles=4` + `carveout=100` および高 SM Split-K）および `AmpereXceed-Dense#4`（オプトイン・ビット完全一致 GPU packed→scaled-plain8 アンパック）。
- **`@roger-`**：`VoltaXceed-Dense#8`（`VXD_DECODE_SPLIT` 制御の Split-K Flash-Decoding）。
- **`@canyn-8`**：`BlackwellXceed-Dense#4`（RTX 5070 Ti 16 GB Win16G 実測ベンチマークおよび `docs/rtx5070ti-win16g.md` 再現ガイド）。
- **`@USSUERNAME`**：`VoltaXceed#63`（スパース VTQ MoE プリフィルの cuBLAS スキップ最適化）および `VoltaXceed#58`（トークン logprobs）。
