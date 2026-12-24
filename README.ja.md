# VoltaXceed

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <a href="#対象範囲と動作要件"><img src="https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg" alt="Target: NVIDIA Volta sm_70" /></a>
  <a href="docs/CLI_AND_ENV.md#1-build-instructions-linux-x86_64--volta-sm_70--cuda-128--129"><img src="https://img.shields.io/badge/CUDA-12.8%20%7C%2012.9-blue.svg" alt="CUDA 12.8 | 12.9" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>

**VoltaXceed** は、**NVIDIA Volta (`sm_70`: Tesla V100 16/32 GB、Titan V)** GPU 専用に設計されたスタンドアロン C++20/CUDA 推論エンジンです。

- **対応モデル**: **Qwen4-35B-A3B**、**Qwen3.8-Flash-Next (120B)**、**Mistral 5 (`95B` および `Flash-422B`)**、**DeepSeek-V4.1-Flash** を最高スループットで実行します。
- **カーネルとオフロード**: ネイティブ **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** Direct-`HMMA.884` Tensor Core カーネルおよび自動 3 階層 `VRAM ↔ Pinned RAM ↔ SSD` オフロードを搭載。
- **投機的デコードとサービング**: 投機的デコード（`DFlash2-B16` / `DMTP` / ネイティブ `MTP`）、プロンプト認識型 `--lang-guard`、および OpenAI/Anthropic/Ollama 互換 HTTP サーバーを提供。

**クイックジャンプ:** [クイックスタート](#クイックスタート) · [1,000+ tok/s ショーケース](#volta-sm_70-ショーケース-tesla-v100-で-100226-toks) · [純定格ベンチマーク](#標準-100-工場出荷定格クロック実測ベンチマーク) · [最適構成チートシート](#最適構成チートシート-sm_70-v100) · [v0.4.5 の新機能](#v045-の主な変更点) · [ドキュメント一覧](#ドキュメント一覧)

---

## Volta `sm_70` ショーケース: Tesla V100 で `1,002.26 tok/s`

<p align="center">
  <img src="assets/voltaxceed_qwen4_1000tok_live.gif" alt="VoltaXceed Live 1,000+ tok/s Decode on NVIDIA Tesla V100" width="92%" />
</p>

**`6× Tesla V100-SXM2-16GB`**（`4× TP-EP-4` ターゲット + `2×` デュアル GPU `DFlash2-B16` ルックアヘッド、`100% ALL-VRAM`、`ECC DBE = 0`）上で **`Qwen4-35B-A3B-KO`**（[VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) · [VTQ 1.0](https://github.com/wjsghk7664/VTQ)）を実行した実測結果:

- **クロック調整（`volta-doctor`、工場出荷 `300 W` TDP および定格 VFE 電圧範囲内）**:
  - シングルストリーム緩和受容（`C=1`、`T=0.0`、`--relax 0.30 --relax-prose 0.10`、`v0.4.2` 以前の緩和プロファイル）: **`1,002.26 tok/s`**（`E[τ]=11.59`、`3/3` 回すべて `> 1,001 tok/s`、`TTFT = 62.0 ms`）
  - **100% 厳格ロスレス（`v0.4.2` デフォルト / `--no-relax`）**: **`886.28 tok/s`**（EN Code）/ **`872.72 tok/s`**（KO Struct）— ターゲットと `256/256` 完全一致
  - **`T=0.7` ロスレスサンプリング**: **`804.50 tok/s`**（KO Struct）
  - **純粋プリフィル（`vx-prefill --opt-in pf_hi`）**: **`10,148.6 tok/s`**（`4K`、`0.404 s`）· **`8,699.7`**（`16K`）· **`8,537.0`**（`32K`）
- **100% 工場出荷定格クロック（`300 W` TDP、`877.5 MHz` HBM2、`<= 1,530 MHz` SM、無オーバークロック）**:
  - 緩和受容（`4+2`、`--relax 0.30 --relax-prose 0.10`）: **`797.67 tok/s`**（`E[τ]=10.52`）· **厳格ロスレス（`v0.4.2` デフォルト / `--no-relax`）**: **`748.34 tok/s`**（`4+1`）/ **`745.71 tok/s`**（`4+2`）
  - **純粋プリフィル（`4K`）**: **`9,297.7 tok/s`**（`0.441 s`）
- 全 10 ドメイン表、ハードウェア詳細、および再現手順: **[docs/SHOWCASE_QWEN4_1000TOK_V100.md](docs/SHOWCASE_QWEN4_1000TOK_V100.md)**（[volta-doctor](https://github.com/wjsghk7664/volta-doctor)）

---

## クイックスタート

### 1. ビルド（Linux `x86_64`、CUDA 12.8 / 12.9、GCC 13–14）

```bash
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-volta -j
```

> [!NOTE]
> ビルドマシンに Volta GPU がない場合は、`-DVX_CUDA=OFF` を指定することでホスト専用ツール（`ctest`、`vx sim`、`vx inspect`、`vx plan --cards ...`）をビルドできます。

### 2. 量子化済みモデルと投機ドラフターの取得

```bash
# キュレーション済み Hugging Face プリセット一覧を表示（レジューム + SHA-256 検証対応）
./build-volta/vx pull --list

# Qwen4-35B-A3B VTQ 5.1bpw + 推奨 Block-16 DFlash2 ドラフター
./build-volta/vx pull qwen4-vtq-5.1bpw --dir ./models/qwen4-vtq51 --yes
./build-volta/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16 --yes
```

<details>
<summary><b>キュレーション済みコンパニオンモデル &amp; ドラフター一覧（Hugging Face: <code>karwin7664</code>）</b></summary>

- **Qwen4-35B-A3B** *（公式 Dec 7 MTP `e45bb95` 内蔵 + `DFlash2-B16` + コミュニティ GGUF 対応）*:
  - **VTQ 1.0（`2.2 → 5.1 bpw`、エンコーダー: [wjsghk7664/VTQ](https://github.com/wjsghk7664/VTQ)）**: [5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw)、[4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw)、[4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw)、[3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.7bpw)、[3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.4bpw)、[2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.8bpw)、[2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw)
  - **Block-16 ドラフター**: [DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16)（`790 MB`、`vx pull qwen4-dflash2-b16`、推奨）、[DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16)（`vx pull qwen4-dmtp-b16`）、[DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4)（`vx pull qwen4-dmtp-v4`）
  - **FITQ-128 および `Q8_0`**: [FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw)（`vx pull qwen4-4.2bpw`）、[FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw)、[FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw)、[Q8_0](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0)（コア `38.13 GB`）
- **Qwen3.8-Flash-Next（`120B MoE`、`mtp.vxd` 同梱）**:
  - **VTQ 1.0**: [3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw)（`55.05 GB`、`vx pull flash-vtq-3.4bpw`、`64 GB` / `1×` / `2×` 標準ベースライン）、[5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-5.1bpw)（`96 GB`）、[4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.2bpw)（`80 GB` `1+4` ハイブリッド）、[2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.2bpw)（`48 GB`）
  - **FITQ-128 および `NL3`**: [FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw)（`vx pull flash-3.4bpw`）、[NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256)（`55.5 GB`）、[NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS)（`46.5 GB`）
- **Mistral 5（`NemoChonk-Nano-95B-A7B-Preview`、`mistral5` + `mistral5_mtp`）**:
  - ルーティング MoE エキスパートに `VTQ 1.0`（`VTQ_T2..T5`）、密層/アテンション/ヘッドに `Q8_0`/`F16`/`BF16`/`F32` をサポート。サイドカー `mistral5_mtp` は `mistral5.mtp.file` から自動検出
- 完全カタログ: **[docs/MODELS.md](docs/MODELS.md)**

</details>

### 3. ハードウェア確認・対話・HTTP サーバー起動

```bash
# 1. V100 GPU 構成、公開 VX_* 環境変数、3 階層メモリプランを確認
./build-volta/vx probe
./build-volta/vx env
./build-volta/vx plan ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf --notice

# 2. インタラクティブ端末チャット（厳格ロスレス・グリーディ）
./build-volta/vx chat /path/to/model-00001.gguf \
  --stages auto --lang-guard auto --temperature 0 --no-relax

# 3. OpenAI / Anthropic / Ollama 互換 HTTP サーバー（127.0.0.1:8080、/metrics & ストリーミングツール呼び出し対応）
./build-volta/vx serve /path/to/model-00001.gguf \
  --stages auto --lang-guard auto \
  --temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05 \
  --host 127.0.0.1 --port 8080
```

> [!TIP]
> **出力品質 & 言語ガード:**
>
> - **純韓国語チャット** *（不要な英語・外国語混入を遮断し、コード・英語質問時は自動解除）*: `--lang-guard auto-ko-only`
>
> - **グローバル英語専用** *（ハングル・CJK を遮断 + 純英語 64K ドラフト語彙を自動選択）*: `--lang-guard auto-en`
>
> - 推奨サンプラー設定（`repetition_penalty=1.0`、任意で `--dry-multiplier 0.6`）とクライアント設定: **[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)**

---

## 対象範囲と動作要件

VoltaXceed は汎用フレームワークではなく、意図的に Volta（`sm_70`）へ特化しています:

- **GPU**: NVIDIA Volta `sm_70`（`Tesla V100-SXM2 / PCIe 16/32 GB`、`Titan V 12 GB`）。
- **プラットフォーム**: Linux `x86_64`（`AVX2`）、**CUDA 12.8 / 12.9** *（CUDA 13.x は `sm_70` 非対応）*、NVIDIA プロプライエタリドライバ **`< R590`** *（`nvidia-open` は Volta 非対応）*。
- **対応アーキテクチャ**:
  - **`qwen4exp`**: `Qwen4-35B-A3B`（`40L / 256E`）および `Qwen3.8-Flash-Next`（`48L / 512E`）— **44 種類の重みフォーマット**（`1.5–16 bpw`: `VTQ_T2..T5`、`FITQ-128`、`NL3`/`NL4`、標準 GGUF `IQ3_*..Q8_0/BF16`）。
  - **`mistral5`**: `NemoChonk-Nano-95B-A7B-Preview`（`40L`）および `NemoChonk-Flash-422B-A24B-Preview`（`52L`: `40× GDP + 12× Sparse MQA/DSA`、`512E` 可変 `pad128` `VTQ` / ニューロン主順 `VTQ_NM`、Tekken v15、`mistral5_mtp`、2 サーバー RoCEv2 RDMA `vx m5-aux-worker` および `vx m5-pp-worker`）。
  - **`deepseek_v41`**: `DeepSeek-V4.1-Flash`（`40L / 384E`、CSA2、`Engram` RAM サイドカー、マルチティア `VTQ` `Opt265`、`DSpark-3L` + `TreeSpark`、2 サーバー RoCEv2 RDMA `vx ds41-aux-worker` および `vx ds41-pp-worker`）。
- **CI と再現性**:
  - GitHub Actions によりホストビルド（`-DVX_CUDA=OFF`、`CTest 12/12`）、ASan+UBSan、および `sm_70` CUDA 12.9 コンパイルチェック（`-DVX_WERROR=ON`）を検証しています。
  - 実機ベンチマークは [`benchmarks/prompts/`](benchmarks/prompts/README.md)（`SHA256SUMS.txt`）のコミット済みプロンプトを使用します。詳細は [docs/BENCHMARKS.md](docs/BENCHMARKS.md#6-reproducing-benchmarks--verification-gates) を参照してください。

---

## `v0.4.5` の主な変更点

- **Mistral 5 汎用トポロジ適応型マルチステージハイブリッド `TP × PP` & 2 ノード `40GbE RoCEv2 PP` + ネイティブ `mistral5_mtp`（`--pp-peer`、`vx m5-pp-worker`）**:
  - 単一ノード純粋 `PP-N`、単一ノードハイブリッド `TP × PP`、2 ノード `40GbE/RoCEv2` 異種クラスタ全体で NVLink クリーク・PCIe P2P／厳格 IOMMU 境界・混載 VRAM 層を自動検出し、厳密 DP レイヤー分割、ステージ別 CUDA Graph（`graph=pp-stage+mtp`）、専用 Q4S ドラフター `lm_head`（`q4h=1`）、`0`-RTT ピギーバックコミットに対応しました。
  - **トポロジ適応型パイプライン方向（`Remote-Head → Local-NV4-Tail`、`VX_M5_PP_REMOTE_HEAD=auto`）**: 高帯域な `4× NVLink4` ノードへ `lm_head`（`V/4`）と 1-Graph 融合 `mistral5_mtp`（`d=3..6`）をローカル配置します。`9× V100` `NemoChonk-Flash-422B`（`100.0%` All-VRAM、環境変数 0、厳格ロスレス）で `T=0.0` **`88.79 tok/s`** / `T=0.7` **`88.45 tok/s`** 10 ドメイン平均（最大 **`137.90 tok/s`**、`RAW 54.21` 比 `256/256` ビット一致）、`C=8` **`196.26 / 214.09` overlap-dec**、`32K` 純粋プリフィル **`3,315.8 tok/s`**（`VX_M5_PP_REMOTE_HEAD=0` 時 **`3,892.7 tok/s`**）を達成。
- **Mistral 5 シリコン下限キャンペーン（Wave 1A–3B）**:
  - ソート済みバケット＆可変バンド `StridedBatched` cuBLAS MoE、Sequence-Parallel MoE、Volta `HMMA.884` LM-Head（`N_TILES ∈ {1,2,4}`）、マルチタイル `Q8S HMMA`（`R <= 32`）、フラット行 32 スロット検証プール（`-176 MB/GPU`）を実装。
  - **`Nano-95B 4.2bpw`**（`4× V100` NVLink2）: `4K/16K/32K` プリフィル **`7,313.7 / 6,615.8 / 6,837.0 tok/s`**（`chunk=4096`）、`C=1` **`417.94 tok/s`**（`6×` **`428.74`**）、`C=16` 1-Graph ロスレス **`1,162.05 / 1,353.09 tok/s`**。
  - **`Flash-422B VTQ_NM`**（`9× V100` `4+2+3R` `100%` All-VRAM）: プリフィル **`2,615.5 / 2,590.1 / 2,525.3 tok/s`**、`T=0.0` **`147.69 平均 / 220.39 最大 tok/s`**、`T=0.7` **`138.29 tok/s`**、`C=8` **`298.28 / 318.97 tok/s`**。
- **DeepSeek-V4.1-Flash 2 ノード RoCEv2 PP（`32K` プリフィル `3,894.7 tok/s`）& Volta `sm_70` ハイパー吸収**:
  - `9× V100` `DeepSeek-V4.1-Flash` 2 ノード PP で `100%` All-VRAM（CPU オフロード `0%`）、`4K/16K/32K` プリフィル **`2,204.8 / 3,465.7 / 3,894.7 tok/s`**、`T=0.0` ロスレス **`123.83 tok/s`**（`DSpark` + `TreeSpark`）を達成。
  - 対称 `LL16`、トポロジ適応型 `VX_DECODE_DCP`、`2D` KV ブロックテーブル、CUDA OOM 障害隔離 + `DFlash2` eager フォールバック、公開 `VX_*` 環境変数 `148` 種、`vx plan` トポロジアドバイザーを統合（[CHANGELOG.md](CHANGELOG.md)）。

<details>
<summary><b>過去リリースのハイライト（<code>v0.4.4</code> · <code>v0.4.3</code> · <code>v0.4.2</code> · <code>v0.4.1</code> · <code>v0.4.0</code> · <code>v0.3.9</code> · <code>v0.3.8</code> · <code>v0.3.7</code> · <code>v0.3.6</code> · <code>v0.3.5</code>）</b></summary>

### `v0.4.4` — デフォルト有効 `pf_hi` プリフィル & 標準 `llama.cpp` GGUF cuBLAS MoE

- `--mode default` で 1 パス FP16 Tensor Core S4 プリフィル（`pf_hi`、`KL_mean = 9.87e-3`）をデフォルト有効化し、厳格モード（`exact`/`lossless`/`reproducible`）では 2 パス `HiLo` を維持。
- 4 ストリーム LPT `cublasGemmBatchedEx` MoE プリフィルを全標準行主順 GGUF 形式（`Q4_K`..`Q8_0`/`IQ4_XS`/`F16`/`BF16`）へ拡張し、`120B` `w_cache` 行数上限を `16384` に引き上げ。

### `v0.4.3` — `4× V100-32GB NVLink` `VX_PF_TPEP_CUBLAS=1` プリフィル修正

- TP+EP プリフィル、Mistral 5、`DFlash2Engine` 全体の `cublasSetStream_v2` ワークスペースリセット不具合を修正。
- バリア前 `pf_tpep_cublas_prewarm()`、バリア中 `no_alloc` ガード、NVLink GPU バリア上の高速中断用マップドホスト `abort_flag` を追加。
- `x_hi_ext`/`can_hc_f16_io` 破損ガードおよびモデル別 64K cuBLAS VRAM 余裕計算を追加。

### `v0.4.2` — 100% ロスレスサービング既定化、Tool/Think 堅牢化 & 障害分離

- `vx serve --mode default` の既定を 100% ロスレス投機受容へ変更（`relax_r=0.0, relax_r_prose=0.0`；緩和時は `--mode fast` または `--relax`）。
- Qwen4・Mistral 5 双方で `--mode lossless`/`--mode exact` 時の FP32 KV を強制。
- 思考/推論同期とツールブロック `<think>` ガードおよびマルチトークン投機予算クランプを統合。
- 回復可能なリクエスト単位障害を分離し、`KvTier::Ram` オーバーフロー、WDDM NVML クランプ、CUDA 13.x `fitq.h` を修正。

### `v0.4.1` — コミュニティパッチリリース（`#49/#50/#52/#54/#55/#57/#61/#62`）

- `auto-ko-only` Qwen 推論プリアンブルおよび `<think>` 制御タグ修正（`#50`）、`4096` All-VRAM PP V-regime プリフィルチャンク化（`+20–53%`、`#52`）。
- 多数派 NUMA 共有ホストメールボックス & `HostL3Reducer` ローカリティ（`#54`）、`PfHyperI8sBlk128` ワイヤ形式（`#55`）。
- マルチ GPU `vx-prefill --logits-out`/`--kl-ref`（`#57`）、`--mode exact` 検証基準の公開（`#61`）、リリース別 [コミュニティベンチマーク](docs/COMMUNITY_BENCHMARKS.md)（`#49`、`#62`）。

### `v0.4.0` — ネイティブ Volta `Mistral 5`（`NemoChonk-Nano-95B-A7B-Preview`）& 非対称ハイブリッド `TP(N)+EP(N+K)`

- **専用 6-TU モジュラー `src/mistral5/` エンジン**:
  - `40L` ハイブリッド（`32× GDP + 8× Sparse MQA/DSA`、`3` ストリーム Wide Residual、`VTQ 1.0` 上の `512E` Latent MoE）。
  - `R_BLK=8` 省レジスタ GEMV/LM ヘッド、ゼロスタック `HMMA.884` VTQ/DSA/GDP プリフィル、**Tekken v15（`tekken-num3`）**、`[THINK]` / 並列 `[TOOL_CALLS]` サービング。
- **マルチスロット（`wb=1..4`）1-Graph GPU 融合 `MtpChain + Verify`**:
  - ピン固定ホスト `token_embd` マッピング（`0 B` VRAM）、結合 `MtpWarmupVerIdx` CUDA Graph ウォームアップ、バッチ化 24 B `LL8` argmax ブリッジ。
  - `DFlash2` `SlotSnapshot` および `/v1/status`（`engine_detail`）。
- **汎用非対称 `TP(N)-NVLink + EP(N+K)-Asym` + `LL128_BF16`**:
  - 全 40 層の Mixer+Dense を純粋 `N× NVLink` クリークに配置（`4× NVLink` では `LL128_BF16`）。
  - `K` 枚の PCIe GPU 上で Direct-PUSH リング & 2 スライス非同期 P2P プリフィルにより Routed-MoE を並列実行。
  - `6× V100` `4+2` `5.1bpw` プリフィル: **`5,200.1 / 4,794.9 / 4,567.1 tok/s`**（`TP-EP-6` 比 `1.97×`）、カードあたり KV 余裕 `+2.34 GB`。
  - `6× V100` `4+2` `5.1bpw` デコード: **`267.79 tok/s`** ロスレス、**`449.78 tok/s`** `C=4` 適応緩和。
- **真の `S3` CPU+GPU ハイブリッドオフロード**:
  - `60` スレッド NUMA インターリーブ AVX2+FMA `int8` VTQ CPU MoE（`T=5..32` マルチセルタイル）と GPU VRAM ヒットの並列実行。
  - 非同期 LFU/LRU 動的キャッシュ + VRAM 常駐 MTP CUDA Graph。
  - `1× PCIe`: **`101.85 tok/s`** ロスレス（`11.6×`↑）、**`1,639.4 tok/s`** `4K` プリフィル；`2× PCIe`: **`163.86 tok/s`** ロスレス（`7.4×`↑）。
  - `gpu-kcheck`（`bit_diffs=0`）および `C=4` `--check-invariance`（不一致 `0`）通過。

### `v0.3.9` — Wave 1–4 バックポート、適応緩和、7 モード KV、HiCache & 実行時 LoRA

- **適応可変緩和受容（`VX_ADAPTIVE_RELAX=1`）**: 高受容率時の静的緩和オーバーヘッドを解消（`4× V100` `EN Struct` **`732.1 tok/s`**、`KO Struct` **`765.6 tok/s`**、`2× V100 120B` `EN Prose` **`131.6 tok/s (+13.1%)`**）。
- **ロスレス文法ジャンプフォワード（`VX_GRAMMAR_JUMP=1`）& Suffix 2.0**: `4× V100` ロスレス `EN Guided JSON` **`467.7 tok/s (+21.9%)`**、`KO Guided` **`487.2 tok/s (+19.4%)`**、`--no-reuse` 対応 `SharedSuffixPool`（`KO Struct` **`744.4 tok/s`**）。
- **省 VRAM、7 モード KV & HiCache**: `DFlash2` Volta `m8n8k4` Q4、Volta `m8n8k4` 融合 `lm_head+argmax`、`Q4`+1-bit QJL / `K16V8` / `K8V4` + `KvTier::Ram`、HiCache L2 RAM + L3 NVMe（`.vxp`）。
- **API・サンプラー・ビルド高速化**: Anthropic `/v1/messages`、ライブ `/v1/models/swap`、実行時 GGUF LoRA（`/v1/lora`）、`--ko-en-penalty`、Top-N-Sigma / XTC、12-TU No-RDC ビルド。

### `v0.3.8` — 全トポロジ Volta プリフィル Wave 1–3（純定格最大 `+61.6%`）

- `128×128` XOR スウィズル `HMMA.884` QSA インデクサー、2 ステージ ゼロスピル WY GDN、2D 除算レス `Q8_0` 逆量子化 + `EPI_SILU_DIV4`、4 ストリーム LPT `cuBLAS` MoE、永続 `TpEpHostStaging`、`VX_PF_LASTDEAD=1`。
- `Qwen4-35B` `4× NVLink2`: **`14,531 / 13,756 / 13,525 tok/s`** `pf_hi`（`--mode fast` で **`15,082 / 15,986 tok/s`**）；`2× PCIe` `4K` **`+61.6%`**；`120B` **`7,818 / 7,639 tok/s`** `--mode fast`。

### `v0.3.7` / `v0.3.6` / `v0.3.5` — 言語プロファイル、精度プリセット & VTQ Direct-HMMA ルーフライン

- **`v0.3.7`**: `--lang-profile ko`（`auto-ko-only` / `force-ko-only`）および英語特化 `DFlash2-B16` A/B 実測（`Qwen4-35B` **`806.46 tok/s`** EN Code、`120B` `4+1` **`570.29 tok/s`**）。
- **`v0.3.6`**: 統合 `--mode lossless` / `--mode fast`、個別制御フラグ（`--route-tau`、`--pf-far-topk`、`--dry-multiplier`）、`--lang-profile ko-en|en|latin`、純英語 64K ドラフト語彙（EN カバレッジ `99.86%`、OOV `14.4×` 削減）。
- **`v0.3.5`**: Volta `HMMA.884` 因果 FlashAttention-2、ゼロスピル 4-way 融合 `Gate+Up+SiLU` Direct-`VTQ` MoE プリフィル、SMEM ステージング 128B VTQ 逆量子化（`631 GB/s`）、Sequence-Parallel `TP-EP` プリフィル、`chain7`/`chain6` VR MTP、GPU/AVX2 `int64` 文法ビットマスク。

</details>

---

## 標準 100% 工場出荷定格クロック実測ベンチマーク

以下の結果はすべて `sparkDash`（EN）+ `sparkDash-KO` スイートを用い、**100% 工場出荷定格クロックで直接実測**した数値です:

- **定格条件**: `877.5 MHz` HBM2、`<= 1,530 MHz` SM、`300 W` SXM2 / `250 W` PCIe TDP、`ECC DBE = 0`、ウォームアップ除外 Best-of-3、環境変数オーバーライドなし。
- **モード開示**:
  - `v0.4.2` 以降、`vx serve` と `vx bench` は **100% ロスレス**投機受容（`relax_r=0.0`）を既定とします。
  - 下表の `Fast T=0.0` / `Relaxed T=0.0` 列は `v0.4.2` 以前の適応緩和プロファイル（`--relax 0.30 --relax-prose 0.10`）の参考値です。
- **純粋プリフィル**:
  - `vx-prefill` + `pf_hi`（`v0.4.4` 以降既定有効；`v0.3.8` 記録は `--opt-in pf_hi`）による TTFT 分離計測。
  - `--mode fast` 使用時、`4× NVLink 2.0` は **`14,517.8 / 15,082.1 / 15,985.7 tok/s`**（`Qwen4-35B`）および **`6,764.3 / 7,817.8 / 7,639.3 tok/s`**（`120B`）に到達します。
- **詳細表**: 10 ドメイン全表、`v0.3.9` A/B 比較、`KL` 95% 信頼区間は **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** を参照してください。

### 1. 代表 6 トポロジ `qwen4exp`（`Qwen4-35B` & `Qwen3.8-Flash-Next 120B`）

| モデル (`VTQ 1.0`) | V100 トポロジ（定格） | 並列化 & ドラフター | **ロスレス `T=0.0`** (`Peak` · `Code` · `E[τ]`) | **ロスレス `T=0.7`** (`Peak` · `Code`) | **Fast `T=0.0`** (`Peak` · `Code`) | **純粋プリフィル `4K / 16K / 32K`** (`tok/s`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **`Qwen4-35B`** (`5.1bpw`) | **`1× V100-16GB`** (PCIe + RAM) | Single `VR` + AVX2 `i8`, `DFlash2` | **`391.55`** (`291.82`, `7.97`) | **`351.90`** (`229.02`) | **`387.74`** (`288.04`) | **`4,246.9` / `4,720.6` / `4,450.8`** |
| **`Qwen4-35B`** (`5.1bpw`) | **`2× V100-16GB`** (Pure PCIe) | `TP-EP-2` (`host`, `0` miss, `DFlash2`) | **`530.83`** (`529.51`, `9.11`) | **`470.52`** (`389.19`) | **`531.59`** (`531.14`) | **`5,622.7` / `5,574.7` / `5,564.3`** |
| **`Qwen4-35B`** (`5.1bpw`) | **`4× V100-16GB`** (NVLink 2.0) | `TP-EP-4` (`0` miss, `DFlash2`) | **`742.02`** (`742.02`, `9.33`) | **`662.74`** (`607.96`) | **`787.69`** (`787.69`) | **`14,530.9` / `13,755.8` / `13,525.0`** |
| **`Flash-Next 120B`** (`3.4bpw`) | **`1× V100-16GB`** (PCIe + RAM) | Single `VR` + AVX2 `i8`, `mtp.vxd` | **`178.02`** (`115.50`, `7.97`) | **`168.15`** (`103.15`) | **`179.38`** (`112.78`) | **`1,147.9` / `1,914.8` / `1,876.5`** |
| **`Flash-Next 120B`** (`3.4bpw`) | **`2× V100-16GB`** (Pure PCIe) | `PP-2` (`host` + AVX2 `i8`, `mtp.vxd`) | **`271.43`** (`179.42`, `7.15`) | **`248.68`** (`188.55`) | **`257.35`** (`183.73`) | **`1,503.0` / `2,541.3` / `2,755.2`** |
| **`Flash-Next 120B`** (`3.4bpw`) | **`4× V100-16GB`** (NVLink 2.0) | `TP-EP-4` (`0` miss, `mtp.vxd`) | **`405.07`** (`344.93`, `7.50`) | **`382.58`** (`346.52`) | **`403.31`** (`377.70`) | **`6,702.4` / `6,533.6` / `6,178.0`** |

> **なぜ `120B` の標準ティアに `VTQ-3.4bpw` を採用しているのか？**
>
> コア容量 `55.05 GB`（実効 `3.50` bpw）により、`4× 16 GB`（`64 GB`）V100 環境へ `100%` All-VRAM 収容できる最高精度の `VTQ 1.0` ティアであるためです。
>
> エキスパートミス `0` 回と十分な `f16` KV 余裕を両立できます。

### 2. Mistral 5（`NemoChonk-Nano-95B-A7B-Preview`、`mistral5` + `mistral5_mtp`）純定格サマリー

定格 `V100-SXM2-16GB`（`300 W` TDP、`877.5 MHz` HBM2、`ECC DBE = 0`、`sparkDash` / `sparkDash-KO` 非 JSON 6 ドメイン；詳細表: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md#25-mistral-5-nemochonk-nano-95b-a7b-preview-verified-pure-stock-volta-sm_70-benchmarks)**）での直接実測:

| トポロジ (`VTQ 1.0`) | 常駐率 & 並列化 | **RAW `T=0.0`** | **ロスレス MTP `T=0.0`** (`Peak` · `Code` · `E[τ]`) | **ロスレス MTP `T=0.7`** (`Peak` · `Code`) | **緩和 `T=0.0`** (`Peak` · `Code`) | **純粋プリフィル `4K / 16K / 32K`** (`tok/s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`1× V100-16GB`** (`4.2bpw`) | `S3` (`21.1–23.2%` VRAM + AVX2 `i8` + MTP Graph) | `74.81` | **`101.85`** (`78.15`, `2.91`) | **`98.12`** (`66.77`) | **`117.27`** (`90.29`) | **`1,639.4` / `1,542.2` / `1,449.9`** |
| **`2× V100-16GB`** (`4.2bpw`, PCIe) | `TP-EP-2` `S3` (`52.4–55.8%` VRAM + `LL8_BF16`) | `105.93` | **`163.86`** (`144.57`, `2.97`) | **`134.64`** (`119.96`) | **`164.23`** (`155.65`) | **`2,181.7` / `1,969.3` / `1,847.2`** |
| **`4× V100-16GB`** (`4.2bpw`, NVL2) | `TP-EP-4` (`100%` VRAM, `LL128_BF16`) | `161.67` | **`417.94`** (`KO Code 259.91` · `EN 237.37`, `5.88`) | **`382.25`** (`238.52`) | **`305.79`** (`278.74`) | **`6,464.4` / `6,425.0` / `6,303.1`** *(c4096: `7,313.7` / `6,615.8` / `6,837.0`)* |
| **`5× Hybrid`** (`5.1bpw`, `1+4`) | `TP4-NVL + EP5-Asym` (`100%` VRAM, `112E` aux) | `152.99` | **`260.94`** (`256.39`, `2.98`) | **`223.02`** (`211.83`) | **`312.96`** (`282.91`) | **`5,031.1` / `4,679.3` / `4,464.4`** |
| **`6× Hybrid`** (`5.1bpw`, `2+4`) | `TP4-NVL + EP6-Asym` (`100%` VRAM, `192E` aux) | `144.36` | **`267.79`** (`247.55`, `3.04`) | **`216.04`** (`188.34`) | **`302.80`** (`281.01`) | **`5,200.1` / `4,794.9` / `4,567.1`** |
| **`6× Hybrid`** (`4.2bpw`, `2+4`) | `TP4-NVL + EP6-Asym` (`100%` VRAM, `192E` aux) | — | **`428.74`** (`KO Code 264.31` · `EN 256.44`, `5.84`) | **`378.70`** (`245.38`) | **`301.44`** (`278.97`) | **`5,850.7` / `5,505.6` / `5,315.9`** *(c4096: `5,950.9` / `5,653.9` / `5,331.0`)* |

### 3. フロンティア 2 サーバー `9× Tesla V100` 純定格サマリー（`Mistral 5 Flash 422B` & `DeepSeek-V4.1-Flash`）

100% 工場出荷定格クロック（プライマリ `6× V100-SXM2-16GB` + リモート `2× 16 GB + 1× 32 GB`、`40GbE/RoCEv2 RDMA` 接続、`ECC DBE = 0`、ウォームアップ除外 Best-of-3、厳格ロスレス `--no-relax --no-think --no-reuse`；全 10 ドメイン表: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md#26-deepseek-v41-flash-1214-multi-tier-vtq-opt265-active-3156-bpw-verified-pure-stock-volta-sm_70-benchmarks)**）での直接実測:

| フロンティアモデル | トポロジ & 常駐率 | **ロスレス `T=0.0`** (`10 ドメイン平均` · `最大`) | **ロスレス `T=0.7`** (`平均` · `最大`) | **純粋プリフィル `4K / 16K / 32K`** (`tok/s`) |
| :--- | :--- | ---: | ---: | ---: |
| **`NemoChonk-Flash-422B`** (`VTQ_NM` + `NM_QP`) | `9× V100` (`4+2+3R` RoCEv2 RDMA, **`100%` All-VRAM**) | **`147.69`** (`220.39` EN Struct · `196.71` KO Guided) | **`138.29`** (`10` ドメイン · `213.22`) | **`2,615.5` / `2,590.1` / `2,525.3`** |
| **`NemoChonk-Flash-422B`** (`VTQ_NM` + `NM_QP`) | `9× V100` (`2-Node RoCEv2 PP + MTP`, **`100%` All-VRAM**) | **`88.79`** (`137.90` EN Struct · `114.92` KO Guided; `C=8`: `214.09` overlap-dec) | **`88.45`** (`10` ドメイン · `136.03`) | **`2,627.1` / `3,252.0` / `3,315.8`** *(Local-Head: `2,872.1` / `3,768.9` / `3,892.7`)* |
| **`DeepSeek-V4.1-Flash`** (`VTQ-Opt265`) | `9× V100` (`4+2+3R` RoCEv2 RemoteAux, `72.4%` VRAM) | **`143.83`** (`173.41` EN Code · `170.35` EN Struct) | **`140.41`** (`10` ドメイン · `168.95`) | **`1,021.9` / `1,360.0` / `1,415.7`** |
| **`DeepSeek-V4.1-Flash`** (`VTQ-Opt265`) | `9× V100` (`2-Node RoCEv2 PP`, **`100%` All-VRAM**) | **`123.83`** (`143.61` KO JSON · `138.73` EN Code) | **`105.41`** (`7` ドメイン · `122.99`) | **`2,204.8` / `3,465.7` / `3,894.7`** |

<details>
<summary><b>対応する特殊・異種 Volta トポロジ（<code>32GB</code>、混載 VRAM、<code>3×</code>、<code>5×/6×</code>、<code>VRS</code> SSD）</b></summary>

- **単体大容量 / コンパクト**: `1× V100-32GB`（`Qwen4 VTQ-4.5/5.1bpw` `100%` All-VRAM 最大 `128K` ctx）および `Titan V 12GB`（`VR` オフロードまたは `VTQ-2.2bpw`）。
- **非対称混載 VRAM PCIe**: `16 + 32 GB`（`48 GB` `PP-2`）および `16 + 16 + 32 GB`（`64 GB` All-VRAM `PP-3`、`120B 3.4bpw` ミス `0`）。
- **奇数枚（`3×`）& クロス NUMA（`SYS`）**: `3× V100` 純粋 `EP-3`（`--parallel tp_ep`）、`2+1`（`TP-EP-2` + 専用 `DFlash2-B16`）、`4×` クロス NUMA PCIe。
- **`5×` / `6×` ハイブリッド & マルチレプリカ**: `1+4 NVLink Hybrid`（`80 GB` で `82.7 GB` `5.1bpw` を実行する `Prefix-S3` を含む）、`4+1` / `4+2` デュアルドラフター、`--stages "0,1;2,3"` マルチレプリカ。
- **3 階層 `VRAM + RAM + NVMe SSD`（`VRS`）**: ホスト RAM 制約下で `O_DIRECT` + `io_uring` 非同期 SSD ストリーミング（`vx-tier`）により `Q8_0` / `BF16`（`251 GB`）を実行。
- **コミュニティプロファイル**: リリース別インデックスは **[docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md)**（そのまま使える起動例は **[docs/OPTIMAL_SETUP_GUIDE.md](docs/OPTIMAL_SETUP_GUIDE.md)** & **[profiles/volta/README.md](profiles/volta/README.md)**）。

</details>

---

## 最適構成チートシート（`sm_70` V100）

V100 環境に合わせてコーデック（`VTQ` vs `FITQ`）、並列化、ドラフターを選ぶことで **`1.3×–2.3×`** の高速化が得られます:

| V100 ハードウェア | `Qwen4-35B` 最適構成 | `Flash-Next 120B` 最適構成 | 主要トポロジ原則 |
| :--- | :--- | :--- | :--- |
| **`1× V100-16GB`** | `qwen4-vtq-5.1bpw` / `qwen4-4.2bpw` *（または `vtq-2.2bpw` 0-miss）* | `flash-vtq-3.4bpw`（`>= 96 GB` RAM） | `AVX2 int8` CPU レーンが PCIe と並列動作；`4.2/2.2bpw` が VRAM ヒット率を向上。 |
| **`1× V100-32GB`** | **`qwen4-vtq-4.5bpw`**（`128K` KV）または **`5.1bpw`** | `flash-vtq-3.4bpw`（`VR` オフロード） | `100%` All-VRAM `VTQ` Direct-`HMMA.884` + 同居 `DFlash2-B16`。 |
| **`2× V100-16GB`** *（PCIe または NVL2）* | **`qwen4-vtq-5.1bpw`**（`--stages 0,1 --parallel tp_ep`） | `flash-vtq-3.4bpw`（`PP-2`） | **純粋 PCIe 環境でも** Qwen4 は `PP-2` より `TP-EP-2 + DFlash2-B16` が圧倒的に高速。 |
| **`4× V100-16GB`** *（64 GB NVL2）* | **`qwen4-vtq-5.1bpw`**（`C=1`: `TP-4`; `C=8+`: `0,1;2,3`） | **`flash-vtq-3.4bpw`**（`0` miss, `TP-4`） | `100%` VRAM の崖の内側に収める（`3.4bpw` `0`-miss が `3.7bpw` `98%`-VRAM を `+35%` 上回る）。 |
| **`6× V100-16GB`** *（96 GB NVL2）* | **`qwen4-vtq-5.1bpw`**: **`4+2`**（[1,002 tok/s](docs/SHOWCASE_QWEN4_1000TOK_V100.md)） | **`flash-vtq-5.1bpw`**（`100%` All-VRAM） | `4× TP-EP-4`（`0,1,2,3`）+ `2×` デュアル `DFlash2-B16`（`VX_DFLASH2_DEVICE=4`、`DEVICE2=5`）。 |

- `1×..6×` コピペ起動テンプレート、NUMA コア割り当て、`volta-doctor` クロックチェックリスト: **[docs/OPTIMAL_SETUP_GUIDE.md](docs/OPTIMAL_SETUP_GUIDE.md)**

---

## ドキュメント一覧

| ドキュメント | 内容 |
| :--- | :--- |
| **[docs/SHOWCASE_QWEN4_1000TOK_V100.md](docs/SHOWCASE_QWEN4_1000TOK_V100.md)** | `6× V100`（`4+2`）`1,002.26 tok/s` デコード & `10,148.6 tok/s` `4K` プリフィルショーケース + 定格比較・再現手順 |
| **[docs/OPTIMAL_SETUP_GUIDE.md](docs/OPTIMAL_SETUP_GUIDE.md)** | 実運用 `1×–6×` PCIe/NVLink 構成マトリクス、`VTQ` vs `FITQ`、サンプリング設定、システム調整 |
| **[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)** | 外国語混入・造語抑制（`--lang-guard`、`min_p`/`top_k`/`dry_multiplier`、BPW 基準） |
| **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** | 6 トポロジ 10 ドメイン & `4K/16K/32K` プリフィル全表、Mistral 5 / DeepSeek-V4.1 実測表、`KL` 95% 信頼区間、再現ゲート |
| **[docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md)** | リリース別コミュニティ実測プロファイル（`V100-32GB`、`Titan V`、デュアルソケット NUMA）+ 投稿ガイド |
| **[benchmarks/prompts/README.md](benchmarks/prompts/README.md)** | コミット済み `.tok` / `.json` ベンチマークプロンプト、`SHA256SUMS.txt`、`gen_long_ctx.py` |
| **[docs/MODELS.md](docs/MODELS.md)** | Qwen4・Flash-Next・Mistral 5 モデル/ドラフター完全カタログ、3 階層メモリモード、`vx fetch-mtp` |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default\|reproducible\|exact\|lossless\|fast`、厳格/緩和規則、`sm_70` KL 開示 |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | 詳細ビルドガイド、CLI リファレンス、HTTP ループバック保護、全 148 公開 `VX_*` 環境変数 |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | 内部エンジン設計、3 階層動的キャッシュ、Volta `sm_70` カーネル構造、コードベースロードマップ |
| **[CHANGELOG.md](CHANGELOG.md)** · **[SECURITY.md](SECURITY.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** | リリース履歴（`v0.4.5`）、セキュリティポリシー、コントリビューションガイド |

---

## ライセンス

- **エンジン**: MIT — 詳細は [LICENSE](LICENSE) および [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
- **Hugging Face コンパニオンモデル** *（各リポジトリにアップストリーム `LICENSE` 全文を同梱）*:
  - **Qwen4-35B-A3B** 派生モデル: **Apache-2.0**。
  - **Qwen3.8-Flash-Next** 派生モデル: **Qwen Community License 1.0**。
