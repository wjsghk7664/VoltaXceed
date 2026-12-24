# VoltaXceed

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <a href="#対象範囲と動作要件"><img src="https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg" alt="Target: NVIDIA Volta sm_70" /></a>
  <a href="docs/CLI_AND_ENV.md#1-build-instructions-linux-x86_64--volta-sm_70--cuda-128--129"><img src="https://img.shields.io/badge/CUDA-12.8%20%7C%2012.9-blue.svg" alt="CUDA 12.8 | 12.9" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>

**VoltaXceed** は、**NVIDIA Volta（`sm_70`: Tesla V100 16/32 GB、Titan V）** GPU 専用に設計されたスタンドアロンの C++20/CUDA 推論エンジンです。

- **対応モデル**: **Qwen4-35B-A3B**、**Qwen3.8-Flash-Next (120B)**、**Mistral 5（`95B` & `Flash-422B`）**、**DeepSeek-V4.1-Flash** を最高スループットで実行します。
- **カーネルとオフロード**: ネイティブの **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** Direct-`HMMA.884` Tensor Core カーネルと、自動 3 階層 `VRAM ↔ Pinned RAM ↔ SSD` オフロードを搭載しています。
- **投機的デコードとサービング**: 投機的デコード（`DFlash2-B16` / `DMTP` / ネイティブ `MTP`）、プロンプト認識型 `--lang-guard`、OpenAI/Anthropic/Ollama 互換 HTTP サーバーを備えています。

**目次:** [クイックスタート](#クイックスタート) · [1,000+ tok/s ショーケース](#volta-sm_70-ショーケース-tesla-v100-で-100226-toks) · [ベンチマーク](#標準ファクトリーストックベンチマーク) · [最適構成チートシート](#最適構成チートシート-sm_70-v100) · [新機能](#v044-の新機能) · [ドキュメント](#ドキュメント一覧)

---

## Volta `sm_70` ショーケース: Tesla V100 で `1,002.26 tok/s`

<p align="center">
  <img src="assets/voltaxceed_qwen4_1000tok_live.gif" alt="NVIDIA Tesla V100 上での VoltaXceed ライブ 1,000+ tok/s デコード" width="92%" />
</p>

**`6× Tesla V100-SXM2-16GB`**（`4× TP-EP-4` ターゲット + `2×` デュアル GPU `DFlash2-B16` ルックアヘッド、`100% ALL-VRAM`、`ECC DBE = 0`）上で **`Qwen4-35B-A3B-KO`**（[VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) · [VTQ 1.0](https://github.com/wjsghk7664/VTQ)）を実行した場合の実測結果です。

- **クロック調整時（`volta-doctor` 使用、定格 `300 W` TDP・標準 VFE 電圧の範囲内）**:
  - シングルストリーム Relaxed（`C=1`、`T=0.0`、`--relax 0.30 --relax-prose 0.10`、`v0.4.2` 以前の緩和プロファイル）: **`1,002.26 tok/s`**（`E[τ]=11.59`、`3/3` 回すべて `> 1,001 tok/s`、`TTFT = 62.0 ms`）
  - **100% 厳密ロスレス（`v0.4.2` デフォルト / `--no-relax`）**: **`886.28 tok/s`**（EN Code）/ **`872.72 tok/s`**（KO Struct）（ターゲット出力と `256/256` 完全一致）
  - **`T=0.7` ロスレスサンプリング**: **`804.50 tok/s`**（KO Struct）
  - **Pure Prefill（`vx-prefill --opt-in pf_hi`）**: **`10,148.6 tok/s`**（`4K`、`0.404 s`） · **`8,699.7`**（`16K`） · **`8,537.0`**（`32K`）
- **100% 純正ファクトリーストック（`300 W` TDP、`877.5 MHz` HBM2、`<= 1,530 MHz` SM、OC なし）**:
  - Relaxed（`4+2`、`--relax 0.30 --relax-prose 0.10`）: **`797.67 tok/s`**（`E[τ]=10.52`） · **厳密ロスレス（`v0.4.2` デフォルト / `--no-relax`）**: **`748.34 tok/s`**（`4+1`）/ **`745.71 tok/s`**（`4+2`）
  - **Pure Prefill（`4K`）**: **`9,297.7 tok/s`**（`0.441 s`）
- 全 10 ドメインのベンチマーク表、ハードウェア詳細、再現手順: **[docs/SHOWCASE_QWEN4_1000TOK_V100.md](docs/SHOWCASE_QWEN4_1000TOK_V100.md)**（[volta-doctor](https://github.com/wjsghk7664/volta-doctor)）

---

## クイックスタート

### 1. ビルド（Linux `x86_64`、CUDA 12.8 / 12.9、GCC 13–14）

```bash
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-volta -j
```

> [!NOTE]
> ビルドマシンに Volta GPU が搭載されていない場合は、`-DVX_CUDA=OFF` を指定することでホスト専用ツール（`ctest`、`vx sim`、`vx inspect`、`vx plan --cards ...`）をビルドできます。

### 2. 事前量子化モデルと投機的デコード用ドラフターの取得

```bash
# キュレーション済み Hugging Face プリセット一覧を表示（レジューム対応 + SHA-256 検証付き）
./build-volta/vx pull --list

# Qwen4-35B-A3B VTQ 5.1bpw + 推奨 Block-16 DFlash2 ドラフターを取得
./build-volta/vx pull qwen4-vtq-5.1bpw --dir ./models/qwen4-vtq51 --yes
./build-volta/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16 --yes
```

<details>
<summary><b>キュレーション済みコンパニオンモデル・ドラフターカタログ（Hugging Face: <code>karwin7664</code>）</b></summary>

- **Qwen4-35B-A3B**（*公式 Dec 7 MTP `e45bb95` 内蔵 + `DFlash2-B16` + コミュニティ GGUF*）:
  - **VTQ 1.0（`2.2 → 5.1 bpw`、エンコーダ: [wjsghk7664/VTQ](https://github.com/wjsghk7664/VTQ)）**: [5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw), [4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw), [4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw), [3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.7bpw), [3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.4bpw), [2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.8bpw), [2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw)
  - **Block-16 ドラフター**: [DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16)（`790 MB`、`vx pull qwen4-dflash2-b16`、推奨）, [DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16)（`vx pull qwen4-dmtp-b16`）, [DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4)（`vx pull qwen4-dmtp-v4`）
  - **FITQ-128 & `Q8_0`**: [FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw)（`vx pull qwen4-4.2bpw`）, [FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw), [FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw), [Q8_0](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0)（`38.13 GB` コア）
- **Qwen3.8-Flash-Next（`120B MoE`、`mtp.vxd` 同梱）**:
  - **VTQ 1.0**: [3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw)（`55.05 GB`、`vx pull flash-vtq-3.4bpw`、標準 `64 GB` / `1×` / `2×` ベースライン）, [5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-5.1bpw)（`96 GB`）, [4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.2bpw)（`80 GB` `1+4` ハイブリッド）, [2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.2bpw)（`48 GB`）
  - **FITQ-128 & `NL3`**: [FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw)（`vx pull flash-3.4bpw`）, [NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256)（`55.5 GB`）, [NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS)（`46.5 GB`）
- **Mistral 5（`NemoChonk-Nano-95B-A7B-Preview`、`mistral5` + `mistral5_mtp`）**:
  - ルーテッド MoE エキスパートは `VTQ 1.0`（`VTQ_T2..T5`）、密層/アテンション/ヘッドは `Q8_0`/`F16`/`BF16`/`F32`。サイドカー `mistral5_mtp` は `mistral5.mtp.file` 経由で自動検出
- 完全なカタログ: **[docs/MODELS.md](docs/MODELS.md)**

</details>

### 3. ハードウェア確認・チャット・HTTP サーバー起動

```bash
# 1. 検出された V100 GPU、公開 VX_* 環境変数、3 階層メモリ配置プランを確認
./build-volta/vx probe
./build-volta/vx env
./build-volta/vx plan ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf --notice

# 2. インタラクティブなターミナルチャット（厳密ロスレス Greedy）
./build-volta/vx chat /path/to/model-00001.gguf \
  --stages auto --lang-guard auto --temperature 0 --no-relax

# 3. 127.0.0.1:8080 で OpenAI / Anthropic / Ollama 互換 HTTP サーバーを起動（/metrics およびストリーミング Tool Call 対応）
./build-volta/vx serve /path/to/model-00001.gguf \
  --stages auto --lang-guard auto \
  --temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05 \
  --host 127.0.0.1 --port 8080
```

> [!TIP]
> **出力品質と Language Guard:**
>
> - **純韓国語チャット**（*不要な英語・外国語の混入をゼロに抑制。コード・英語入力時は自動解除*）: `--lang-guard auto-ko-only`
>
> - **グローバル英語専用**（*ハングル/CJK をブロックし、純英語 64K ドラフト語彙を自動選択*）: `--lang-guard auto-en`
>
> - 推奨サンプラー設定（`repetition_penalty=1.0`、任意の `--dry-multiplier 0.6`）およびクライアント向けヒント: **[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)**

---

## 対象範囲と動作要件

VoltaXceed は汎用フレームワークではなく、意図的に Volta（`sm_70`）へ特化して設計されています。

- **GPU**: NVIDIA Volta `sm_70`（`Tesla V100-SXM2 / PCIe 16/32 GB`、`Titan V 12 GB`）。
- **プラットフォーム**: Linux `x86_64`（`AVX2`）、**CUDA 12.8 / 12.9**（*CUDA 13.x では `sm_70` のサポートが削除*）、NVIDIA プロプライエタリドライバ **`< R590`**（*`nvidia-open` は Volta 非対応*）。
- **対応アーキテクチャ**:
  - **`qwen4exp`**: `Qwen4-35B-A3B`（`40L / 256E`）および `Qwen3.8-Flash-Next`（`48L / 512E`）。**44 種類の重みフォーマット**（`1.5–16 bpw`: `VTQ_T2..T5`、`FITQ-128`、`NL3`/`NL4`、標準 GGUF `IQ3_*..Q8_0/BF16`）に対応。
  - **`mistral5`**: `NemoChonk-Nano-95B-A7B-Preview`（`40L`）および `NemoChonk-Flash-422B-A24B-Preview`（`52L`: `40× GDP + 12× Sparse MQA/DSA`、`512E` ragged `pad128` `VTQ` / Neuron-Major `VTQ_NM`、Tekken v15、`mistral5_mtp`、2 サーバー RoCEv2 RDMA `vx m5-aux-worker`）。
  - **`deepseek_v41`**: `DeepSeek-V4.1-Flash`（`40L / 384E`、CSA2、`Engram` RAM サイドカー、Multi-Tier `VTQ` `Opt265`、`DSpark-3L` + `TreeSpark`、2 サーバー RoCEv2 RDMA `vx ds41-aux-worker` & `vx ds41-pp-worker`）。
- **CI と再現性**:
  - GitHub Actions にて、ホストビルド（`-DVX_CUDA=OFF`、`CTest 12/12`）、ASan+UBSan、および `sm_70` CUDA 12.9 コンパイルチェック（`-DVX_WERROR=ON`）を検証しています。
  - 実機ベンチマークには [`benchmarks/prompts/`](benchmarks/prompts/README.md)（`SHA256SUMS.txt`）にコミットされたプロンプトを使用しています。詳細は [docs/BENCHMARKS.md](docs/BENCHMARKS.md#6-reproducing-benchmarks--verification-gates) を参照してください。

---

## `v0.4.4` の新機能

- **1 パス FP16 Tensor Core S4 プリフィル（`pf_hi`）をデフォルト有効化**:
  - `vx serve`、`vx bench`、`vx chat`、`vx-prefill` のすべてにおいて、**`--mode default` で `pf_hi`（`hilo = false`、`KL_mean = 9.87e-3`）がデフォルト ON** になりました。
  - `--opt-in pf_hi` を明示指定しなくても、標準状態で Volta Tensor Core による最高速の密層 + ルーテッド MoE プリフィルを利用できます。
  - 厳密モード（`--mode exact`、`--mode lossless`、`--mode reproducible`、`--check-invariance`）では、従来どおり厳密な 2 パス `HiLo` プリフィルを維持します。
  - 明示的なオプトアウト（`--disable pf_hi`、`VX_PF_HILO=1`、`VX_PF_HI=0`）でも 2 パス `HiLo` プリフィルを強制できます。
- **標準 `llama.cpp` GGUF ルーテッド MoE cuBLAS プリフィル対応と 120B `w_cache` 修正**:
  - 4 ストリーム LPT `cublasGemmBatchedEx` MoE プリフィル（`pipe_gu`、`overlap_dn`、`pingpong`）の対応範囲を `VTQ`/`FITQ` 以外にも拡張し、標準の行優先（row-major）GGUF フォーマット全般をサポートしました。
  - `Q4_K`、`Q5_K`、`Q6_K`、`Q8_0`、`Q5_1`、`Q5_0`、`Q4_1`、`Q4_0`、`IQ4_XS`、`IQ4_NL`、`F16`、`BF16` などをカバーしています。
  - 専用の Warp-Coalesced マルチエキスパート逆量子化カーネル（`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`Q8_0`/`Q5_1`）および密層 `Q5_1`/`Q4_1` cuBLAS サポートを追加しました。
  - `4× V100-32GB NVLink` 環境での標準 `120B` GGUF（`Q5_K+Q5_1`、`Q6_K+Q8_0`）のプリフィルを高速化します。
  - `w_cache` の行数上限を引き上げ（`8192 → 16384`）、`120B` の `hc_attn.up` / `hc_ffn.up`（`10240 × 320`）が FP16 で確実にキャッシュされるようにしました（[CHANGELOG.md](CHANGELOG.md)）。

<details>
<summary><b>過去リリースのハイライト（<code>v0.4.3</code> · <code>v0.4.2</code> · <code>v0.4.1</code> · <code>v0.4.0</code> · <code>v0.3.9</code> · <code>v0.3.8</code> · <code>v0.3.7</code> · <code>v0.3.6</code> · <code>v0.3.5</code>）</b></summary>

### `v0.4.3`: `4× V100-32GB NVLink` `VX_PF_TPEP_CUBLAS=1` プリフィル緊急修正

- TP+EP プリフィル、Mistral 5、および `DFlash2Engine` にまたがる `cublasSetStream_v2` のワークスペースリセット不具合を修正しました。
- NVLink GPU バリア向けに、バリア前の `pf_tpep_cublas_prewarm()`、バリア中の `no_alloc` ガード、およびマップドホスト `abort_flag` による高速中断機構を追加しました。
- `x_hi_ext`/`can_hc_f16_io` のデータ破損ガードと、モデルに応じた 64K cuBLAS VRAM ヘッドルーム計算を追加しました。

### `v0.4.2`: 100% ロスレスサービングのデフォルト化、Tool/Think 堅牢化、障害分離

- `vx serve --mode default` の投機的デコード受理基準を 100% ロスレス（`relax_r=0.0, relax_r_prose=0.0`）に切り替えました（緩和モードは `--mode fast` または `--relax` で明示的に有効化）。
- Qwen4 と Mistral 5 の両方で、`--mode lossless`/`--mode exact` 時の FP32 KV キャッシュを強制化しました。
- Tool ブロック内の `<think>` ガードとマルチトークン投機バジェットのクランプ処理により、thinking/reasoning の同期を統一しました。
- 回復可能なリクエスト単位の障害を分離し、`KvTier::Ram` オーバーフロー、WDDM NVML クランプ処理、および CUDA 13.x の `fitq.h` を修正しました。

### `v0.4.1`: コミュニティパッチリリース（`#49/#50/#52/#54/#55/#57/#61/#62`）

- `auto-ko-only` における Qwen の reasoning-effort プリアンブルおよび `<think>` 制御タグ修正（`#50`）、ならびに `4096` All-VRAM PP V-regime プリフィルチャンク最適化（`+20–53%`、`#52`）。
- マジョリティ NUMA 共有ホストメールボックスおよび `HostL3Reducer` ローカリティ最適化（`#54`）、`PfHyperI8sBlk128` ワイヤフォーマット対応（`#55`）。
- マルチ GPU 対応 `vx-prefill --logits-out`/`--kl-ref`（`#57`）、公開 `--mode exact` 認定基準（`#61`）、およびリリース別インデックス付き [コミュニティベンチマーク](docs/COMMUNITY_BENCHMARKS.md)（`#49`、`#62`）。

### `v0.4.0`: Volta ネイティブ `Mistral 5`（`NemoChonk-Nano-95B-A7B-Preview`）および非対称ハイブリッド `TP(N)+EP(N+K)`

- **専用 6-TU モジュラー `src/mistral5/` エンジン**:
  - `40L` ハイブリッド構成（`32× GDP + 8× Sparse MQA/DSA`、`3` ストリーム Wide Residual、`VTQ 1.0` 上の `512E` Latent MoE）。
  - `R_BLK=8` レジスタ節約型 GEMV/LM-head、ゼロスタック `HMMA.884` VTQ/DSA/GDP プリフィル、**Tekken v15（`tekken-num3`）**、および `[THINK]` / 並列 `[TOOL_CALLS]` サービング。
- **マルチスロット（`wb=1..4`）1 グラフ GPU 融合 `MtpChain + Verify`**:
  - マップドピン留めホスト `token_embd`（`0 B` VRAM）、コアレス化 `MtpWarmupVerIdx` CUDA Graph ウォームアップ、およびバッチ化 24 B `LL8` argmax ブリッジ。
  - `DFlash2` `SlotSnapshot` および `/v1/status`（`engine_detail`）。
- **汎用非対称 `TP(N)-NVLink + EP(N+K)-Asym` + `LL128_BF16`**:
  - 全 40 層の Mixer+Dense 層を純粋な `N× NVLink` クリーク上に配置（`4× NVLink` では `LL128_BF16` を使用）。
  - `K` 基の PCIe GPU 上で Direct-PUSH リングと 2 スライス非同期 P2P プリフィルを用いてルーテッド MoE を並列実行。
  - `6× V100` `4+2` `5.1bpw` プリフィル: **`5,200.1 / 4,794.9 / 4,567.1 tok/s`**（`TP-EP-6` 比 `1.97×`）、カードあたり `+2.34 GB` の KV ヘッドルーム増加。
  - `6× V100` `4+2` `5.1bpw` デコード: **`267.79 tok/s`** ロスレス、**`449.78 tok/s`** `C=4` アダプティブ Relax。
- **真の `S3` CPU+GPU ハイブリッドオフロード**:
  - `60` スレッド NUMA インターリーブ AVX2+FMA `int8` VTQ CPU MoE（`T=5..32` マルチセルタイル）を GPU VRAM ヒット処理とオーバーラップ実行。
  - 非同期 LFU/LRU 動的キャッシュ + VRAM 常駐 MTP CUDA Graph。
  - `1× PCIe`: **`101.85 tok/s`** ロスレス（`11.6×`↑）、**`1,639.4 tok/s`** `4K` プリフィル。`2× PCIe`: **`163.86 tok/s`** ロスレス（`7.4×`↑）。
  - `gpu-kcheck`（`bit_diffs=0`）および `C=4` `--check-invariance`（不一致 `0`）に合格。

### `v0.3.9`: Wave 1–4 バックポート、Adaptive Relax、7 モード KV、HiCache、ランタイム LoRA

- **アダプティブ可変緩和受理（`VX_ADAPTIVE_RELAX=1`）**:
  - 高受理率時の静的 Relax オーバーヘッドを解消（`4× V100` `EN Struct` **`732.1 tok/s`**、`KO Struct` **`765.6 tok/s`**、`EN Prose` 誤バックオフ `0`）。
  - `2× V100 120B` `EN Prose`: **`131.6 tok/s (+13.1%)`**。
- **ロスレス Grammar Jump-Forward（`VX_GRAMMAR_JUMP=1`）および Suffix 2.0**:
  - `4× V100` ロスレス `EN Guided JSON` **`467.7 tok/s (+21.9%)`**、`KO Guided` **`487.2 tok/s (+19.4%)`**。
  - `--no-reuse` プライバシー制御付き `SharedSuffixPool`（`KO Struct` **`744.4 tok/s`**）。
- **低 VRAM 最適化、7 モード KV、HiCache**:
  - `DFlash2` Volta `m8n8k4` Q4（`1× V100` VRAM 常駐エキスパート `+11.1%`、ミス `-25.6%`）および Volta `m8n8k4` 融合 `lm_head+argmax`。
  - `Q4`+1-bit QJL / `K16V8` / `K8V4` + `KvTier::Ram`、および HiCache L2 RAM + L3 NVMe（`.vxp`）。
- **API・サンプラー・ビルド高速化**:
  - Anthropic `/v1/messages`、ライブ `/v1/models/swap`、ランタイム GGUF LoRA（`/v1/lora`）、`--ko-en-penalty`、Top-N-Sigma / XTC、および 12-TU No-RDC ビルド。

### `v0.3.8`: 全トポロジ対応 Volta プリフィル Wave 1–3（純定格で最大 `+61.6%`）

- **Volta プリフィルカーネル**: `128×128` XOR スウィズル `HMMA.884` QSA インデクサ、2 ステージ・ゼロスピル WY GDN、および 2D 除算レス `Q8_0` 逆量子化 + `EPI_SILU_DIV4`。
- **MoE とステージング**: 4 ストリーム LPT 並列 `cuBLAS` MoE + ピンポン・ダブルバッファ MoE、永続 `TpEpHostStaging`、およびデフォルト有効 `VX_PF_LASTDEAD=1`（厳密モードでは無効）。
- **標準定格クロックでの高速化（全 18/18 セル向上、`next token` `100%` 一致）**:
  - `Qwen4-35B` `4× NVLink2`: **`14,531 / 13,756 / 13,525 tok/s`** `pf_hi`（`--mode fast` で **`15,082 / 15,986 tok/s`**）。
  - `2× PCIe`: `4K` で **`+61.6%`**。`120B`: `--mode fast` で **`7,818 / 7,639 tok/s`**。

### `v0.3.7` / `v0.3.6` / `v0.3.5`: 言語プロファイル、精度プリセット、VTQ Direct-HMMA ルーフライン

- **`v0.3.7`**:
  - オプトイン `--lang-profile ko`（`auto-ko-only` / `force-ko-only`）。
  - 英語特化 `DFlash2-B16` の純定格 A/B ベンチマーク（`Qwen4-35B` EN Code **`806.46 tok/s`**、`120B` `4+1` **`570.29 tok/s`**）。
- **`v0.3.6`**:
  - 統一 `--mode lossless` / `--mode fast` および個別レバーフラグ（`--route-tau`、`--pf-far-topk`、`--dry-multiplier`）。
  - グローバル `--lang-profile ko-en|en|latin` および純英語 64K ドラフト語彙（EN カバー率 `99.86%`、OOV `14.4×` 削減）。
- **`v0.3.5`**:
  - Volta `HMMA.884` 因果 FlashAttention-2、ゼロスピル 4-way 融合 `Gate+Up+SiLU` Direct-`VTQ` MoE プリフィル、および SMEM ステージング 128B VTQ 逆量子化カーネル（`631 GB/s`）。
  - シーケンス並列 `TP-EP` プリフィル、`chain7`/`chain6` VR MTP（`1× 16GB` `120B` `E[τ]` `3.98 → 7.97`）、および GPU/AVX2 `int64` 文法ビットマスク。

</details>

---

## 標準ファクトリーストックベンチマーク

以下の結果はすべて、`sparkDash`（EN）+ `sparkDash-KO` スイートにおいて **100% ファクトリーストッククロックで直接実測** した数値です。

- **定格条件**: `877.5 MHz` HBM2、`<= 1,530 MHz` SM、`300 W` SXM2 / `250 W` PCIe TDP、`ECC DBE = 0`、ウォームアップ除外 Best-of-3、環境変数オーバーライドなし。
- **モード開示**:
  - `v0.4.2` 以降、`vx serve` および `vx bench` のデフォルトは **100% ロスレス** の投機的デコード受理（`relax_r=0.0`）になっています。
  - 下表の `Fast T=0.0` / `Relaxed T=0.0` 列は、`v0.4.2` 以前のアダプティブ Relax プロファイル（`--relax 0.30 --relax-prose 0.10`）による過去実測値を示しています。
- **Pure Prefill**:
  - `vx-prefill` を用い、`pf_hi`（`v0.4.4` よりデフォルト ON、`v0.3.8` の過去数値は `--opt-in pf_hi` で計測）により TTFT と分離して測定しています。
  - `--mode fast` 指定時、`4× NVLink 2.0` は **`14,517.8 / 15,082.1 / 15,985.7 tok/s`**（`Qwen4-35B`）および **`6,764.3 / 7,817.8 / 7,639.3 tok/s`**（`120B`）に到達します。
- **完全なベンチマーク表**: 全 10 ドメイン表、`v0.3.9` A/B 改善値、`KL` 95% 信頼区間は **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** を参照してください。

### 1. 標準 6 トポロジ `qwen4exp`（`Qwen4-35B` & `Qwen3.8-Flash-Next 120B`）

| モデル (`VTQ 1.0`) | V100 トポロジ（定格） | 並列化・ドラフター | **Lossless `T=0.0`**（`Peak` · `Code` · `E[τ]`） | **Lossless `T=0.7`**（`Peak` · `Code`） | **Fast `T=0.0`**（`Peak` · `Code`） | **Pure Prefill `4K / 16K / 32K`**（`tok/s`） |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **`Qwen4-35B`** (`5.1bpw`) | **`1× V100-16GB`** (PCIe + RAM) | Single `VR` + AVX2 `i8`, `DFlash2` | **`391.55`** (`291.82`, `7.97`) | **`351.90`** (`229.02`) | **`387.74`** (`288.04`) | **`4,246.9` / `4,720.6` / `4,450.8`** |
| **`Qwen4-35B`** (`5.1bpw`) | **`2× V100-16GB`** (Pure PCIe) | `TP-EP-2` (`host`, `0` miss, `DFlash2`) | **`530.83`** (`529.51`, `9.11`) | **`470.52`** (`389.19`) | **`531.59`** (`531.14`) | **`5,622.7` / `5,574.7` / `5,564.3`** |
| **`Qwen4-35B`** (`5.1bpw`) | **`4× V100-16GB`** (NVLink 2.0) | `TP-EP-4` (`0` miss, `DFlash2`) | **`742.02`** (`742.02`, `9.33`) | **`662.74`** (`607.96`) | **`787.69`** (`787.69`) | **`14,530.9` / `13,755.8` / `13,525.0`** |
| **`Flash-Next 120B`** (`3.4bpw`) | **`1× V100-16GB`** (PCIe + RAM) | Single `VR` + AVX2 `i8`, `mtp.vxd` | **`178.02`** (`115.50`, `7.97`) | **`168.15`** (`103.15`) | **`179.38`** (`112.78`) | **`1,147.9` / `1,914.8` / `1,876.5`** |
| **`Flash-Next 120B`** (`3.4bpw`) | **`2× V100-16GB`** (Pure PCIe) | `PP-2` (`host` + AVX2 `i8`, `mtp.vxd`) | **`271.43`** (`179.42`, `7.15`) | **`248.68`** (`188.55`) | **`257.35`** (`183.73`) | **`1,503.0` / `2,541.3` / `2,755.2`** |
| **`Flash-Next 120B`** (`3.4bpw`) | **`4× V100-16GB`** (NVLink 2.0) | `TP-EP-4` (`0` miss, `mtp.vxd`) | **`405.07`** (`344.93`, `7.50`) | **`382.58`** (`346.52`) | **`403.31`** (`377.70`) | **`6,702.4` / `6,533.6` / `6,178.0`** |

> **なぜ `120B` に `VTQ-3.4bpw` を選ぶのか？**
>
> コアサイズ `55.05 GB`（実効 `3.50` bpw）により、`4× 16 GB`（`64 GB`）V100 環境に `100%` All-VRAM で収まる最高精度の `VTQ 1.0` ティアとなるためです。
>
> これによりミス `0` と余裕のある `f16` KV キャッシュ領域を両立できます。

### 2. Mistral 5（`NemoChonk-Nano-95B-A7B-Preview`、`mistral5` + `mistral5_mtp`）純定格サマリー

定格 `V100-SXM2-16GB`（`300 W` TDP、`877.5 MHz` HBM2、`ECC DBE = 0`、`sparkDash` / `sparkDash-KO` の非 JSON 6 ドメイン）にて直接実測。完全な表は **[docs/BENCHMARKS.md](docs/BENCHMARKS.md#25-mistral-5-nemochonk-nano-95b-a7b-preview-verified-pure-stock-volta-sm_70-benchmarks)** を参照してください。

| トポロジ (`VTQ 1.0`) | 常駐率と並列化 | **RAW `T=0.0`** | **Lossless MTP `T=0.0`**（`Peak` · `Code` · `E[τ]`） | **Lossless MTP `T=0.7`**（`Peak` · `Code`） | **Relaxed `T=0.0`**（`Peak` · `Code`） | **Pure Prefill `4K / 16K / 32K`**（`tok/s`） |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`1× V100-16GB`** (`4.2bpw`) | `S3` (`21.1–23.2%` VRAM + AVX2 `i8` + MTP Graph) | `74.81` | **`101.85`** (`78.15`, `2.91`) | **`98.12`** (`66.77`) | **`117.27`** (`90.29`) | **`1,639.4` / `1,542.2` / `1,449.9`** |
| **`2× V100-16GB`** (`4.2bpw`, PCIe) | `TP-EP-2` `S3` (`52.4–55.8%` VRAM + `LL8_BF16`) | `105.93` | **`163.86`** (`144.57`, `2.97`) | **`134.64`** (`119.96`) | **`164.23`** (`155.65`) | **`2,181.7` / `1,969.3` / `1,847.2`** |
| **`4× V100-16GB`** (`4.2bpw`, NVL2) | `TP-EP-4` (`100%` VRAM, `LL128_BF16`) | `156.67` | **`263.95`** (`263.95`, `3.01`) | **`215.67`** (`215.31`) | **`305.79`** (`278.74`) | **`5,069.0` / `4,695.6` / `4,412.1`** |
| **`5× Hybrid`** (`5.1bpw`, `1+4`) | `TP4-NVL + EP5-Asym` (`100%` VRAM, `112E` aux) | `152.99` | **`260.94`** (`256.39`, `2.98`) | **`223.02`** (`211.83`) | **`312.96`** (`282.91`) | **`5,031.1` / `4,679.3` / `4,464.4`** |
| **`6× Hybrid`** (`5.1bpw`, `2+4`) | `TP4-NVL + EP6-Asym` (`100%` VRAM, `192E` aux) | `144.36` | **`267.79`** (`247.55`, `3.04`) | **`216.04`** (`188.34`) | **`302.80`** (`281.01`) | **`5,200.1` / `4,794.9` / `4,567.1`** |
| **`6× Hybrid`** (`4.2bpw`, `2+4`) | `TP4-NVL + EP6-Asym` (`100%` VRAM, `192E` aux) | — | **`259.96`** (`259.96`, `2.99`) | — | **`301.44`** (`278.97`) | **`5,242.3` / `4,827.3` / `4,602.9`** |

### 3. フロンティア 2 サーバー `9× Tesla V100` 純定格サマリー（`Mistral 5 Flash 422B` & `DeepSeek-V4.1-Flash`）

100% 純正ファクトリーストック（プライマリ `6× V100-SXM2-16GB` + リモート `2× 16 GB + 1× 32 GB` を `40GbE/RoCEv2 RDMA` 接続、`ECC DBE = 0`、ウォームアップ除外 Best-of-3、厳密ロスレス `--no-relax --no-think --no-reuse`）で直接実測。全 10 ドメイン表は **[docs/BENCHMARKS.md](docs/BENCHMARKS.md#26-deepseek-v41-flash-1214-multi-tier-vtq-opt265-active-3156-bpw-verified-pure-stock-volta-sm_70-benchmarks)** を参照してください。

| フロンティアモデル | トポロジと常駐率 | **Lossless `T=0.0`**（`10-Dom Avg` · `Peak`） | **Lossless `T=0.7`**（`Avg` · `Peak`） | **Pure Prefill `4K / 16K / 32K`**（`tok/s`） |
| :--- | :--- | ---: | ---: | ---: |
| **`NemoChonk-Flash-422B`** (`VTQ_NM` + `NM_QP`) | `9× V100` (`4+2+3R` RoCEv2 RDMA, **`100%` All-VRAM**) | **`146.59`** (`216.14` EN Struct · `192.94` KO Guided) | **`139.60`** (`7`-dom · `214.91`) | **`2,200.1` / `2,109.5` / `2,002.4`** |
| **`DeepSeek-V4.1-Flash`** (`VTQ-Opt265`) | `9× V100` (`4+2+3R` RoCEv2 RemoteAux, `72.4%` VRAM) | **`143.83`** (`173.41` EN Code · `170.35` EN Struct) | **`140.41`** (`10`-dom · `168.95`) | **`1,021.9` / `1,360.0` / `1,415.7`** |
| **`DeepSeek-V4.1-Flash`** (`VTQ-Opt265`) | `9× V100` (`2-Node RoCEv2 PP`, **`100%` All-VRAM**) | **`123.83`** (`143.61` KO JSON · `138.73` EN Code) | **`105.41`** (`7`-dom · `122.99`) | **`2,204.8` / `3,465.7` / `3,894.7`** |

<details>
<summary><b>対応する特殊・異種混在 Volta トポロジ（<code>32GB</code>、混在 VRAM、<code>3×</code>、<code>5×/6×</code>、<code>VRS</code> SSD）</b></summary>

- **シングルカード大容量 / コンパクト**: `1× V100-32GB`（`Qwen4 VTQ-4.5/5.1bpw` を最大 `128K` コンテキストまで `100%` All-VRAM で実行）および `Titan V 12GB`（`VR` オフロードまたは `VTQ-2.2bpw`）。
- **非対称混在 VRAM PCIe**: `16 + 32 GB`（`48 GB` `PP-2`）および `16 + 16 + 32 GB`（`64 GB` All-VRAM `PP-3`、`120B 3.4bpw` でミス `0`）。
- **奇数構成（`3×`）と Cross-NUMA（`SYS`）**: `3× V100` 純 `EP-3`（`--parallel tp_ep`）、`2+1`（`TP-EP-2` + 専用 `DFlash2-B16`）、および `4×` Cross-NUMA PCIe。
- **`5×` / `6×` ハイブリッドとマルチレプリカ**: `1+4 NVLink Hybrid`（`80 GB` 上で `82.7 GB` の `5.1bpw` を実行する `Prefix-S3` を含む）、`4+1` / `4+2` デュアルドラフター・ルックアヘッド、およびマルチレプリカ（`--stages "0,1;2,3"`）。
- **3 階層 `VRAM + RAM + NVMe SSD`（`VRS`）**: ホスト RAM が限られる環境での `Q8_0` / `BF16`（`251 GB`）向けダイレクト `O_DIRECT` + `io_uring` 非同期 SSD ストリーミング（`vx-tier`）。
- **コミュニティプロファイル**: リリース別のインデックスは **[docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md)** を参照してください（そのまま使える起動フラグは **[docs/OPTIMAL_SETUP_GUIDE.md](docs/OPTIMAL_SETUP_GUIDE.md)** および **[profiles/volta/README.md](profiles/volta/README.md)** に掲載）。

</details>

---

## 最適構成チートシート (`sm_70` V100)

お使いの V100 環境に合わせてコーデック（`VTQ` vs `FITQ`）、並列方式、ドラフターを最適化することで、**`1.3×–2.3×`** の高速化が得られます。

| V100 ハードウェア | `Qwen4-35B` 最適構成 | `Flash-Next 120B` 最適構成 | 主要トポロジ指針 |
| :--- | :--- | :--- | :--- |
| **`1× V100-16GB`** | `qwen4-vtq-5.1bpw` / `qwen4-4.2bpw`（*または `vtq-2.2bpw` 0-miss*） | `flash-vtq-3.4bpw`（`>= 96 GB` RAM） | `AVX2 int8` CPU レーンが PCIe と並列動作。`4.2/2.2bpw` で VRAM ヒット率を向上。 |
| **`1× V100-32GB`** | **`qwen4-vtq-4.5bpw`**（`128K` KV）または **`5.1bpw`** | `flash-vtq-3.4bpw`（`VR` オフロード） | `100%` All-VRAM `VTQ` Direct-`HMMA.884` + `DFlash2-B16` 同居。 |
| **`2× V100-16GB`**（*PCIe または NVL2*） | **`qwen4-vtq-5.1bpw`**（`--stages 0,1 --parallel tp_ep`） | `flash-vtq-3.4bpw`（`PP-2`） | **純 PCIe 環境でも**、Qwen4 では `TP-EP-2 + DFlash2-B16` が `PP-2` より大幅に高速。 |
| **`4× V100-16GB`**（*64 GB NVL2*） | **`qwen4-vtq-5.1bpw`**（`C=1`: `TP-4`、`C=8+`: `0,1;2,3`） | **`flash-vtq-3.4bpw`**（`0` miss、`TP-4`） | `100%` VRAM 境界内に収めること（`3.4bpw` `0`-miss は `3.7bpw` `98%`-VRAM より `+35%` 高速）。 |
| **`6× V100-16GB`**（*96 GB NVL2*） | **`qwen4-vtq-5.1bpw`**: **`4+2`**（[1,002 tok/s](docs/SHOWCASE_QWEN4_1000TOK_V100.md)） | **`flash-vtq-5.1bpw`**（`100%` All-VRAM） | `4× TP-EP-4`（`0,1,2,3`）+ `2×` デュアル `DFlash2-B16`（`VX_DFLASH2_DEVICE=4`、`DEVICE2=5`）。 |

- そのまま使える起動テンプレート（`1×..6×`）、NUMA コア割り当て指針、`volta-doctor` クロックチェックリスト: **[docs/OPTIMAL_SETUP_GUIDE.md](docs/OPTIMAL_SETUP_GUIDE.md)**

---

## ドキュメント一覧

| ドキュメント | 内容 |
| :--- | :--- |
| **[docs/SHOWCASE_QWEN4_1000TOK_V100.md](docs/SHOWCASE_QWEN4_1000TOK_V100.md)** | `6× V100`（`4+2`）による `1,002.26 tok/s` デコード & `10,148.6 tok/s` `4K` プリフィルのショーケース、定格ベースライン、再現レシピ |
| **[docs/OPTIMAL_SETUP_GUIDE.md](docs/OPTIMAL_SETUP_GUIDE.md)** | 実運用向け `1×–6×` PCIe/NVLink 構成マトリクス、`VTQ` vs `FITQ`、サンプリングレシピ、システムチューニング |
| **[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)** | 外国語文字混入・造語の解消（`--lang-guard`、`min_p`/`top_k`/`dry_multiplier`、BPW ティア解説） |
| **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** | 全 6 トポロジ 10 ドメイン & `4K/16K/32K` プリフィル表、Mistral 5 表、`KL` 95% 信頼区間、再現性検証ゲート |
| **[docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md)** | リリース別のコミュニティハードウェアプロファイル（`V100-32GB`、`Titan V`、デュアルソケット NUMA）と投稿ガイド |
| **[benchmarks/prompts/README.md](benchmarks/prompts/README.md)** | コミット済み `.tok` / `.json` ベンチマークプロンプトスイート、`SHA256SUMS.txt`、および `gen_long_ctx.py` |
| **[docs/MODELS.md](docs/MODELS.md)** | Qwen4、Flash-Next、Mistral 5 の完全モデル・ドラフターカタログ、3 階層レジーム、`vx fetch-mtp` |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default\|reproducible\|exact\|lossless\|fast`、厳密 vs 緩和ルール、`sm_70` KL 情報開示 |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | 詳細ビルドガイド、CLI リファレンス、HTTP ループバックセキュリティ、全 141 種の公開 `VX_*` 環境変数 |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | 内部エンジン設計、3 階層キャッシュ（moving market）、Volta `sm_70` カーネル、コードベースロードマップ |
| **[CHANGELOG.md](CHANGELOG.md)** · **[SECURITY.md](SECURITY.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** | リリース履歴（`v0.4.4`）、セキュリティポリシー、コントリビューターガイドライン |

---

## ライセンス

- **エンジン**: MIT（[LICENSE](LICENSE) および [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照）
- **コンパニオン Hugging Face モデル**（*各リポジトリにアップストリームの `LICENSE` を同梱*）:
  - **Qwen4-35B-A3B** 派生モデル: **Apache-2.0**
  - **Qwen3.8-Flash-Next** 派生モデル: **Qwen Community License 1.0**
