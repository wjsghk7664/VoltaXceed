# CUDAXceed マルチアーキテクチャパック & ハブ・アンド・スポーク フォークガイド

<p align="center">
  <a href="ARCH_FORK_GUIDE.md">English</a> &nbsp;|&nbsp; <a href="ARCH_FORK_GUIDE.ko.md">한국어</a> &nbsp;|&nbsp; <a href="ARCH_FORK_GUIDE.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

**CUDAXceed v1.0.0** は、すべての NVIDIA GPU 世代（`sm_61` Pascal ポータブル互換 + ネイティブ特化 `Volta sm_70`、`Turing sm_75`、`Ampere sm_80/86`、`Ada sm_89`、`Blackwell sm_100a/120a/121a`）およびすべての LLM/VLM モデルファミリー（MoE/ハイブリッド + 汎用 Dense/VLM）を単一の上流コードベース（Single Source of Truth, SSOT）へ統合します。

全 **10 個**のアーキテクチャ特化派生フォークを競合ゼロかつ軽量に維持します：
- **フル MoE + Dense フォーク（5 種）**：`VoltaXceed`、`TuringXceed`、`AmpereXceed`、`AdaXceed`、`BlackwellXceed`
- **軽量スタンドアロン Dense/VLM フォーク（5 種）**：`VoltaXceed-Dense`（`vxd`）、`TuringXceed-Dense`（`txd`）、`AmpereXceed-Dense`（`axd`）、`AdaXceed-Dense`（`adx`）、`BlackwellXceed-Dense`（`bxd`）

---

## 1. 2 軸ビルドトポロジ（`CX_ARCH_PACKS` × `CX_MODEL_SCOPE`）

[`cmake/arch_pack.cmake`](../cmake/arch_pack.cmake) は、`CMakeLists.txt` やコア `vx::` 名前空間を変更することなく、直交する 2 つの軸で全ビルドをパラメータ化します：

1. **ハードウェア軸（`CX_ARCH_PACKS`）**：
   - **`all`** *（上流デフォルト）*：有効な `VX_CUDA_ARCH` / `nvcc` バージョンがサポートするすべてのインストール済みパック（`volta`、`turing`、`ampere`、`ada`、`blackwell`、`portable`）をまとめてコンパイルします：
     - **CUDA 12.8 / 12.9**：Volta `sm_70` および Turing `sm_75` を含む `sm_61..sm_121a` を同時にコンパイル。
     - **CUDA 13.0+**：`nvcc --list-gpu-code` に `sm_70` が含まれない場合、CMake は `src/arch/volta/*.cu` を自動スキップし `sm_75..sm_121a` をクリーンにビルド。
   - **明示リスト**（例：`"volta;portable"`、`"turing;portable"`、`"ampere;portable"`、`"ada;ampere;portable"`、`"blackwell;ampere;portable"`）：指定パックと必須の `portable` フォールバックのみをコンパイルします。

2. **モデル範囲軸（`CX_MODEL_SCOPE`）**：
   - **`all`** *（上流および `*Xceed` デフォルト）*：MoE/ハイブリッド（`qwen4exp`、`mistral5`、`gemma4`、`ds41`、`hy4`）+ 汎用 Dense/VLM（`src/dense/`）の両方をビルド。
   - **`dense`** *（`*Xceed-Dense` 軽量フォークのデフォルト）*：
     - すべての MoE 翻訳単位および MoE ホスト/CUDA ライブラリをビルドグラフから完全除外。
     - 軽量な `vx` バイナリに加え、各フォークの互換エイリアス（`CX_COMPAT_BIN_ALIAS` による `vxd`、`txd`、`axd`、`adx`、`bxd`）を生成します。
   - **`moe`**：汎用 Dense（`src/dense/`）を除き MoE/ハイブリッドファミリーのみをビルド。

---

## 2. ディレクトリ構成とランタイム・マルチパックディスパッチ

複数のアーキテクチャパックは**同一バイナリ**にリンクされ、実行時に検出された GPU ごとの `compute_capability` に基づいて独立ディスパッチされます（グローバル静的 CUDA キャッシュはゼロ、`vx-no-global-cuda-static` により CI 強制）：

```text
CUDAXceed (上流ハブ · 標準バイナリ: vx)
 ├── cmake/arch_pack.cmake             — マルチパック & CX_MODEL_SCOPE リゾルバ + fork/profile.cmake ローダ
 ├── scripts/export_fork.py            — 決定論的 10 ターゲット SSOT エクスポータ（5 MoE + 5 軽量 Dense）
 ├── fork/
 │    ├── profile.cmake                — （任意、派生 MoE フォークにのみコミット；上流には配置しない）
 │    └── profiles/                    — 全 10 リファレンスプロファイル（-DCX_FORK_PROFILE=<name>）
 │         ├── voltaxceed.cmake
 │         ├── turingxceed.cmake
 │         ├── amperexceed.cmake
 │         ├── adaxceed.cmake
 │         ├── blackwellxceed.cmake
 │         ├── voltaxceed-dense.cmake
 │         ├── turingxceed-dense.cmake
 │         ├── amperexceed-dense.cmake
 │         ├── adaxceed-dense.cmake
 │         └── blackwellxceed-dense.cmake
 ├── src/arch/
 │    ├── execution_tier.h             — 標準アーキテクチャ x モデル対応マトリクス（vx arch-matrix）
 │    ├── arch_hooks.h                 — マルチパックレジストリ & ランタイム SM ディスパッチ規約
 │    ├── arch_registry_dispatch.cpp   — 優先順位に従って有効パックを集約 -> portable フォールバック
 │    ├── volta/                       — sm_70 HMMA.884、VTQ 1.0 (64..69)、非対称 TP+EP（TU 単位 70-real）
 │    ├── turing/                      — sm_75 TuringQ TQ4 IMMA.8832（ビットスライス W4A8/W4A4）、IMMA.8816、HMMA.1688（64 KiB SMEM）
 │    ├── ampere/                      — sm_80/86 m16n8k16 & m16n8k32 IMMA、cp.async、FITQ-128 / FITQ 1.0
 │    ├── ada/                         — sm_89 Ada-Dual-8：AdaPair-S8 IMMA、フルレート FP8 E4M3/128、適応型 L2
 │    ├── blackwell/                   — sm_100a/120a/121a 第 5 世代 NVFP4 (kind::mxf4nvf4)、W4A4 / MXFP4 / MXFP8
 │    └── portable/                    — sm_61..sm_121a 全体でポータブル互換を保証する汎用 CUDA フォールバックパック
 ├── src/dense/                        — 汎用 Dense/VLM エンジン（全 5 *-Dense エンジン統合、vx::dense_fitq1）
 ├── src/ds41/                         — クロス OS / クロス SM DeepSeek-V4.1 CED MoE + Engram + DSpark エンジン
 └── src/hy4/                          — クロス SM Hy4.1-flash ハイブリッド Gated-MLA (DSA+SWA) + LatentMoE + Engram + DFly2.1
```

---

## 3. 決定論的 10 フォーク SSOT エクスポート（`scripts/export_fork.py`）

`scripts/export_fork.py` は各フォーク固有の `.git/`、4 言語 `README*.md`、`CHANGELOG.md`、`docs/`、`assets/` を保持したまま、`CUDAXceed` から全 10 リポジトリを決定論的にエクスポートします：

```bash
# 全 10 フォーク（5 MoE + 5 軽量 Dense）を既存ファンアウトディレクトリへ同期
python scripts/export_fork.py --target all --dest-root /path/to/fanout --sync-existing

# 単一フォークをエクスポート（例：TuringXceed または軽量 TuringXceed-Dense）
python scripts/export_fork.py --target turingxceed --dest /path/to/fanout/TuringXceed --sync-existing
python scripts/export_fork.py --target turingxceed-dense --dest /path/to/fanout/TuringXceed-Dense --sync-existing
```

- **フル MoE + Dense フォーク**（`voltaxceed`、`turingxceed`、`amperexceed`、`adaxceed`、`blackwellxceed`）：管理対象のソース・ビルド・テスト・スクリプト・プロファイルツリーを 1:1 同期し、`fork/profile.cmake` の有効化、`LICENSE` + `THIRD_PARTY_NOTICES.md` の同期、フォークスラッグを反映した `.github/workflows/ci.yml` のレンダリングを行います。
- **軽量スタンドアロン Dense/VLM フォーク**（`voltaxceed-dense`、`turingxceed-dense`、`amperexceed-dense`、`adaxceed-dense`、`blackwellxceed-dense`）：`src/dense/*` -> `src/*` と必要最小限の共有コア閉包（約 172〜177 ファイル、MoE デッドウェイト 0）、スタンドアロン `CMakeLists.txt` v1.0.0（`vxd`/`txd`/`axd`/`adx`/`bxd` + `vx` エイリアス）、`LICENSE` + `THIRD_PARTY_NOTICES.md`、ゼロスピル `ptxas` 監査ゲート、統合 GitHub Actions CI を出力します。

---

## 4. 競合ゼロのフォーク ↔ 上流マージワークフロー

1. **特化フォークでの開発**（例：`VoltaXceed`、`TuringXceed`、`AmpereXceed`、`AdaXceed`、`BlackwellXceed` または `*-Dense`）：
   - アーキテクチャ特化カーネルの追加・調整は `src/arch/<pack>/` 内（Dense/VLM 機能は `src/dense/` 内）で行います。
   - SM 固有インライン PTX は `#if __CUDA_ARCH__ == ...`（または機能マクロ）でガードし、マルチアーキテクチャ・ファットバイナリがすべての SM でクリーンにアセンブルされることを保証します。

2. **`CUDAXceed` 上流マージ前の必須検証ゲート**：
   - **ホストビルド & 全ユニットテスト（`30/30 PASS`、全 10 ターゲットを検証する `vx-export-fork-selftest` を含む）**：

     ```bash
     cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release \
       -DVX_CUDA=OFF -DVX_WERROR=ON
     cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
     ```

   - **マルチアーキテクチャ CUDA ビルド（`-DVX_WERROR=ON`、Linux 6 アーキテクチャ `70;75;80;86;89;120a` + Windows MSVC `/W4 /WX`）**：ホットカーネルのレジスタスピル 0（`audit_ptxas_spills.py`）、静的 SMEM `<= 64 KiB` 上限、`vx gpu-kcheck --synthetic`（`0 failures`）、`vx dense kcheck`（`0 failures`）。
   - **定格 TDP 実機ベンチマーク**：
     - 標準 `sparkDash`（EN）+ `sparkDash-KO` を実行（`vx-prefill` 4K/16K/32K + Best-of-3 デコード/投機デコード `T=0.0` & `T=0.7`）。
     - スループットと併せて `E[τ]`、ロスレス検証（`--no-relax`）、物理ルーフライン余地（`<2%` 収束、`CUPTI dropped=0`）を報告します。

3. **対応マトリクスでの昇格**：
   - 検証完了後、[`src/arch/execution_tier.h`](../src/arch/execution_tier.h) および 4 言語 README（`README.md`、`README.ko.md`、`README.zh-CN.md`、`README.ja.md`）を更新します。
   - 該当 `(ModelFamily, Architecture)` セルを `PortableCompat`（`✅`）から `NativeSpecialized`（`⭐`）へ昇格させ、`CUDAXceed` へマージします。

---

## 5. アーキテクチャ別エンジニアリングノート

- **Volta（`sm_70` — Tesla V100 16/32 GB、Titan V）**：
  - オフライン `sm_70` SASS コンパイルには CUDA 12.8–12.9 が必要です。
  - `cp.async` および `ldmatrix` なしで第 1 世代 `mma.sync.aligned.m8n8k4` FP16 Tensor Core（`HMMA.884`）および `VTQ 1.0`（`64..69`）Quadpair レイアウトを使用します。
- **Turing（`sm_75` — Quadro RTX 6000/8000、Titan RTX、RTX 2080 Ti、Tesla T4）**：
  - `cp.async` なしで Turing の SM あたり最大 `64 KiB` 共有メモリ制限を厳守します（`64 KiB` 超過の静的 SMEM カーネル 0 件）。
  - Turing 独自のサブバイト Tensor Core ISA を活用します：`mma.sync.aligned.m8n8k32.row.col.s32.s4.{s4,u4}.s32`（`IMMA.8832`）による **TuringQ（`TQ4`）** ビットスライス `W4A8`/`W4A4`、`IMMA.8816`（`INT8`）、`HMMA.1688`（`FP16`）（スピル `0 B`）。
- **Ampere（`sm_80` GA100 A100 / CMP 170HX および `sm_86` RTX 30 シリーズ / A40 / A6000）**：
  - 検出された SM 数（`70` / `82` / `108` / `120–128` SM）に応じて永続/Split-K ウェーブを動的にサイズ決定します。
  - `mma.m16n8k16` FP16/BF16、`mma.m16n8k32` INT8（符号なし FITQ リング向け `u8×s8`）、`m16n8k64` INT4 TC プリフィル、`STAGES=2|3` `cp.async.cg.16B`（`sm_86` `<= 100 KB`、`sm_80` 最大 `164 KB` SMEM）を活用します。
- **Ada Lovelace（`sm_89` — RTX 4060–4090、L40S、RTX 6000 Ada）**：
  - カード名ハードコーディングゼロ：SM 数、L2 キャッシュ（`24–96 MB`）、最大永続 L2 予算、WDDM/TCC モード、リアルタイム `FP8 f32/f16` MMA サイクル比（`>= 1.35` -> `F16Block128` 2× フルレート GeForce 経路；`< 1.35` -> `F32Direct` データセンター経路）を動的プローブします。
  - `AdaPair-S8` Direct-IMMA（`VTQ` デコード/小バッチ）と 3 ステージ `cp.async` `FP8 E4M3/128` QMMA（`NVFP4` / `MXFP8` / 長文 `VTQ` プリフィル）、および `PRMT + cvt.rn.f16x2.e4m3x2` ハードウェア E2M1 逆量子化を組み合わせます。
- **Blackwell（`sm_100a` B200、`sm_120a` RTX 50 シリーズ / PRO 6000、`sm_121a` DGX Spark ARM64 UMA）**：
  - 第 5 世代 FP4/FP8 Tensor Core PTX（`mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4` / `kind::mxf8f6f4`）を `__CUDA_ARCH__ >= 1200`（または `a` マクロ付き `1000`）でガードします。
  - ネイティブ `NVFP4`、`MXFP4`、`MXFP8`、`W4A4` および ARM64 UMA（`sm_121a`、CUDA 12.9+）をサポートします。
- **今後の量子化ロードマップ（`v1.1`）**：
  - 専用の **`FITQ 2.0`** 量子化フォーマット対応は、次期 **`v1.1`** パッチ/マイナーリリースにて `CUDAXceed` および全 10 フォークへ導入予定です。
