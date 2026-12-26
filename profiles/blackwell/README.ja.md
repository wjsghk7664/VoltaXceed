# BlackwellXceed (`sm_120a` + `sm_121a`) ハードウェアプロファイル & 戦略的量子化

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

**BlackwellXceed** は、CUDA 12.8+ / 13.x 環境における **コンシューマ／ワークステーション向け NVIDIA Blackwell（`sm_120a`: RTX 5060–5090、RTX PRO 6000 Blackwell 96 GB）** および **Grace Blackwell DGX Spark GB10（`sm_121a`: ARM64、128 GB LPDDR5X UMA、227 GB/s）** をターゲットとした `CUDAXceed` の **MoE 専用** フォークです。*（データセンター向け `sm_100a` B200/GB200 および `gemma4` MoE は意図的に特化スコープから除外しています。）*

---

## ターゲットハードウェア基準マトリクス

| SKU / モード | アーキテクチャ | SM 数 | メモリ | ピーク帯域 | L2 キャッシュ | 主要 MoE レシピ |
|---|---|---:|---|---:|---:|---|
| **RTX 5090 32 GB** | `sm_120a` | 170 | `32 GB` GDDR7 | `1,792 GB/s` | `96 MB` | `Qwen4-35B` NVFP4/MXFP4 + `DFlash2`/`DMTP`; `Mistral 5 Nano` **`win32g-nano`** (`NVFP4+VTQ_T2`, Full-VRAM!); `2× 5090` `Flash-Next 125.7B` **`2x5090`** (`NVFP4+VTQ_T3P5`, Full-VRAM!) |
| **RTX PRO 6000 Blackwell 96 GB** | `sm_120a` | 188 | `96 GB` GDDR7 (512-bit) | `1,792 GB/s` | `128 MB` | `Flash-Next 125.7B` All-VRAM NVFP4; `Mistral 5 Nano 95B` All-VRAM; `2× PRO 6000 (192 GB)` `Mistral 5 Flash 422B` **`2xpro6000-flash`** & `DS4.1 552B` (`FP8 32×32 + VTQ_T3`, Full-VRAM!) |
| **RTX 5080 / 5060 Ti 16 GB** | `sm_120a` | 84 / 36 | `16 GB` GDDR7 | `960 / 448 GB/s` | `64 / 32 MB` | `Qwen4-35B` **`win16g`** (`NVFP4` Attn/GDN/Shared/Head + `VTQ_T2P5` Experts = `~11.8 GB` + `DFlash2` Full-VRAM WDDM!) |
| **RTX 5070 12 GB** | `sm_120a` | 48 | `12 GB` GDDR7 | `672 GB/s` | `48 MB` | `Qwen4-35B` **`win12g`** (`NVFP4` Attn/GDN/Shared + `VTQ_T3P5` Head + `VTQ_T2` Experts = `~9.8 GB` Full-VRAM WDDM!) |
| **DGX Spark GB10 (ARM64 UMA)** | `sm_121a` | 48 | `128 GB` LPDDR5X UMA | `227 GB/s` | `24 MB` | `Flash-Next 125.7B` **`spark-128g`**（最高品質）または **`spark-fast`** (`NVFP4+VTQ_T3` 読み出し帯域 `-31%`); `Mistral 5 Nano` **`spark-128g-nano`** |

---

## 戦略的 `NVFP4 + VTQ` ハイブリッド MoE 量子化

MoE アーキテクチャでは **パラメータの 90–96% がスパースな Routed Experts に集中** しており、精度に敏感なルーティング・アテンション・潜在（Latent）・共有（Shared）経路は **4–10%** に過ぎません。敏感な経路を `F32`/`Q8_0`/`NVFP4`/`MXFP8` で保護しつつ、Routed Experts にのみ `VTQ 1.0`（`2.125–3.625 bpw`、`2×R_64` FWHT + E8 トレリス）を選択的に適用することで、VRAM 崖による PCIe ページングを解消（ホストオフロード比 5–10× 高速化）し、DGX Spark の UMA 読み出しトラフィックを大幅に削減します。

| 優先度 & モデル | プリセット | Router / Norms | Dense / Attn / Shared / Latent / Head | Routed Experts | VRAM 重み | ターゲット展開 |
|---|---|---|---|---|---:|---|
| **P1 Qwen4-35B-A3B** | `nvfp4` | `F32` / `Q8_0` | `GGML_NVFP4` (`Q8_0` head) | `GGML_NVFP4` (4.50 bpw) | `~18.5 GB` | RTX 5090 32 GB / Spark |
| **P1 Qwen4-35B-A3B** | **`win16g`** | `F32` / `Q8_0` | **`GGML_NVFP4`** | **`VTQ_T2P5`** (2.625 bpw) | **`~11.8 GB`** | **1× RTX 5060 Ti / 5080 16 GB WDDM (+DF2)** |
| **P1 Qwen4-35B-A3B** | **`win12g`** | `F32` / `Q8_0` | **`GGML_NVFP4`** (`VTQ_T3P5` head) | **`VTQ_T2`** (2.125 bpw) | **`~9.8 GB`** | **1× RTX 5070 12 GB WDDM** |
| **P2 Flash-Next 125.7B** | `spark-128g` | `F32` / `Q8_0` | `Q8_0` | `GGML_NVFP4` (4.50 bpw) | `~73.0 GB` | RTX PRO 6000 96 GB / Spark 128 GB |
| **P2 Flash-Next 125.7B** | **`2x5090`** | `F32` / `Q8_0` | **`GGML_NVFP4`** (`Q8_0` head) | **`VTQ_T3P5`** (3.625 bpw) | **`~56.7 GB`** | **2× RTX 5090 64 GB Full-VRAM** |
| **P2 Flash-Next 125.7B** | **`spark-fast`** | `F32` / `Q8_0` | **`GGML_NVFP4`** | **`VTQ_T3`** (3.125 bpw) | **`~49.1 GB`** | **DGX Spark（デコード帯域 `-31%`）** |
| **P3 Mistral 5 Nano 95B** | **`win32g-nano`** | `F32` / `Q8_0` | **`GGML_NVFP4`** (`D_lat=768` 保護！) | **`VTQ_T2`** (2.125 bpw) | **`~27.1 GB`** | **1× RTX 5090 32 GB Full-VRAM** |
| **P3 Mistral 5 Flash 422B** | **`2xpro6000-flash`** | `F32` / `Q8_0` | **`MXFP8`** Latent/Attn + `NVFP4` Shared | **`VTQ_T3`**（可変 `ffn_exp_ff`） | **`~168 GB`** | **2× RTX PRO 6000 192 GB Full-VRAM** |
| **P4 DeepSeek-V4.1 552B** | Raw HF / VTQ | `F32` / `BF16` | Raw HF `FP8 E4M3 + UE8M0 32×32` | Raw HF `MXFP4_BLK32` または **`VTQ_T3`** | `~154 GB` (VTQ_T3) | **2× RTX PRO 6000 192 GB（Engram 0-VRAM）** |

> **コンバータ**：`tools/blackwell/convert_hf_qwen4exp_blackwell.py` および `tools/blackwell/convert_hf_mistral5_blackwell.py` は上記すべてのプリセット、GPU `vtq_encoder` 統合、非 QAT BF16 チェックポイント向けの **Constant-RMS Norm 吸収**（`--absorb-norm`）をサポートします。

---

## ネイティブ第 5 世代 Blackwell カーネルアーキテクチャ（レジスタスピル `0 B`）

1. **P1/P2 — Qwen4-35B-A3B & Qwen3.8-Flash-Next 125.7B (`qwen4exp`)**
   - **プリフィル**：`GGML_NVFP4` (`scale_vec::4X.ue4m3`)、`MXFP4` (`scale_vec::2X.ue8m0`, `BID∈{0,2}`)、`VX_NVFP4`（1-Term 高速 & 2-Term 残差高精度、`2^-4` プリスケール付き CTA 内オンザフライ `pf_x4` 量子化）向けの第 5 世代 `mma.sync.aligned.kind::mxf4nvf4.block_scale` (`m16n8k64`)、さらに `MXFP8` & `VTQ_T2..T5` 向けの **フルレート MXFP8 (`m16n8k32.kind::mxf8f6f4`)**。
   - **デコード / SpecTree (`B=16` `DFlash2`/`DMTP`/`@embedded MTP`)**：スピルゼロ・ストリーミング `x` 1 サイクル `cvt.rn.f16x2.e2m1x2` グループ化 FP4 MoE (`hc3`) およびバンク競合ゼロ `VtqSmemLut<VTYPE>` + `rot128_2x64_in_reg` グループ化 VTQ MoE (`k_bw_vtq_hc3_gu_swiglu_sm120` & `down`) により、Q8 活性化損失なしで混在 `FP4+VTQ` ペアをサポート。
   - **PCIe Gen5 & UMA チューニング**：`recommended_pull_ctas_for_cc` が `k_pull` を RTX 5090 / PRO 6000 で `16` CTA、5070 Ti / 5080 で `12`、DGX Spark GB10 で `8` に自動スケール（`227 GB/s` UMA 台帳で VRAM/RAM の二重計上を防止）。

2. **P3 — Mistral 5 Nano (95B) & Mistral 5 Flash (422B) (`mistral5`)**
   - **Flash-422B ラグド（Ragged）エキスパート**：エキスパート別 `blk.L.ffn_exp_ff`（`I32[n_expert]`、幅 `0` の死エキスパートのスキップ、密詰め VRAM & ホストスラブ、GPU 側ラグド常駐バケット化）を完全サポート。
   - **ネイティブ FP4、MXFP8 & VTQ**：`bw_m5_try_linear`、`bw_m5_try_moe_up`、`bw_m5_try_moe_down` がプリフィルで第 5 世代 `m16n8k64` (FP4) & `m16n8k32` (MXFP8 & VTQ→MXFP8) Tensor Core を、デコード／SpecTree でスピルゼロ `e2m1x2` / `VtqSmemLut` を実行しつつ、`.fitq` FITQ 1.0、7 KvModes、`kv_ram`、`LL128-F16`、`mistral5_mtp` をそのまま維持。
   - **Pack #5J / #5K-Live (`ReLU²` 厳密ゼロ疎性 + CPU/GPU ハイブリッド)**：実測 `80.39%` の厳密ゼロ `ReLU²` 活性化を活かす Neuron-Major `MXFP4_NM` ZeroSkip（`W_dn` DDR5 読み出しを `5.1×` 削減）、100% コアレス 17B ワープタイル GPU `NM` 転置（`gpu_vs_cpu=99.00 dB`）、4 ニューロン `cn=2..4` AVX-512 累算、全 CCD ストライド固定 `PIN=2` の標準化、および Flash-422B でピン留め RAM を `-49.1 GB` 削減する `AsymT2Q2` モード（`VTQ_T2/T2P5` + `Q2opt_g128` 活性ニューロン残差）。
   - **Pack #5L（ロスレス・オフロード認識ネイティブ MTP、`VX_M5_OFFLOAD_SPEC=1`）**：GGML `Q8_0` LM ヘッド向けコンパクト group-32 **`Q8_0 → Q4` ドラフト LM ショートリスト**（`1.61 GB → 170 MB`、Flash-422B のドラフト LM HBM トラフィックを `9.5×` 削減しつつターゲット検証は全語彙を維持）を解放し、1 パス GPU オンライン Softmax 信頼度（`sum_exp`、追加カーネル／同期ゼロ、CUDA Graph 対応）で閉ループ **`OffloadSpecPolicy`**（`src/spec/offload_spec_policy.h`、オンライン 2×2 WLS ハードウェア検証傾き学習 + 不偏 Robbins-Monro 較正）を駆動してトークン毎の早期打ち切り／`R=1` AR 切替／動的 `d=4..6` 延長を実施。さらに Grammar Jump 上限（`R ≤ 7`、`en_guided` の 99.1 ms コールドスパイク解消）および自由文区間の `d=0` 許可（`ko_guided` の AR 逆転修正）、RaggedLRU 検証昇格の厳格化による棄却ドラフトのキャッシュ汚染防止を実現。

3. **P4 — DeepSeek-V4.1-Flash-1214 (552B) (`ds41`)**
   - **Dense / Attn / Shared / LM-Head (`FP8 E4M3 + UE8M0 32×32`)**：フルレート第 5 世代 `m16n8k32.kind::mxf8f6f4.scale_vec::1X` プリフィル + 1 サイクル `cvt.rn.f16x2.e4m3x2` デコード／SpecTree + スピルゼロ融合共有エキスパート Gate+Up+Clamped-SwiGLU。
   - **384 Routed + 128 DSpark エキスパート**：
     - Raw HF `MXFP4_BLK32`：第 5 世代 `m16n8k64.scale_vec::2X.ue8m0` プリフィル + スピルゼロ 1 サイクル `e2m1x2` デコード／SpecTree（Volta の Q8/Q14 4 回起動に対し 2 回）。
     - `VTQ 1.0` QP (`VTQ_T2..T5`)：DS4.1 の `[M=8 × K=128]` Quadpair スーパータイル上で直接実行するフルレート第 5 世代 `m16n8k32.mxf8f6f4` MXFP8 TC プリフィル（`k_bw_ds41_vtq_qp_mxfp8_gu/down_sm120`、15.7 KiB SMEM、0 スピル！）。
   - **Pack #DS5（ロスレス・オフロード認識 TreeSpark + ゼロ `tail_sync` GPU-Cold、`VXDS_OFFLOAD_SPEC=1`）**：GPU 計算済みの累積 `st->log_prob[u]`（既存ピン留め D2H に +64 B 追加、追加同期ゼロ）を出力し、分岐 `TreeSpark` ツリーと線形チェーンの双方に厳密トポロジカル最良優先 **`OffloadSpecPolicy::prune_tree`** を適用（`en_prose` の `0.95×` 過剰ドラフトを解消し、線形剪定時に Suffix/Grammar Jump を自動解禁）。`run_deferred_gpu_cold()` の層毎ブロッキング `cudaStreamSynchronize(h2d_stream_)` を層間非同期ダブルバッファ・ステージングへ置換（AR・投機双方で 40 層あたり `~18–20 ms` のストールを除去）し、低常駐 S3-FIFO の VRAM 昇格を確定コミットルート行 `m == 0` に限定。

---

## 環境変数トグル

| 変数 | デフォルト | 用途 |
|---|---:|---|
| `VX_BW_FP4_PF` | `1` | Blackwell 第 5 世代 FP4 プリフィル GEMM の有効／無効（`qwen4exp`） |
| `VX_BW_FP4_HC3` | `1` | Blackwell ネイティブ FP4 / VTQ グループ化 MoE デコード（`hc3`）の有効／無効 |
| `VX_BW_VTQ_MXFP8_PF` | `1` | Blackwell フルレート MXFP8 `VTQ 1.0` プリフィルの有効／無効 |
| `VX_BW_M5_FP4` | `1` | Blackwell ネイティブ FP4/MXFP8/VTQ Mistral 5 リニア & Latent MoE の有効／無効 |
| `VX_BW_DS41` | `1` | Blackwell ネイティブ MXFP8、MXFP4 & VTQ-MXFP8 DeepSeek-V4.1 カーネルの有効／無効 |
| `VX_M5_NM_DOWN` | `0` | Pack #5J-A / #5K-Live：Neuron-Major `MXFP4_NM` 厳密 `ReLU²` ZeroSkip（`80.39%` 厳密ゼロ、`W_dn` DDR5 トラフィック `5.1×` 削減；MTP/C16 および帯域制限 CPU で優位） |
| `VX_M5_ASYM_T2Q2` | `0` | Pack #5J-B：非対称 `VTQ_T2/T2P5` (`VX_M5_ASYM_UP_TIER=t2\|t2p5`) + `Q2opt_g128` 活性ニューロン残差 (`VX_M5_UP_RES_PCT=15`) + `MXFP4_NM`（Flash-422B のピン留め RAM `-49.1 GB`） |
| `VX_M5_CPU_PIN` | `auto`（サーバー `2` / ハイブリッド `1`） | CPU MoE スレッド固定（`2`: 全 CCD/NUMA 均等ストライド、`1`: 密集配置、`0`: OS スケジューラ任せ） |
| `VX_M5_SPARSITY_PROF` | `0` | 厳密 `ReLU²` ゼロ率、`W_dn` スキップ率、`Q2opt` 精緻化率のテレメトリログ出力 |
| `VX_M5_OFFLOAD_SPEC` | `1` | Pack #5L：Mistral 5 MTP 向け閉ループ `OffloadSpecPolicy`（同期レス GPU Softmax 早期打ち切り／延長、Grammar Jump/Suffix オフロード上限、散文 `d=0` 回帰；`0` で無効；`exact`/`reproducible` では自動無効） |
| `VXDS_OFFLOAD_SPEC` | `1` | Pack #DS5：DeepSeek-V4.1 向け閉ループ `OffloadSpecPolicy` 厳密 `TreeSpark` `log_prob` 剪定 & Suffix/Grammar オフロード上限（`0` で無効；`VXDS_DSPARK_MIN_DRAFT`/`MIN_CONF` 明示指定時は自動無効） |
