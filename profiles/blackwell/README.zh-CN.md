# BlackwellXceed (`sm_120a` + `sm_121a`) 硬件配置与战略量化

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

**BlackwellXceed** 是从 `CUDAXceed` 分支出的 **MoE 专用** 引擎，面向 **消费级/工作站 NVIDIA Blackwell (`sm_120a`：RTX 5060–5090、RTX PRO 6000 Blackwell 96 GB)** 以及 **Grace Blackwell DGX Spark GB10 (`sm_121a`：ARM64、128 GB LPDDR5X UMA、227 GB/s)**，基于 CUDA 12.8+ / 13.x。*(数据中心 `sm_100a` B200/GB200 及 `gemma4` MoE 有意排除在本次特化范围之外。)*

---

## 目标硬件基线矩阵

| SKU / 模式 | 架构 | SM 数 | 显存 / 内存 | 峰值带宽 | L2 缓存 | 主要 MoE 配方 |
|---|---|---:|---|---:|---:|---|
| **RTX 5090 32 GB** | `sm_120a` | 170 | `32 GB` GDDR7 | `1,792 GB/s` | `96 MB` | `Qwen4-35B` NVFP4/MXFP4 + `DFlash2`/`DMTP`；`Mistral 5 Nano` **`win32g-nano`** (`NVFP4+VTQ_T2`，全显存！)；`2× 5090` `Flash-Next 125.7B` **`2x5090`** (`NVFP4+VTQ_T3P5`，全显存！) |
| **RTX PRO 6000 Blackwell 96 GB** | `sm_120a` | 188 | `96 GB` GDDR7 (512-bit) | `1,792 GB/s` | `128 MB` | `Flash-Next 125.7B` 全显存 NVFP4；`Mistral 5 Nano 95B` 全显存；`2× PRO 6000 (192 GB)` `Mistral 5 Flash 422B` **`2xpro6000-flash`** 与 `DS4.1 552B` (`FP8 32×32 + VTQ_T3`，全显存！) |
| **RTX 5080 / 5060 Ti 16 GB** | `sm_120a` | 84 / 36 | `16 GB` GDDR7 | `960 / 448 GB/s` | `64 / 32 MB` | `Qwen4-35B` **`win16g`** (`NVFP4` Attn/GDN/Shared/Head + `VTQ_T2P5` Experts = `~11.8 GB` + `DFlash2` 全显存 WDDM！) |
| **RTX 5070 12 GB** | `sm_120a` | 48 | `12 GB` GDDR7 | `672 GB/s` | `48 MB` | `Qwen4-35B` **`win12g`** (`NVFP4` Attn/GDN/Shared + `VTQ_T3P5` Head + `VTQ_T2` Experts = `~9.8 GB` 全显存 WDDM！) |
| **DGX Spark GB10 (ARM64 UMA)** | `sm_121a` | 48 | `128 GB` LPDDR5X UMA | `227 GB/s` | `24 MB` | `Flash-Next 125.7B` **`spark-128g`**（最高质量）或 **`spark-fast`** (`NVFP4+VTQ_T3` 读取带宽 `-31%`)；`Mistral 5 Nano` **`spark-128g-nano`** |

---

## 战略级 `NVFP4 + VTQ` 混合 MoE 量化

在 MoE 架构中，**90–96% 的参数集中在稀疏 Routed Experts 中**，而敏感的路由、注意力、潜空间（Latent）与共享（Shared）通路仅占 **4–10%**。将敏感通路保留在 `F32`/`Q8_0`/`NVFP4`/`MXFP8`，并仅对 Routed Experts 选择性应用 `VTQ 1.0` (`2.125–3.625 bpw`、`2×R_64` FWHT + E8 网格编码)，可以彻底消除显存悬崖导致的 PCIe 分页（较主机卸载快 5–10×），同时大幅削减 DGX Spark 的 UMA 读取流量：

| 优先级与模型 | 预设 | Router / Norms | Dense / Attn / Shared / Latent / Head | Routed Experts | 显存权重 | 目标部署 |
|---|---|---|---|---|---:|---|
| **P1 Qwen4-35B-A3B** | `nvfp4` | `F32` / `Q8_0` | `GGML_NVFP4` (`Q8_0` head) | `GGML_NVFP4` (4.50 bpw) | `~18.5 GB` | RTX 5090 32 GB / Spark |
| **P1 Qwen4-35B-A3B** | **`win16g`** | `F32` / `Q8_0` | **`GGML_NVFP4`** | **`VTQ_T2P5`** (2.625 bpw) | **`~11.8 GB`** | **1× RTX 5060 Ti / 5080 16 GB WDDM (+DF2)** |
| **P1 Qwen4-35B-A3B** | **`win12g`** | `F32` / `Q8_0` | **`GGML_NVFP4`** (`VTQ_T3P5` head) | **`VTQ_T2`** (2.125 bpw) | **`~9.8 GB`** | **1× RTX 5070 12 GB WDDM** |
| **P2 Flash-Next 125.7B** | `spark-128g` | `F32` / `Q8_0` | `Q8_0` | `GGML_NVFP4` (4.50 bpw) | `~73.0 GB` | RTX PRO 6000 96 GB / Spark 128 GB |
| **P2 Flash-Next 125.7B** | **`2x5090`** | `F32` / `Q8_0` | **`GGML_NVFP4`** (`Q8_0` head) | **`VTQ_T3P5`** (3.625 bpw) | **`~56.7 GB`** | **2× RTX 5090 64 GB 全显存** |
| **P2 Flash-Next 125.7B** | **`spark-fast`** | `F32` / `Q8_0` | **`GGML_NVFP4`** | **`VTQ_T3`** (3.125 bpw) | **`~49.1 GB`** | **DGX Spark（解码带宽 `-31%`）** |
| **P3 Mistral 5 Nano 95B** | **`win32g-nano`** | `F32` / `Q8_0` | **`GGML_NVFP4`** (`D_lat=768` 保护！) | **`VTQ_T2`** (2.125 bpw) | **`~27.1 GB`** | **1× RTX 5090 32 GB 全显存** |
| **P3 Mistral 5 Flash 422B** | **`2xpro6000-flash`** | `F32` / `Q8_0` | **`MXFP8`** Latent/Attn + `NVFP4` Shared | **`VTQ_T3`**（不规则 `ffn_exp_ff`） | **`~168 GB`** | **2× RTX PRO 6000 192 GB 全显存** |
| **P4 DeepSeek-V4.1 552B** | Raw HF / VTQ | `F32` / `BF16` | Raw HF `FP8 E4M3 + UE8M0 32×32` | Raw HF `MXFP4_BLK32` 或 **`VTQ_T3`** | `~154 GB` (VTQ_T3) | **2× RTX PRO 6000 192 GB（Engram 0-VRAM）** |

> **转换器**：`tools/blackwell/convert_hf_qwen4exp_blackwell.py` 与 `tools/blackwell/convert_hf_mistral5_blackwell.py` 支持上述全部预设、GPU `vtq_encoder` 集成，以及面向非 QAT BF16 检查点的 **Constant-RMS 归一化吸收** (`--absorb-norm`)。

---

## 原生第 5 代 Blackwell 内核架构（`0 B` 寄存器溢出）

1. **P1/P2 — Qwen4-35B-A3B 与 Qwen3.8-Flash-Next 125.7B (`qwen4exp`)**
   - **预填充（Prefill）**：面向 `GGML_NVFP4` (`scale_vec::4X.ue4m3`)、`MXFP4` (`scale_vec::2X.ue8m0`, `BID∈{0,2}`) 与 `VX_NVFP4`（1-Term 快速与 2-Term 残差精确；CTA 内即时 `pf_x4` 量化带 `2^-4` 预缩放）的第 5 代 `mma.sync.aligned.kind::mxf4nvf4.block_scale` (`m16n8k64`)，以及面向 `MXFP8` 与 `VTQ_T2..T5` 的 **全速率 MXFP8 (`m16n8k32.kind::mxf8f6f4`)**。
   - **解码 / SpecTree (`B=16` `DFlash2`/`DMTP`/`@embedded MTP`)**：零溢出流式 `x` 1 周期 `cvt.rn.f16x2.e2m1x2` 分组 FP4 MoE (`hc3`) 以及零 Bank 冲突 `VtqSmemLut<VTYPE>` + `rot128_2x64_in_reg` 分组 VTQ MoE (`k_bw_vtq_hc3_gu_swiglu_sm120` 与 `down`)，支持混合 `FP4+VTQ` 组合且无 Q8 激活损失。
   - **PCIe Gen5 与 UMA 调优**：`recommended_pull_ctas_for_cc` 在 RTX 5090 / PRO 6000 上将 `k_pull` 自动扩展至 `16` CTA，在 5070 Ti / 5080 上为 `12`，在 DGX Spark GB10 上为 `8`（`227 GB/s` UMA 账本且无显存/内存重复计费）。

2. **P3 — Mistral 5 Nano (95B) 与 Mistral 5 Flash (422B) (`mistral5`)**
   - **Flash-422B 不规则（Ragged）专家**：完整支持逐专家 `blk.L.ffn_exp_ff` (`I32[n_expert]`、零宽度死专家跳过、紧凑显存与主机 Slab、GPU 侧不规则常驻分桶)。
   - **原生 FP4、MXFP8 与 VTQ**：`bw_m5_try_linear`、`bw_m5_try_moe_up` 与 `bw_m5_try_moe_down` 在预填充执行第 5 代 `m16n8k64` (FP4) 与 `m16n8k32` (MXFP8 & VTQ→MXFP8) Tensor Core，在解码/SpecTree 执行零溢出 `e2m1x2` / `VtqSmemLut`，同时完整保留 `.fitq` FITQ 1.0、7 种 KvMode、`kv_ram`、`LL128-F16` 与 `mistral5_mtp`。
   - **Pack #5J / #5K-Live (`ReLU²` 精确零稀疏 + CPU/GPU 混合)**：利用实测 `80.39%` 精确零 `ReLU²` 激活的 Neuron-Major `MXFP4_NM` ZeroSkip（`W_dn` DDR5 读取减少 `5.1×`）、100% 合并访存的 17B Warp-Tile GPU `NM` 转置 (`gpu_vs_cpu=99.00 dB`)、4 神经元 `cn=2..4` AVX-512 累加、全 CCD 跨步绑核 `PIN=2` 默认化，以及节省 `-49.1 GB` 锁页内存的 `AsymT2Q2` 模式 (`VTQ_T2/T2P5` + `Q2opt_g128` 活跃神经元残差)。
   - **Pack #5L（无损卸载感知原生 MTP，`VX_M5_OFFLOAD_SPEC=1`）**：为 GGML `Q8_0` LM Head 解锁紧凑 32 分组 **`Q8_0 → Q4` 草稿短表**（`1.61 GB → 170 MB`，Flash-422B 草稿 HBM 读取降低 `9.5×` 同时目标验证保持全词表），通过单遍 GPU 在线 Softmax 置信度（`sum_exp`，0 额外核函数/同步，兼容 CUDA Graph）驱动闭环 **`OffloadSpecPolicy`**（`src/spec/offload_spec_policy.h`，在线 2×2 WLS 硬件验证斜率学习 + 无偏 Robbins-Monro 校准）实现逐 Token 早停 / `R=1` AR 回退 / 动态 `d=4..6` 延伸，限制 Grammar Jump 上限（`R ≤ 7`，消除 `en_guided` 99.1 ms 冷专家尖刺）并在自由文本语法区间允许 `d=0`（修复 `ko_guided` AR 倒退），同时收紧 RaggedLRU 验证晋升策略以防止被拒草稿污染缓存。

3. **P4 — DeepSeek-V4.1-Flash-1214 (552B) (`ds41`)**
   - **Dense / Attn / Shared / LM-Head (`FP8 E4M3 + UE8M0 32×32`)**：全速率第 5 代 `m16n8k32.kind::mxf8f6f4.scale_vec::1X` 预填充 + 1 周期 `cvt.rn.f16x2.e4m3x2` 解码/SpecTree + 零溢出融合共享专家 Gate+Up+Clamped-SwiGLU。
   - **384 Routed + 128 DSpark 专家**：
     - Raw HF `MXFP4_BLK32`：第 5 代 `m16n8k64.scale_vec::2X.ue8m0` 预填充 + 零溢出 1 周期 `e2m1x2` 解码/SpecTree（2 次核发射对比 Volta 的 4 次 Q8/Q14 发射）。
     - `VTQ 1.0` QP (`VTQ_T2..T5`)：直接在 DS4.1 的 `[M=8 × K=128]` Quadpair 超级瓦片上运行全速率第 5 代 `m16n8k32.mxf8f6f4` MXFP8 TC 预填充（`k_bw_ds41_vtq_qp_mxfp8_gu/down_sm120`，15.7 KiB SMEM，0 溢出！）。
   - **Pack #DS5（无损卸载感知 TreeSpark + 零 `tail_sync` GPU-Cold，`VXDS_OFFLOAD_SPEC=1`）**：导出 GPU 已计算的累积 `st->log_prob[u]`（在现有锁页 D2H 中仅增加 +64 B，0 额外同步），对分支 `TreeSpark` 树与线性链统一执行精确拓扑最佳优先 **`OffloadSpecPolicy::prune_tree`**（消除 `en_prose` `0.95×` 过度草拟并在剪枝为线性时自动解锁 Suffix/Grammar Jump）；将 `run_deferred_gpu_cold()` 中的逐层阻塞 `cudaStreamSynchronize(h2d_stream_)` 替换为跨层异步双缓冲暂存（消除 AR 与投机共用的每 40 层 `~18–20 ms` 停顿）；并将低常驻率下的 S3-FIFO 显存晋升限定在确定提交的根行 `m == 0`。

---

## 环境变量开关

| 变量 | 默认值 | 用途 |
|---|---:|---|
| `VX_BW_FP4_PF` | `1` | 启用/禁用 Blackwell 第 5 代 FP4 预填充 GEMM (`qwen4exp`) |
| `VX_BW_FP4_HC3` | `1` | 启用/禁用 Blackwell 原生 FP4 / VTQ 分组 MoE 解码 (`hc3`) |
| `VX_BW_VTQ_MXFP8_PF` | `1` | 启用/禁用 Blackwell 全速率 MXFP8 `VTQ 1.0` 预填充 |
| `VX_BW_M5_FP4` | `1` | 启用/禁用 Blackwell 原生 FP4/MXFP8/VTQ Mistral 5 线性层与潜空间 MoE |
| `VX_BW_DS41` | `1` | 启用/禁用 Blackwell 原生 MXFP8、MXFP4 与 VTQ-MXFP8 DeepSeek-V4.1 内核 |
| `VX_M5_NM_DOWN` | `0` | Pack #5J-A / #5K-Live：Neuron-Major `MXFP4_NM` 精确 `ReLU²` ZeroSkip（`80.39%` 精确零、`W_dn` DDR5 流量减少 `5.1×`；在 MTP/C16 与带宽受限 CPU 上占优） |
| `VX_M5_ASYM_T2Q2` | `0` | Pack #5J-B：非对称 `VTQ_T2/T2P5` (`VX_M5_ASYM_UP_TIER=t2\|t2p5`) + `Q2opt_g128` 活跃神经元残差 (`VX_M5_UP_RES_PCT=15`) + `MXFP4_NM`（Flash-422B 节省 `-49.1 GB` 锁页内存） |
| `VX_M5_CPU_PIN` | `auto`（服务器 `2` / 混合 `1`） | CPU MoE 线程绑核（`2`：跨全部 CCD/NUMA 跨步分散，`1`：紧凑绑定，`0`：由操作系统调度） |
| `VX_M5_SPARSITY_PROF` | `0` | 记录精确 `ReLU²` 零比例、`W_dn` 跳过率与 `Q2opt` 精修率遥测日志 |
| `VX_M5_OFFLOAD_SPEC` | `1` | Pack #5L：面向 Mistral 5 MTP 的闭环 `OffloadSpecPolicy`（零同步 GPU Softmax 早停/延伸、Grammar Jump/Suffix 卸载上限、散文 `d=0` 回退；`0` 禁用；`exact`/`reproducible` 自动关闭） |
| `VXDS_OFFLOAD_SPEC` | `1` | Pack #DS5：面向 DeepSeek-V4.1 的闭环 `OffloadSpecPolicy` 精确 `TreeSpark` `log_prob` 剪枝器及 Suffix/Grammar 卸载上限（`0` 禁用；显式设置 `VXDS_DSPARK_MIN_DRAFT`/`MIN_CONF` 时自动关闭） |
