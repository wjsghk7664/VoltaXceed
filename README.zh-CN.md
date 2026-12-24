# VoltaXceed

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#适用范围与系统要求"><img src="https://img.shields.io/badge/Target-NVIDIA%20Volta%20sm__70-76B900.svg" alt="目标平台：NVIDIA Volta sm_70" /></a>
  <a href="docs/CLI_AND_ENV.md#1-build-instructions-linux-x86_64--volta-sm_70--cuda-128--129"><img src="https://img.shields.io/badge/CUDA-12.8%20%7C%2012.9-blue.svg" alt="CUDA 12.8 | 12.9" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="许可证：MIT" /></a>
</p>

**VoltaXceed** 是一款专为 **NVIDIA Volta (`sm_70`: Tesla V100 16/32 GB、Titan V)** GPU 打造的独立 C++20/CUDA 推理引擎。

- **支持模型**：以极限吞吐量运行 **Qwen4-35B-A3B**、**Qwen3.8-Flash-Next (120B)**、**Mistral 5（`95B` 与 `Flash-422B`）** 与 **DeepSeek-V4.1-Flash**。
- **内核与卸载**：原生 **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** Direct-`HMMA.884` Tensor Core 内核，以及自动三级 `VRAM ↔ Pinned RAM ↔ SSD` 卸载机制。
- **投机解码与服务**：支持投机解码（`DFlash2-B16` / `DMTP` / 原生 `MTP`）、提示词感知型 `--lang-guard`，以及兼容 OpenAI/Anthropic/Ollama 的 HTTP 服务器。

**快速跳转：** [快速开始](#快速开始) · [1,000+ tok/s 性能展示](#volta-sm_70-性能展示-tesla-v100-达成-100226-toks) · [基准测试](#标准纯出厂默认频率基准测试) · [配置速查表](#最佳配置速查表-sm_70-v100) · [更新内容](#v045-更新内容) · [文档导航](#文档导航)

---

## Volta `sm_70` 性能展示: Tesla V100 达成 `1,002.26 tok/s`

<p align="center">
  <img src="assets/voltaxceed_qwen4_1000tok_live.gif" alt="VoltaXceed 在 NVIDIA Tesla V100 上实时实现 1,000+ tok/s 解码" width="92%" />
</p>

在 **`6× Tesla V100-SXM2-16GB`**（`4× TP-EP-4` 目标模型 + `2×` 双卡 `DFlash2-B16` 前瞻草稿，`100% ALL-VRAM`，`ECC DBE = 0`）上运行 **`Qwen4-35B-A3B-KO`**（[VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) · [VTQ 1.0](https://github.com/wjsghk7664/VTQ)）：

- **时钟调优（`volta-doctor`，保持出厂 `300 W` TDP 与原厂 VFE 电压范围内）**：
  - 单流宽松接受（`C=1`，`T=0.0`，`--relax 0.30 --relax-prose 0.10`，`v0.4.2` 之前的宽松配置）：**`1,002.26 tok/s`**（`E[τ]=11.59`，`3/3` 次均 `> 1,001 tok/s`，`TTFT = 62.0 ms`）
  - **100% 严格无损（`v0.4.2` 默认值 / `--no-relax`）**：**`886.28 tok/s`**（EN Code）/ **`872.72 tok/s`**（KO Struct）——与目标模型 `256/256` 完全一致
  - **`T=0.7` 无损采样**：**`804.50 tok/s`**（KO Struct）
  - **纯预填充（`vx-prefill --opt-in pf_hi`）**：**`10,148.6 tok/s`**（`4K`，`0.404 s`）· **`8,699.7`**（`16K`）· **`8,537.0`**（`32K`）
- **100% 纯出厂默认频率（`300 W` TDP、`877.5 MHz` HBM2、`<= 1,530 MHz` SM、零超频）**：
  - 宽松模式（`4+2`，`--relax 0.30 --relax-prose 0.10`）：**`797.67 tok/s`**（`E[τ]=10.52`）· **严格无损（`v0.4.2` 默认值 / `--no-relax`）**：**`748.34 tok/s`**（`4+1`）/ **`745.71 tok/s`**（`4+2`）
  - **纯预填充（`4K`）**：**`9,297.7 tok/s`**（`0.441 s`）
- 完整 10 领域数据表、硬件配置披露与复现步骤： **[docs/SHOWCASE_QWEN4_1000TOK_V100.md](docs/SHOWCASE_QWEN4_1000TOK_V100.md)**（[volta-doctor](https://github.com/wjsghk7664/volta-doctor)）

---

## 快速开始

### 1. 编译构建（Linux `x86_64`，CUDA 12.8 / 12.9，GCC 13–14）

```bash
cmake -S . -B build-volta -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-volta -j
```

> [!NOTE]
> 构建机上没有 Volta GPU？传入 `-DVX_CUDA=OFF` 即可仅编译主机端工具（`ctest`、`vx sim`、`vx inspect`、`vx plan --cards ...`）。

### 2. 拉取预量化模型与投机草稿模型

```bash
# List curated Hugging Face presets (resumable + SHA-256 verified)
./build-volta/vx pull --list

# Qwen4-35B-A3B VTQ 5.1bpw + recommended Block-16 DFlash2 drafter
./build-volta/vx pull qwen4-vtq-5.1bpw --dir ./models/qwen4-vtq51 --yes
./build-volta/vx pull qwen4-dflash2-b16 --dir ./models/qwen4-dflash2-b16 --yes
```

<details>
<summary><b>精选配套模型与草稿模型目录（Hugging Face: <code>karwin7664</code>）</b></summary>

- **Qwen4-35B-A3B** *（内置官方 12 月 7 日 MTP `e45bb95` + `DFlash2-B16` + 社区 GGUF）*：
  - **VTQ 1.0（`2.2 → 5.1 bpw`，编码器：[wjsghk7664/VTQ](https://github.com/wjsghk7664/VTQ)）**：[5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw)、[4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw)、[4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw)、[3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.7bpw)、[3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.4bpw)、[2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.8bpw)、[2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw)
  - **Block-16 草稿模型**：[DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16)（`790 MB`，`vx pull qwen4-dflash2-b16`，推荐）、[DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16)（`vx pull qwen4-dmtp-b16`）、[DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4)（`vx pull qwen4-dmtp-v4`）
  - **FITQ-128 与 `Q8_0`**：[FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw)（`vx pull qwen4-4.2bpw`）、[FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw)、[FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw)、[Q8_0](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0)（核心体积 `38.13 GB`）
- **Qwen3.8-Flash-Next（`120B MoE`，内置 `mtp.vxd`）**：
  - **VTQ 1.0**：[3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw)（`55.05 GB`，`vx pull flash-vtq-3.4bpw`，`64 GB` / `1×` / `2×` 标准基线）、[5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-5.1bpw)（`96 GB`）、[4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.2bpw)（`80 GB` `1+4` 混合拓扑）、[2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.2bpw)（`48 GB`）
  - **FITQ-128 与 `NL3`**：[FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw)（`vx pull flash-3.4bpw`）、[NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256)（`55.5 GB`）、[NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS)（`46.5 GB`）
- **Mistral 5（`NemoChonk-Nano-95B-A7B-Preview`，`mistral5` + `mistral5_mtp`）**：
  - 路由 MoE 专家采用 `VTQ 1.0`（`VTQ_T2..T5`），稠密层/注意力层/输出头采用 `Q8_0`/`F16`/`BF16`/`F32`；配套 `mistral5_mtp` 通过 `mistral5.mtp.file` 自动发现
- 完整目录：**[docs/MODELS.md](docs/MODELS.md)**

</details>

### 3. 检测硬件、终端对话或启动 HTTP 服务器

```bash
# 1. Inspect detected V100 GPUs, public VX_* env vars, and 3-tier memory plan
./build-volta/vx probe
./build-volta/vx env
./build-volta/vx plan ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf --notice

# 2. Interactive terminal chat (strict lossless greedy)
./build-volta/vx chat /path/to/model-00001.gguf \
  --stages auto --lang-guard auto --temperature 0 --no-relax

# 3. OpenAI / Anthropic / Ollama HTTP server on 127.0.0.1:8080 (with /metrics & streaming tool calls)
./build-volta/vx serve /path/to/model-00001.gguf \
  --stages auto --lang-guard auto \
  --temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05 \
  --host 127.0.0.1 --port 8080
```

> [!TIP]
> **输出质量与语言护栏：**
>
> - **纯韩语对话** *（零非预期英文/外语混入；遇到代码/英文时自动解除）*：`--lang-guard auto-ko-only`
>
> - **全局纯英文** *（屏蔽韩文/CJK 字符 + 自动选用纯英文 64K 草稿词表）*：`--lang-guard auto-en`
>
> - 推荐采样器设置（`repetition_penalty=1.0`，可选 `--dry-multiplier 0.6`）及客户端提示：**[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)**

---

## 适用范围与系统要求

VoltaXceed 有意针对 Volta（`sm_70`）进行深度专精，而非通用型推理框架：

- **GPU**：NVIDIA Volta `sm_70`（`Tesla V100-SXM2 / PCIe 16/32 GB`、`Titan V 12 GB`）。
- **平台**：Linux `x86_64`（`AVX2`）、**CUDA 12.8 / 12.9** *（CUDA 13.x 已移除 `sm_70` 支持）*，以及 NVIDIA 闭源专有驱动 **`< R590`** *（`nvidia-open` 不支持 Volta）*。
- **支持的模型架构**：
  - **`qwen4exp`**：`Qwen4-35B-A3B`（`40L / 256E`）与 `Qwen3.8-Flash-Next`（`48L / 512E`），覆盖 **44 种权重格式**（`1.5–16 bpw`：`VTQ_T2..T5`、`FITQ-128`、`NL3`/`NL4`、标准 GGUF `IQ3_*..Q8_0/BF16`）。
  - **`mistral5`**：`NemoChonk-Nano-95B-A7B-Preview`（`40L`）与 `NemoChonk-Flash-422B-A24B-Preview`（`52L`：`40× GDP + 12× Sparse MQA/DSA`，`512E` 变长 `pad128` `VTQ` / 神经元主序 `VTQ_NM`，Tekken v15，`mistral5_mtp`，双机 RoCEv2 RDMA `vx m5-aux-worker` 与 `vx m5-pp-worker`）。
  - **`deepseek_v41`**：`DeepSeek-V4.1-Flash`（`40L / 384E`，CSA2，`Engram` 内存旁路，多级 `VTQ` `Opt265`，`DSpark-3L` + `TreeSpark`，双机 RoCEv2 RDMA `vx ds41-aux-worker` 与 `vx ds41-pp-worker`）。
- **CI 与可复现性**：
  - GitHub Actions 持续验证主机端构建（`-DVX_CUDA=OFF`，`CTest 12/12`）、ASan+UBSan 以及 `sm_70` CUDA 12.9 编译检查（`-DVX_WERROR=ON`）。
  - 物理实测基准采用已提交至 [`benchmarks/prompts/`](benchmarks/prompts/README.md) 的提示词集（含 `SHA256SUMS.txt`）；详见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md#6-reproducing-benchmarks--verification-gates)。

---

## `v0.4.5` 更新内容

- **Mistral 5 通用拓扑自适应多阶段混合 `TP × PP` 与双节点 `40GbE RoCEv2 PP` + 原生 `mistral5_mtp`（`--pp-peer`、`vx m5-pp-worker`）**：
  - 自动探测单机纯 `PP-N`、单机混合 `TP × PP` 及双机 `40GbE/RoCEv2` 异构集群的 NVLink 团、PCIe P2P/严格 IOMMU 边界与混搭显存层级，内置精确 DP 层切分求解器、分阶段 CUDA Graph（`graph=pp-stage+mtp`）、独立 Q4S 草稿 `lm_head`（`q4h=1`）及 `0`-RTT 捎带提交。
  - **拓扑自适应流水线方向（`Remote-Head → Local-NV4-Tail`，`VX_M5_PP_REMOTE_HEAD=auto`）**：自动将 `lm_head`（`V/4`）与单图融合 `mistral5_mtp`（`d=3..6`）本地部署在更高带宽的 `4× NVLink4` 节点。在 `9× V100` `NemoChonk-Flash-422B`（`100.0%` All-VRAM、零环境变量、严格无损）下实测：`T=0.0` 10 领域均速 **`88.79 tok/s`** / `T=0.7` **`88.45 tok/s`**（峰值 **`137.90 tok/s`**，相对 `RAW 54.21` 实现 `256/256` 位精确一致）、`C=8` **`196.26 / 214.09` overlap-dec**、`32K` 纯预填充 **`3,315.8 tok/s`**（`VX_M5_PP_REMOTE_HEAD=0` 时 **`3,892.7 tok/s`**）。
- **Mistral 5 硅片下限优化战役（Wave 1A–3B）**：
  - 引入排序分桶与变长分带 `StridedBatched` cuBLAS MoE、序列并行 MoE、Volta `HMMA.884` LM-Head（`N_TILES ∈ {1,2,4}`）、多瓦片 `Q8S HMMA`（`R <= 32`）以及平铺行 32 槽验证缓冲池（`-176 MB/GPU`）。
  - **`Nano-95B 4.2bpw`**（`4× V100` NVLink2）：`4K/16K/32K` 预填充 **`7,313.7 / 6,615.8 / 6,837.0 tok/s`**（`chunk=4096`）、`C=1` **`417.94 tok/s`**（`6×` **`428.74`**）、`C=16` 单图无损 **`1,162.05 / 1,353.09 tok/s`**。
  - **`Flash-422B VTQ_NM`**（`9× V100` `4+2+3R` `100%` All-VRAM）：预填充 **`2,615.5 / 2,590.1 / 2,525.3 tok/s`**、`T=0.0` **`147.69 均速 / 220.39 峰值 tok/s`**、`T=0.7` **`138.29 tok/s`**、`C=8` **`298.28 / 318.97 tok/s`**。
- **DeepSeek-V4.1-Flash 双节点 RoCEv2 PP（`32K` 预填充 `3,894.7 tok/s`）与 Volta `sm_70` 超吸收升级**：
  - `9× V100` `DeepSeek-V4.1-Flash` 双节点 PP 达成 `100%` All-VRAM（`0%` CPU 卸载）、`4K/16K/32K` 预填充 **`2,204.8 / 3,465.7 / 3,894.7 tok/s`** 与 `T=0.0` 无损 **`123.83 tok/s`**（`DSpark` + `TreeSpark`）。
  - 新增对称 `LL16`、拓扑自适应 `VX_DECODE_DCP`、`2D` KV 块表、CUDA OOM 故障隔离 + `DFlash2` 即时回退、`148` 个公开 `VX_*` 环境变量以及 `vx plan` 拓扑顾问（[CHANGELOG.md](CHANGELOG.md)）。

<details>
<summary><b>往期版本亮点（<code>v0.4.4</code> · <code>v0.4.3</code> · <code>v0.4.2</code> · <code>v0.4.1</code> · <code>v0.4.0</code> · <code>v0.3.9</code> · <code>v0.3.8</code> · <code>v0.3.7</code> · <code>v0.3.6</code> · <code>v0.3.5</code>）</b></summary>

### `v0.4.4` — 默认启用单遍 `pf_hi` 预填充与标准 `llama.cpp` GGUF cuBLAS MoE

- 在 `--mode default` 中默认启用单遍 FP16 Tensor Core S4 预填充（`pf_hi`，`KL_mean = 9.87e-3`），同时在严格模式（`exact`/`lossless`/`reproducible`）保留双遍 `HiLo`。
- 将 4 流 LPT `cublasGemmBatchedEx` MoE 预填充扩展至所有标准行主序 GGUF 格式（`Q4_K`..`Q8_0`/`IQ4_XS`/`F16`/`BF16`），并将 `120B` `w_cache` 行上限提升至 `16384`。

### `v0.4.3` — `4× V100-32GB NVLink` `VX_PF_TPEP_CUBLAS=1` 预填充热修复

- 修复 TP+EP 预填充、Mistral 5 与 `DFlash2Engine` 中的 `cublasSetStream_v2` 工作区重置问题。
- 为 NVLink GPU 屏障新增屏障前 `pf_tpep_cublas_prewarm()`、屏障中 `no_alloc` 护栏以及主机映射快速中止 `abort_flag`。
- 新增 `x_hi_ext`/`can_hc_f16_io` 数据损坏防护，以及面向不同模型的 64K cuBLAS 显存余量预算控制。

### `v0.4.2` — 100% 无损服务默认值、工具/思考解析加固与故障隔离

- 将 `vx serve --mode default` 切换为 100% 无损投机接受（`relax_r=0.0, relax_r_prose=0.0`；如需宽松模式请显式启用 `--mode fast` 或 `--relax`）。
- 在 Qwen4 与 Mistral 5 的 `--mode lossless`/`--mode exact` 模式下强制启用 FP32 KV。
- 统一思考/推理状态同步，加入工具块 `<think>` 防护与多 Token 投机预算裁剪。
- 隔离单请求可恢复故障，并修复 `KvTier::Ram` 溢出、WDDM NVML 限幅以及 CUDA 13.x `fitq.h` 兼容性问题。

### `v0.4.1` — 社区补丁版本（`#49/#50/#52/#54/#55/#57/#61/#62`）

- 修复 `auto-ko-only` 下的 Qwen 推理强度引导词及 `<think>` 控制标签问题（`#50`），并加入 `4096` All-VRAM PP V-regime 预填充分块优化（`+20–53%`，`#52`）。
- 实现多数派 NUMA 共享主机信箱与 `HostL3Reducer` 局部性优化（`#54`）以及 `PfHyperI8sBlk128` 传输格式（`#55`）。
- 支持多卡 `vx-prefill --logits-out`/`--kl-ref`（`#57`）、公开 `--mode exact` 认证标准（`#61`），并上线按版本索引的 [社区基准测试](docs/COMMUNITY_BENCHMARKS.md)（`#49`、`#62`）。

### `v0.4.0` — 原生 Volta `Mistral 5`（`NemoChonk-Nano-95B-A7B-Preview`）与非对称混合并行 `TP(N)+EP(N+K)`

- **专用 6-TU 模块化 `src/mistral5/` 引擎**：
  - `40L` 混合架构（`32× GDP + 8× Sparse MQA/DSA`、`3` 流 Wide Residual、`512E` Latent MoE on `VTQ 1.0`）。
  - `R_BLK=8` 低寄存器占用 GEMV/LM-head、零栈占用 `HMMA.884` VTQ/DSA/GDP 预填充、**Tekken v15（`tekken-num3`）**，以及 `[THINK]` / 并行 `[TOOL_CALLS]` 服务支持。
- **多槽位（`wb=1..4`）单图 GPU 融合 `MtpChain + Verify`**：
  - 锁页主机内存映射 `token_embd`（`0 B` 显存占用）、合并式 `MtpWarmupVerIdx` CUDA Graph 预热，以及批量 24 B `LL8` argmax 桥接。
  - 新增 `DFlash2` `SlotSnapshot` 与 `/v1/status`（`engine_detail`）。
- **通用非对称 `TP(N)-NVLink + EP(N+K)-Asym` + `LL128_BF16`**：
  - 将全部 40 层 Mixer+Dense 保留在纯 `N× NVLink` 互联组内（`4× NVLink` 上采用 `LL128_BF16`）。
  - 通过 Direct-PUSH 环与 2-slice 异步 P2P 预填充在 `K` 张 PCIe GPU 上并行运行路由 MoE。
  - `6× V100` `4+2` `5.1bpw` 预填充：**`5,200.1 / 4,794.9 / 4,567.1 tok/s`**（相比 `TP-EP-6` 提升 `1.97×`），每卡额外释放 `+2.34 GB` KV 显存余量。
  - `6× V100` `4+2` `5.1bpw` 解码：无损 **`267.79 tok/s`**，`C=4` 自适应宽松模式 **`449.78 tok/s`**。
- **真正的 `S3` CPU+GPU 混合卸载**：
  - `60` 线程 NUMA 交错 AVX2+FMA `int8` VTQ CPU MoE（`T=5..32` 多单元分块），与 GPU 显存命中计算完全重叠。
  - 异步 LFU/LRU 动态缓存 + 常驻显存的 MTP CUDA Graph。
  - `1× PCIe`：无损 **`101.85 tok/s`**（提升 `11.6×`↑），`4K` 预填充 **`1,639.4 tok/s`**；`2× PCIe`：无损 **`163.86 tok/s`**（提升 `7.4×`↑）。
  - 通过 `gpu-kcheck`（`bit_diffs=0`）及 `C=4` `--check-invariance`（`0` 处不一致）验证。

### `v0.3.9` — Wave 1–4 回溯移植、自适应宽松接受、7 模式 KV、HiCache 与运行时 LoRA

- **自适应可变宽松接受（`VX_ADAPTIVE_RELAX=1`）**：
  - 消除高接受率场景下的静态宽松开销（`4× V100` `EN Struct` **`732.1 tok/s`**，`KO Struct` **`765.6 tok/s`**，`EN Prose` `0` 次误回退）。
  - `2× V100 120B` `EN Prose`：**`131.6 tok/s (+13.1%)`**。
- **无损语法前跳（`VX_GRAMMAR_JUMP=1`）与 Suffix 2.0**：
  - `4× V100` 无损 `EN Guided JSON` **`467.7 tok/s (+21.9%)`**，`KO Guided` **`487.2 tok/s (+19.4%)`**。
  - 支持带 `--no-reuse` 隐私隔离的 `SharedSuffixPool`（`KO Struct` **`744.4 tok/s`**）。
- **低显存瘦身优化、7 模式 KV 与 HiCache**：
  - `DFlash2` Volta `m8n8k4` Q4（`1× V100` 显存驻留专家数 `+11.1%`，未命中率 `-25.6%`）与 Volta `m8n8k4` 融合 `lm_head+argmax`。
  - 支持 `Q4`+1-bit QJL / `K16V8` / `K8V4` + `KvTier::Ram` 以及 HiCache L2 RAM + L3 NVMe（`.vxp`）。
- **API、采样器与编译速度**：
  - 支持 Anthropic `/v1/messages`、在线 `/v1/models/swap`、运行时 GGUF LoRA（`/v1/lora`）、`--ko-en-penalty`、Top-N-Sigma / XTC 以及 12-TU No-RDC 编译提速。

### `v0.3.8` — 全拓扑 Volta 预填充 Wave 1–3（纯出厂频率最高提升 `+61.6%`）

- **Volta 预填充内核**：`128×128` XOR 交错排布 `HMMA.884` QSA 索引器、两阶段零溢出 WY GDN，以及 2D 无除法 `Q8_0` 反量化 + `EPI_SILU_DIV4`。
- **MoE 与暂存优化**：4 流 LPT 并发 `cuBLAS` MoE + 乒乓双缓冲 MoE、持久化 `TpEpHostStaging`，以及默认开启的 `VX_PF_LASTDEAD=1`（严格模式下关闭）。
- **标准纯出厂频率收益（18/18 项全部提升，`next token` `100%` 完全一致）**：
  - `Qwen4-35B` `4× NVLink2`：`pf_hi` 达 **`14,531 / 13,756 / 13,525 tok/s`**（`--mode fast` 达 **`15,082 / 15,986 tok/s`**）。
  - `2× PCIe` 在 `4K` 下提升 **`+61.6%`**；`120B` 在 `--mode fast` 下达 **`7,818 / 7,639 tok/s`**。

### `v0.3.7` / `v0.3.6` / `v0.3.5` — 语言配置文件、精度预设与 VTQ Direct-HMMA 屋顶线优化

- **`v0.3.7`**：
  - 新增可选 `--lang-profile ko`（`auto-ko-only` / `force-ko-only`）。
  - 面向英文专精 `DFlash2-B16` 的纯出厂频率 A/B 基准测试（`Qwen4-35B` EN Code **`806.46 tok/s`**；`120B` `4+1` **`570.29 tok/s`**）。
- **`v0.3.6`**：
  - 统一 `--mode lossless` / `--mode fast` 与细粒度调控参数（`--route-tau`、`--pf-far-topk`、`--dry-multiplier`）。
  - 新增全局 `--lang-profile ko-en|en|latin` 与纯英文 64K 草稿词表（英文覆盖率 `99.86%`，OOV 降低 `14.4×`）。
- **`v0.3.5`**：
  - 实现 Volta `HMMA.884` 因果 FlashAttention-2、零溢出 4 路融合 `Gate+Up+SiLU` Direct-`VTQ` MoE 预填充，以及 SMEM 分级 128B VTQ 反量化内核（`631 GB/s`）。
  - 新增序列并行 `TP-EP` 预填充、`chain7`/`chain6` VR MTP（`1× 16GB` `120B` `E[τ]` `3.98 → 7.97`）以及 GPU/AVX2 `int64` 语法位掩码。

</details>

---

## 标准纯出厂默认频率基准测试

以下全部结果均在 `sparkDash`（EN）+ `sparkDash-KO` 套件上以 **100% 出厂默认频率直接实测**：

- **出厂默认条件**：`877.5 MHz` HBM2、`<= 1,530 MHz` SM、`300 W` SXM2 / `250 W` PCIe TDP、`ECC DBE = 0`、剔除预热后 3 次取最优（Best-of-3）、无任何环境变量覆盖。
- **模式说明**：
  - 自 `v0.4.2` 起，`vx serve` 与 `vx bench` 默认采用 **100% 无损**投机接受（`relax_r=0.0`）。
  - 下表中历史 `Fast T=0.0` / `Relaxed T=0.0` 列对应 `v0.4.2` 之前的自适应宽松配置（`--relax 0.30 --relax-prose 0.10`）。
- **纯预填充**：
  - 通过 `vx-prefill` 启用 `pf_hi` 与 TTFT 分离测量（自 `v0.4.4` 起默认开启；历史 `v0.3.8` 数据通过 `--opt-in pf_hi` 测得）。
  - 在 `--mode fast` 下，`4× NVLink 2.0` 可达 **`14,517.8 / 15,082.1 / 15,985.7 tok/s`**（`Qwen4-35B`）与 **`6,764.3 / 7,817.8 / 7,639.3 tok/s`**（`120B`）。
- **完整数据表**：10 领域详细结果、`v0.3.9` A/B 增益及 `KL` 95% 置信区间详见 **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**。

### 1. 六大标准 `qwen4exp` 拓扑（`Qwen4-35B` 与 `Qwen3.8-Flash-Next 120B`）

| 模型（`VTQ 1.0`） | V100 拓扑（出厂默认） | 并行策略与草稿模型 | **无损 `T=0.0`**（`Peak` · `Code` · `E[τ]`） | **无损 `T=0.7`**（`Peak` · `Code`） | **Fast `T=0.0`**（`Peak` · `Code`） | **纯预填充 `4K / 16K / 32K`**（`tok/s`） |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **`Qwen4-35B`**（`5.1bpw`） | **`1× V100-16GB`**（PCIe + RAM） | Single `VR` + AVX2 `i8`, `DFlash2` | **`391.55`** (`291.82`, `7.97`) | **`351.90`** (`229.02`) | **`387.74`** (`288.04`) | **`4,246.9` / `4,720.6` / `4,450.8`** |
| **`Qwen4-35B`**（`5.1bpw`） | **`2× V100-16GB`**（纯 PCIe） | `TP-EP-2` (`host`, `0` miss, `DFlash2`) | **`530.83`** (`529.51`, `9.11`) | **`470.52`** (`389.19`) | **`531.59`** (`531.14`) | **`5,622.7` / `5,574.7` / `5,564.3`** |
| **`Qwen4-35B`**（`5.1bpw`） | **`4× V100-16GB`**（NVLink 2.0） | `TP-EP-4` (`0` miss, `DFlash2`) | **`742.02`** (`742.02`, `9.33`) | **`662.74`** (`607.96`) | **`787.69`** (`787.69`) | **`14,530.9` / `13,755.8` / `13,525.0`** |
| **`Flash-Next 120B`**（`3.4bpw`） | **`1× V100-16GB`**（PCIe + RAM） | Single `VR` + AVX2 `i8`, `mtp.vxd` | **`178.02`** (`115.50`, `7.97`) | **`168.15`** (`103.15`) | **`179.38`** (`112.78`) | **`1,147.9` / `1,914.8` / `1,876.5`** |
| **`Flash-Next 120B`**（`3.4bpw`） | **`2× V100-16GB`**（纯 PCIe） | `PP-2` (`host` + AVX2 `i8`, `mtp.vxd`) | **`271.43`** (`179.42`, `7.15`) | **`248.68`** (`188.55`) | **`257.35`** (`183.73`) | **`1,503.0` / `2,541.3` / `2,755.2`** |
| **`Flash-Next 120B`**（`3.4bpw`） | **`4× V100-16GB`**（NVLink 2.0） | `TP-EP-4` (`0` miss, `mtp.vxd`) | **`405.07`** (`344.93`, `7.50`) | **`382.58`** (`346.52`) | **`403.31`** (`377.70`) | **`6,702.4` / `6,533.6` / `6,178.0`** |

> **为什么 `120B` 选择 `VTQ-3.4bpw`？**
>
> 其核心体积为 `55.05 GB`（有效 `3.50` bpw），是能够在 `4× 16 GB`（`64 GB`）V100 平台上实现 `100%` All-VRAM 全驻留的最高精度 `VTQ 1.0` 档位。
>
> 这既能保证 `0` 次专家未命中，又能保留充裕的 `f16` KV 缓存空间。

### 2. Mistral 5（`NemoChonk-Nano-95B-A7B-Preview`，`mistral5` + `mistral5_mtp`）纯出厂频率汇总

在出厂默认频率 `V100-SXM2-16GB`（`300 W` TDP、`877.5 MHz` HBM2、`ECC DBE = 0`，`sparkDash` / `sparkDash-KO` 6 个非 JSON 领域；完整表格见 **[docs/BENCHMARKS.md](docs/BENCHMARKS.md#25-mistral-5-nemochonk-nano-95b-a7b-preview-verified-pure-stock-volta-sm_70-benchmarks)**）上直接实测：

| 拓扑（`VTQ 1.0`） | 显存驻留与并行策略 | **RAW `T=0.0`** | **无损 MTP `T=0.0`**（`Peak` · `Code` · `E[τ]`） | **无损 MTP `T=0.7`**（`Peak` · `Code`） | **宽松 `T=0.0`**（`Peak` · `Code`） | **纯预填充 `4K / 16K / 32K`**（`tok/s`） |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`1× V100-16GB`**（`4.2bpw`） | `S3`（`21.1–23.2%` VRAM + AVX2 `i8` + MTP Graph） | `74.81` | **`101.85`** (`78.15`, `2.91`) | **`98.12`** (`66.77`) | **`117.27`** (`90.29`) | **`1,639.4` / `1,542.2` / `1,449.9`** |
| **`2× V100-16GB`**（`4.2bpw`, PCIe） | `TP-EP-2` `S3`（`52.4–55.8%` VRAM + `LL8_BF16`） | `105.93` | **`163.86`** (`144.57`, `2.97`) | **`134.64`** (`119.96`) | **`164.23`** (`155.65`) | **`2,181.7` / `1,969.3` / `1,847.2`** |
| **`4× V100-16GB`**（`4.2bpw`, NVL2） | `TP-EP-4`（`100%` VRAM, `LL128_BF16`） | `161.67` | **`417.94`** (`KO Code 259.91` · `EN 237.37`, `5.88`) | **`382.25`** (`238.52`) | **`305.79`** (`278.74`) | **`6,464.4` / `6,425.0` / `6,303.1`** *（c4096：`7,313.7` / `6,615.8` / `6,837.0`）* |
| **`5× 混合`**（`5.1bpw`, `1+4`） | `TP4-NVL + EP5-Asym`（`100%` VRAM, `112E` aux） | `152.99` | **`260.94`** (`256.39`, `2.98`) | **`223.02`** (`211.83`) | **`312.96`** (`282.91`) | **`5,031.1` / `4,679.3` / `4,464.4`** |
| **`6× 混合`**（`5.1bpw`, `2+4`） | `TP4-NVL + EP6-Asym`（`100%` VRAM, `192E` aux） | `144.36` | **`267.79`** (`247.55`, `3.04`) | **`216.04`** (`188.34`) | **`302.80`** (`281.01`) | **`5,200.1` / `4,794.9` / `4,567.1`** |
| **`6× 混合`**（`4.2bpw`, `2+4`） | `TP4-NVL + EP6-Asym`（`100%` VRAM, `192E` aux） | — | **`428.74`** (`KO Code 264.31` · `EN 256.44`, `5.84`) | **`378.70`** (`245.38`) | **`301.44`** (`278.97`) | **`5,850.7` / `5,505.6` / `5,315.9`** *（c4096：`5,950.9` / `5,653.9` / `5,331.0`）* |

### 3. 前沿双机 `9× Tesla V100` 纯出厂频率汇总（`Mistral 5 Flash 422B` 与 `DeepSeek-V4.1-Flash`）

在 100% 纯出厂默认频率（主节点 `6× V100-SXM2-16GB` + 远程节点 `2× 16 GB + 1× 32 GB`，经由 `40GbE/RoCEv2 RDMA` 互联，`ECC DBE = 0`，去除预热 Best-of-3，严格无损 `--no-relax --no-think --no-reuse`；完整 10 领域表格见 **[docs/BENCHMARKS.md](docs/BENCHMARKS.md#26-deepseek-v41-flash-1214-multi-tier-vtq-opt265-active-3156-bpw-verified-pure-stock-volta-sm_70-benchmarks)**）上直接实测：

| 前沿模型 | 拓扑与显存驻留 | **无损 `T=0.0`**（`10 领域均速` · `峰值`） | **无损 `T=0.7`**（`均速` · `峰值`） | **纯预填充 `4K / 16K / 32K`**（`tok/s`） |
| :--- | :--- | ---: | ---: | ---: |
| **`NemoChonk-Flash-422B`**（`VTQ_NM` + `NM_QP`） | `9× V100`（`4+2+3R` RoCEv2 RDMA，**`100%` All-VRAM**） | **`147.69`**（`220.39` EN Struct · `196.71` KO Guided） | **`138.29`**（`10` 领域 · `213.22`） | **`2,615.5` / `2,590.1` / `2,525.3`** |
| **`NemoChonk-Flash-422B`**（`VTQ_NM` + `NM_QP`） | `9× V100`（`双节点 RoCEv2 PP + MTP`，**`100%` All-VRAM**） | **`88.79`**（`137.90` EN Struct · `114.92` KO Guided；`C=8`：`214.09` overlap-dec） | **`88.45`**（`10` 领域 · `136.03`） | **`2,627.1` / `3,252.0` / `3,315.8`** *（Local-Head：`2,872.1` / `3,768.9` / `3,892.7`）* |
| **`DeepSeek-V4.1-Flash`**（`VTQ-Opt265`） | `9× V100`（`4+2+3R` RoCEv2 RemoteAux，`72.4%` VRAM） | **`143.83`**（`173.41` EN Code · `170.35` EN Struct） | **`140.41`**（`10` 领域 · `168.95`） | **`1,021.9` / `1,360.0` / `1,415.7`** |
| **`DeepSeek-V4.1-Flash`**（`VTQ-Opt265`） | `9× V100`（`双节点 RoCEv2 PP`，**`100%` All-VRAM**） | **`123.83`**（`143.61` KO JSON · `138.73` EN Code） | **`105.41`**（`7` 领域 · `122.99`） | **`2,204.8` / `3,465.7` / `3,894.7`** |

<details>
<summary><b>支持的特殊及异构 Volta 拓扑（<code>32GB</code>、混搭显存、<code>3×</code>、<code>5×/6×</code>、<code>VRS</code> SSD）</b></summary>

- **单卡大显存 / 紧凑型**：`1× V100-32GB`（`100%` All-VRAM 运行 `Qwen4 VTQ-4.5/5.1bpw`，最高支持 `128K` 上下文）与 `Titan V 12GB`（`VR` 卸载或 `VTQ-2.2bpw`）。
- **非对称混搭显存 PCIe**：`16 + 32 GB`（`48 GB` `PP-2`）与 `16 + 16 + 32 GB`（`64 GB` All-VRAM `PP-3`，运行 `120B 3.4bpw` 实现 `0` 未命中）。
- **奇数卡（`3×`）与跨 NUMA（`SYS`）**：`3× V100` 纯 `EP-3`（`--parallel tp_ep`）、`2+1`（`TP-EP-2` + 独立 `DFlash2-B16`）以及 `4×` 跨 NUMA PCIe。
- **`5×` / `6×` 混合与多副本**：`1+4 NVLink 混合`（含面向 `80 GB` 显存运行 `82.7 GB` `5.1bpw` 的 `Prefix-S3`）、`4+1` / `4+2` 双草稿前瞻，以及多副本（`--stages "0,1;2,3"`）。
- **三级 `VRAM + RAM + NVMe SSD`（`VRS`）**：主机内存受限时，通过 `O_DIRECT` + `io_uring` 异步直连 SSD 流式加载（`vx-tier`）运行 `Q8_0` / `BF16`（`251 GB`）。
- **社区配置档**：按版本索引汇总于 **[docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md)**（可直接复制的启动参数见 **[docs/OPTIMAL_SETUP_GUIDE.md](docs/OPTIMAL_SETUP_GUIDE.md)** 与 **[profiles/volta/README.md](profiles/volta/README.md)**）。

</details>

---

## 最佳配置速查表 (`sm_70` V100)

根据你的 V100 硬件平台合理匹配编解码格式（`VTQ` vs `FITQ`）、并行策略与草稿模型，可带来 **`1.3×–2.3×`** 的性能提升：

| V100 硬件配置 | `Qwen4-35B` 最佳选择 | `Flash-Next 120B` 最佳选择 | 核心拓扑原则 |
| :--- | :--- | :--- | :--- |
| **`1× V100-16GB`** | `qwen4-vtq-5.1bpw` / `qwen4-4.2bpw` *（或 `vtq-2.2bpw` 0 未命中）* | `flash-vtq-3.4bpw`（`>= 96 GB` RAM） | `AVX2 int8` CPU 通道与 PCIe 并行执行；`4.2/2.2bpw` 可显著提高显存命中率。 |
| **`1× V100-32GB`** | **`qwen4-vtq-4.5bpw`**（`128K` KV）或 **`5.1bpw`** | `flash-vtq-3.4bpw`（`VR` 卸载） | `100%` All-VRAM `VTQ` Direct-`HMMA.884` + 同卡常驻 `DFlash2-B16`。 |
| **`2× V100-16GB`** *（PCIe 或 NVL2）* | **`qwen4-vtq-5.1bpw`**（`--stages 0,1 --parallel tp_ep`） | `flash-vtq-3.4bpw`（`PP-2`） | **即便在纯 PCIe 下**，运行 Qwen4 时 `TP-EP-2 + DFlash2-B16` 也远快于 `PP-2`！ |
| **`4× V100-16GB`** *（64 GB NVL2）* | **`qwen4-vtq-5.1bpw`**（`C=1`: `TP-4`；`C=8+`: `0,1;2,3`） | **`flash-vtq-3.4bpw`**（`0` 未命中，`TP-4`） | 务必留在 `100%` 显存悬崖之内（`3.4bpw` `0` 未命中比 `3.7bpw` `98%`-VRAM 快 `+35%`）。 |
| **`6× V100-16GB`** *（96 GB NVL2）* | **`qwen4-vtq-5.1bpw`**：**`4+2`**（[1,002 tok/s](docs/SHOWCASE_QWEN4_1000TOK_V100.md)） | **`flash-vtq-5.1bpw`**（`100%` All-VRAM） | `4× TP-EP-4`（`0,1,2,3`）+ `2×` 双 `DFlash2-B16`（`VX_DFLASH2_DEVICE=4`、`DEVICE2=5`）。 |

- 可直接复制的启动模板（`1×..6×`）、NUMA 核心绑定规则与 `volta-doctor` 时钟核查清单：**[docs/OPTIMAL_SETUP_GUIDE.md](docs/OPTIMAL_SETUP_GUIDE.md)**

---

## 文档导航

| 文档 | 内容简介 |
| :--- | :--- |
| **[docs/SHOWCASE_QWEN4_1000TOK_V100.md](docs/SHOWCASE_QWEN4_1000TOK_V100.md)** | `6× V100`（`4+2`）`1,002.26 tok/s` 解码与 `10,148.6 tok/s` `4K` 预填充实测展示 + 出厂默认基线与复现配方 |
| **[docs/OPTIMAL_SETUP_GUIDE.md](docs/OPTIMAL_SETUP_GUIDE.md)** | 实战 `1×–6×` PCIe/NVLink 部署矩阵、`VTQ` vs `FITQ` 选型、采样方案与系统调优 |
| **[docs/QUALITY_GUIDE.md](docs/QUALITY_GUIDE.md)** | 消除外语混入与生造词指南（`--lang-guard`、`min_p`/`top_k`/`dry_multiplier`、BPW 档位） |
| **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** | 完整 6 拓扑 10 领域与 `4K/16K/32K` 预填充表、Mistral 5 实测表、`KL` 95% 置信区间及复现验证门禁 |
| **[docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md)** | 按版本整理的社区硬件实测档案（`V100-32GB`、`Titan V`、双路 NUMA）及提交指南 |
| **[benchmarks/prompts/README.md](benchmarks/prompts/README.md)** | 仓库内置 `.tok` / `.json` 基准提示词套件、`SHA256SUMS.txt` 与 `gen_long_ctx.py` |
| **[docs/MODELS.md](docs/MODELS.md)** | 完整 Qwen4、Flash-Next 与 Mistral 5 模型/草稿目录、三级内存模式及 `vx fetch-mtp` |
| **[docs/PRECISION_MODES.md](docs/PRECISION_MODES.md)** | `--mode default\|reproducible\|exact\|lossless\|fast`、严格与宽松规则及 `sm_70` KL 精度披露 |
| **[docs/CLI_AND_ENV.md](docs/CLI_AND_ENV.md)** | 详细编译指南、CLI 参考手册、HTTP 本地回环安全说明及全部 148 个公开 `VX_*` 环境变量 |
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | 内部引擎架构、三级动态缓存（Moving Market）、Volta `sm_70` 内核与代码库路线图 |
| **[CHANGELOG.md](CHANGELOG.md)** · **[SECURITY.md](SECURITY.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** | 版本变更记录（`v0.4.5`）、安全策略与贡献指南 |

---

## 许可证

- **引擎本体**：MIT —— 详见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- **配套 Hugging Face 模型** *（各仓库均随附其上游 `LICENSE`）*：
  - **Qwen4-35B-A3B** 衍生模型：**Apache-2.0**。
  - **Qwen3.8-Flash-Next** 衍生模型：**Qwen Community License 1.0**。
