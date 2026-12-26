# CUDAXceed v1.0.0 发布说明 — 全生态收敛与物理屋顶线 GA

<p align="center">
  <a href="RELEASE_NOTES_v1.0.0.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.0.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.0.0.ja.md">日本語</a>
</p>

**CUDAXceed v1.0.0** 是正式版（GA）收敛里程碑，将全部 **5 代原生特化 NVIDIA GPU 架构**（**Volta `sm_70`**、**Turing `sm_75`**、**Ampere `sm_80/86`**、**Ada Lovelace `sm_89`**、**Blackwell `sm_100a/120a/121a`**）与 **Pascal `sm_61`** 便携兼容、全部**前沿 MoE/混合架构与通用 Dense/VLM** 模型家族以及全部 **10 个中心辐射衍生仓库**统一收口到单一 MIT 许可的 C++20/CUDA 单一真相源（SSOT）。

---

## 1. 核心发布亮点

- **全 5 代原生特化架构 + Pascal 便携兼容**：
  - **Volta（`sm_70`）**：原生 `HMMA.884`（`m8n8k4`）+ `VTQ 1.0`、TP=2/TP=4 极限集合通信、`Hy4.1-flash`（`6× V100`）、`DeepSeek-V4.1`、`NemoChonk-Flash-422B` 与零溢出 `sm_70` Tensor Core 预填充。
  - **Turing（`sm_75` — 全新专属内核包与分支）**：基于 `IMMA.8832` 的原生 **TuringQ（`TQ4`）** 位切片 `W4A8`/`W4A4`（`cos >= 0.999978`，`0 B` 溢出，Quadro RTX 6000 GEMM 达 `190.3 T` / 端到端 `156.5 T`）、`IMMA.8816`、`HMMA.1688`、严格遵守 `<= 64 KiB` 共享内存上限，并新增 **`TuringXceed`**（`vx`）与轻量 **`TuringXceed-Dense`**（`txd`）分支。
  - **Ampere（`sm_80` / `sm_86`）**：原生 `FITQ 1.0` 与 `FITQ-128` `IMMA` + INT4 TC 预填充（`m16n8k64`）、`82-SM` Split-K、`Lamport` NVLink AR+RMSNorm、`100%` CUDA Graph 解码、Windows 11 WDDM 显存提交保护及双 NUMA CPU AVX2 混合卸载。
  - **Ada Lovelace（`sm_89`）**：遥测驱动的 **`Ada-Dual-8`**（`AdaPair-S8` Direct-IMMA + 零暂存融合与 L2 常驻 `FP8 E4M3/128` QMMA + 自适应 L2 持久化，零型号硬编码）。
  - **Blackwell（`sm_100a` / `sm_120a` / `sm_121a`）**：第 5 代块缩放 `NVFP4`/`MXFP4`（`m16n8k64.kind::mxf4nvf4`）与 `MXFP8`（`mxf8f6f4`）、ARM64 DGX Spark（`sm_121a`）UMA 支持、PCIe 5.0 锁页 RAM+VRAM 零 Swap 多卡卸载。
- **新整合与屋顶线收敛模型家族**：
  - **`Hy4.1-flash`（`220B` 混合 Gated-MLA DSA+SWA + LatentMoE + 零显存 RAM Engram + `DFly2.1`）**：全 5 代架构（`Volta`、`Turing`、`Ampere`、`Ada`、`Blackwell`）原生特化。
  - **`NemoChonk-Nano-95B` 与 `NemoChonk-Flash-422B-Pruned`（`mistral5`）**：双引擎 `FITQ 1.0` + `VTQ-mixed` + Blackwell `MXFP4` + 原生 `MTP`，支持变长 `ffn_exp_ff` 与零 Swap 多卡卸载。
  - **`DeepSeek-V4.1-Flash-1214`（`ds41`）**：CED MoE + `Engram-FP8` + 无损 `DSpark` 投机解码、`<｜DSML｜calls>` 工具解析器、零转换直读 SafeTensors / VTQ GGUF / `.vxds`。
  - **`Qwen4-35B-A3B` 与 `Qwen3.8-Flash-Next 125.7B`（`qwen4exp`）**、**`Gemma 4 26B-A4B` MoE（`gemma4`）**，以及**通用 Dense/VLM**（`Muse-Glimmer-1.5-30B`、`Gemma 4 12B/31B`、`Llama-3.3-70B`、`Qwen3-32B`、`Phi-3/4`、`EXAONE`、`Mistral`、`Command-R`）。
- **专用量化编解码器与 `FITQ 2.0` 路线图**：
  - `v1.0.0` 内置经实测验证的原生编解码器：**`VTQ 1.0`**、**`TuringQ TQ4`**、**`FITQ 1.0`**、**`FITQ-128`**、**`NVFP4`**、**`MXFP4`**、**`MXFP8`**、**`NL3`/`NL4`** 以及 30+ 种标准 GGUF 格式。
  - > [!NOTE]
    > **即将发布的 `v1.1` 路线图**：专用 **`FITQ 2.0`** 量化格式支持计划在即将推出的 **`v1.1`** 补丁/次版本中统一加入 `CUDAXceed` 与全部 10 个架构分支。

---

## 2. 物理屋顶线实测基准亮点

完整 12 平台（13 份主汇总配置）详表、精确条件与 `E[τ]` 实测见：**[docs/BENCHMARKS.zh-CN.md](BENCHMARKS.zh-CN.md)**。

全部测试均采用标准化 TensorFold `sparkDash`（EN）+ `sparkDash-KO`（KO）、TTFT 分离 `vx-prefill`、去预热 Best-of-3（`--reps 4`）以及严格无损校验（`--no-relax`）。

| 硬件平台（`SM`） | 模型与量化 | 纯预填充（`4K / 16K / 32K`，`tok/s`） | 无损 RAW `T=0.0`（`均值 / 峰值 tok/s`） | 无损投机 `T=0.0`（`均值 / 峰值 tok/s`，`E[τ]`） | 多用户服务 / 收敛证明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **6× Tesla V100-SXM2-16GB**（`sm_70`） | **`Hy4.1-flash`（`220B`）** `VTQ 3.1 bpw`（100% HBM2 + RAM Engram） | **`1,741.8 / 1,585.3 / 1,488.6`** *（8K：`1,656.2`）* | **`85.47 / 87.55`** *（C1：`14.88`）* | `DFly2.1`：**`130.46 / 180.91`**（`E[τ]` `3.51 / 5.77`） | 6 轮收敛，`CUPTI dropped=0` |
| **1× Tesla V100-SXM2-16GB / PCIe-32GB**（`sm_70`） | **`Muse-Glimmer-1.5-30B`** `VTQ T3.5`（16G）/ `VTQ T4`（32G） | 32G：**`1,351.4 / 1,265.4 / 1,100.1`** | 16G：**`41.89 / 42.50`** *（较 C1 +65.4%）* | `DFlash2`：16G **`192.72 / 322.72`** · 32G **`180.38 / 339.94`**（`E[τ]` 最大 `15.94`） | 32G `C=16` 总计 **`420.29`** / 纯解码 **`544.76`** |
| **1× / 2× Quadro RTX 6000 24GB**（`sm_75`） | **`Gemma-4-12B`** `VTQ`（1×）· **`NemoChonk-Nano-95B`** `VTQ 3.4 bpw`（2×） | 12B：**`1,623.4 / 1,250.7 / 940.6`** · 95B：**`2,032.8 / 2,007.7 / 1,970.7`** | 12B：**`56.64 / 57.77`** · 95B：**`127.39 / 137.63`** | 12B `DFlash2`：**`218.13 / 358.35`**（`E[τ]` 最大 `11.55`）· 95B `MTP`：**`138.12 / 161.68`**（`E[τ]` 最大 `3.18`） | `TuringQ TQ4` `W4A4` GEMM **`190.3 T`** / 端到端 **`156.5 T`**（`cos >= 0.999978`，溢出 `0 B`） |
| **2× A100-SXM4-80GB NV12**（`sm_80`） | **`NemoChonk-Flash-422B`** `FITQ 1.0 + MTP-MXFP4`（100% HBM2e） | **`4,124.2 / 3,856.9 / 3,845.5`** *（C1：`1,266.1`）* | **`81.27 / 82.98`** *（C1：`42.19`）* | `MTP`：**`176.18 / 254.28`**（`E[τ]` `4.45 / 7.29`） | `C=16` steady **`1,194.81`** / overlap **`1,282.02`**，`CUPTI dropped=0`，溢出 `0 B` |
| **2× A100-SXM4-80GB NV12**（`sm_80`） | **`Hy4.1-flash`（`220B`）** `VTQ 3.1 bpw`（`1×` / `2×`） | 1×：**`2,444.0 / 2,358.4 / 2,298.0`** · 2×：**`3,980.1 / 3,791.1 / 3,636.6`** | 1×：**`75.80 / 76.44`** · 2×：**`94.59 / 95.97`** | `DFly2.1 v2`：1× **`101.05 / 157.11`** · 2× **`137.55 / 217.53`**（`E[τ]` 最大 `6.27`） | 10 轮收敛，100% CUDA Graph，`CUPTI dropped=0` |
| **2× A100-SXM4-80GB NV12**（`sm_80`） | **`DeepSeek-V4.1-Flash`** `VTQ-T3 + Engram-FP8 + DSpark` | **`2,075.6 / 2,582.8 / 2,662.8`** | **`70.75 / 106.22`** *（C1：`35.62`）* | `DSpark`：**`128.02 / 160.84`**（`E[τ]` `5.58 / 6.54`） | C5 收敛（C4→C5 `<0.5%`），`CUPTI dropped=0` |
| **1× RTX 3090 24GB**（`sm_86`） | **`Qwen4-35B-A3B-KO`** `FITQ 4.2 bpw` · **`Gemma-4-26B-A4B`** `UD-Q4_K_M` | G4-26B：**`2,555.9 / 2,026.8 / 1,556.7`** *（较 C1 8.72×/11.74×）* | Q4-35B：**`174.69 / 228.75`** · G4-26B：**`89.83 / 104.36`** | Q4 `DFlash2/DMTP`：**`331.72/508.00`** 与 **`356.09/482.89`** · G4：**`118.97 / 221.54`** | Q4 `C=16` steady **`1,803.87`** / overlap **`1,999.37`** |
| **1× RTX 3060 12GB Win11 WDDM**（`sm_86`） | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Muse-30B`** `FITQ 1.0` 混合 | Q4：**`3,120.3 / 3,415.5 / 3,410.7`** · Muse：**`1,043.1 / 936.4 / 847.0`** | Q4：**`68.66 / 69.86`** · Muse：**`16.31 / 16.48`** *（+55.8%）* | Q4 `DFlash2`：**`140.35 / 203.38`** · Muse `DFlash2`：**`75.69 / 125.91`**（`E[τ]` 最大 `15.94`） | 双 NUMA CPU AVX2 混合卸载 + WDDM 安全 |
| **1× RTX 4090 24GB**（`sm_89`） | **`Qwen4-35B`** `FITQ 4.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Ada-NVFP4` | Q4：**`14,407.3 / 16,522.1 / 17,272.2`** · G12B：**`9,258.1 / 7,825.8 / 6,544.4`** | Q4：**`222.97 / 296.30`** · G12B：**`111.58 / 112.39`** · Muse：**`55.67 / 55.76`** | Q4 `DFlash2`：**`490.15 / 772.35`** · G12B：**`603.87 / 916.40`** · Muse：**`404.29 / 687.88`** | `C=16` Q4 **`2,894.87/3,178.73`** · G12B **`2,916.33/3,087.22`** · Muse **`1,888.63/2,591.13`** |
| **1× RTX 4060 Ti 16GB**（`sm_89`） | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Win16G` | Q4：**`4,786.2 / 5,263.2 / 5,294.9`** · G12B：**`2,615.7 / 2,192.8 / 1,802.8`** | Q4：**`96.92 / 134.98`** · G12B：**`37.26 / 37.43`** · Muse：**`19.53 / 19.54`** | Q4：**`221.31 / 322.25`** · G12B：**`218.97 / 312.34`** · Muse：**`150.38 / 238.36`** | G12B `C=16` 总计 **`987.41`** / 纯解码 **`1,054.13`** |
| **1× RTX 5090 32GB**（`sm_120a`） | **`Qwen4-35B`** `FITQ 4.5 bpw` · **`Gemma-4-31B`** `NVFP4` · **`Llama-3.3-70B`** `Win32G` | Q4：**`20,603.3 / 23,962.8 / 25,670.0`** · G31B：**`8,084.9 / 5,920.4 / 4,248.4`** | Q4：**`282.96 / 369.35`** · G31B：**`76.23 / 76.79`** · 70B：**`47.01`** *（+52.5%）* | Q4 `DFlash2/DMTP`：**`552.28/866.72`** 与 **`590.16/818.73`** · G31B：**`496.00 / 870.27`** | `C=16` Q4 **`3,449.58/3,984.34`** · G31B **`3,849.86/4,133.64`** |
| **1× RTX 5060 Ti 16GB**（`sm_120a`） | **`Qwen4-35B`** `FITQ 2.2 bpw` · **`Gemma-4-12B`** `NVFP4` · **`Muse-30B`** `Win16G` | Q4：**`5,890.7 / 6,542.6 / 6,606.4`** · G12B：**`4,967.3 / 3,746.6 / 2,527.3`** | Q4：**`128.58 / 175.95`** · G12B：**`56.18 / 56.56`** · Muse：**`30.62 / 30.65`** | Q4：**`253.45 / 372.90`** · G12B：**`302.08 / 441.16`** · Muse：**`204.66 / 320.96`** | G12B `C=16` **`2,217.32 / 2,347.56`** · Q4 `C=16` **`1,482.06 / 1,649.53`** |
| **2× RTX 5090 64GB**（`sm_120a`，PCIe 5.0 x8） | **`NemoChonk-Flash-422B`** `MXFP4`（`184.2 GiB` + `MTP-MXFP4`，swap=0） | **`1,427.9 / 2,626.1 / 3,010.0`** *（4K ctx4k：`1,487.8`，较 C1 2.50×）* | C4B-LRU：**`30.52`** Struct / **`29.25`** Code *（较 C1 6.02×）* | `MTP`：**`36.46`** Struct（`8.10×`）/ **`34.24`** Code（`7.54×`）/ **`30.87`** JSON-Guided | `C=16` RAW steady **`76.11`** / overlap **`96.39`**，`CUPTI dropped=0` |

---

## 3. 真实场景可用性与重大收敛变更

- **统一 `vx` 入口与透明 Dense 自动委派**：当参数符合 Dense 白名单时，`vx serve` 与 `vx chat` 自动将 Dense 模型路由至完整 DFlash-2 + 前缀缓存 Dense 路径；独立 `*-Dense` 仓库同时输出 `<alias>`（`vxd`/`txd`/`axd`/`adx`/`bxd`）与 `vx`。
- **全 11 条路由原子化 Router 模式热切换**：统一 `vx serve --models-dir` 在 `/v1/chat/completions`、`/v1/completions`、`/v1/messages`、`/v1/messages/count_tokens`、`/v1/responses`、`/api/chat`、`/api/generate`、`/v1/embeddings` 上全部采用原子 `acquire_api_for_request()`，杜绝锁序反转与陈旧租约竞态。
- **严格无损默认（`--mode default`）与流式超长上下文 HTTP 400**：流式请求超出上下文上限时在提交 SSE 响应头之前即返回 HTTP `400 invalid_request_error`，确保 Claude Code / Cline / Roo Code / Open WebUI 自动上下文压缩正常工作。
- **Anthropic `/v1/messages` 与代理编码全面对齐**：非流式及 SSE `message_start`/`message_delta` 均准确拆分不重叠的 `input_tokens` 与 `cache_read_input_tokens`；要求闭合标签的 DeepSeek-V4.1 `<｜DSML｜calls>` 解析器；`"role": "developer"` 规范化；解耦目标 KV 与 DFlash-2 SWA 回滚 + `--reasoning-replay`（修复 `VoltaXceed-Dense#10` 与 `#9`）；传递 `presence_penalty`/`frequency_penalty`；Windows UTF-8 控制台（`ReadConsoleW`）与 `SetConsoleCtrlHandler`。
- **Fail-Closed 安全加固**：`scripts/fitq_strip_vision.py` 在完整校验后再仅清理旧 manifest 所属的过期分片；`Hy4` / `DS4.1` 转换器拒绝不匹配的专家类型；`Hy4Engine::load` 校验全部 60+ 项逐卡暂存分配；规范化多卡 Lamport FP16 归约保证 6 卡比特级完全一致。

---

## 4. 验证与发布门禁汇总

| 验证门禁 | 实测结果 |
| :--- | :--- |
| **Linux 6 架构 CUDA 12.9 构建（`70;75;80;86;89;120a`，GCC 13.3，`-DVX_WERROR=ON`）** | **247/247 目标**，0 错误，0 警告，**30/30 CTest**，`119,938` 个内核，超过 64 KiB 静态 SMEM 的内核 `0` 个 |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9（`sm_86`）** | **236/236 目标**，0 错误，0 警告，**30/30 CTest** |
| **合成 GPU 内核自检（`vx gpu-kcheck --synthetic` 与 `vx dense kcheck`）** | 物理 Tesla V100（`sm_70`）与 RTX 3060（`sm_86` WDDM）**0 failures** |
| **三通道真实场景 E2E QA（`0 failed`）** | **178/178 通过**：Lane A Mock Linux+Win（`39/39`）、Lane B 物理 V100（`48/48` Gemma 4 31B+视觉+DFlash2 与 `44/44` Qwen4-35B+DFlash2）、Lane C 物理 Win11 RTX 3060 WDDM（`47/47` Muse 30B+DFlash2） |
| **Codex PR 审查门禁 v2.1（`gpt-6.3-astra`）** | 3 轮受控审查（`max`/`high`，`-s read-only`）+ 最终 5 项 P1 闭环（`85c201a`）与逐行自审 → **`P0=0 / P1=0`** |
| **许可证与署名合规** | MIT `LICENSE` + 最新 `THIRD_PARTY_NOTICES.md` + `SPDX-License-Identifier: MIT` + 禁用许可证扫描 **0 命中** |

---

## 5. 10 分支生态大版本升级对照表

全部 10 个衍生仓库均通过 `scripts/export_fork.py --target all` 从 `CUDAXceed v1.0.0` SSOT 确定性同步，并统一升级至主版本 **`v1.0.0`**：

| 仓库 | 范围 | 目标 SM（`CX_ARCH_PACKS`） | 二进制 / 别名 | 旧版本 → 新版本 |
| :--- | :--- | :--- | :--- | :--- |
| **`VoltaXceed`** | MoE + Dense | `sm_70`（`volta;portable`） | `vx`（+ 全套件） | `v0.4.x` → **`v1.0.0`** |
| **`VoltaXceed-Dense`** | 轻量 Dense/VLM | `sm_70`（`volta;portable`） | `vxd` + `vx` | `v0.1.6` → **`v1.0.0`** |
| **`TuringXceed`** *（新增）* | MoE + Dense | `sm_75`（`turing;portable`） | `vx`（+ 全套件） | *（首发）* → **`v1.0.0`** |
| **`TuringXceed-Dense`** *（新增）* | 轻量 Dense/VLM | `sm_75`（`turing;portable`） | `txd` + `vx` | *（首发）* → **`v1.0.0`** |
| **`AmpereXceed`** | MoE + Dense | `sm_80;sm_86`（`ampere;portable`） | `vx`（+ 全套件） | `v0.7.3` → **`v1.0.0`** |
| **`AmpereXceed-Dense`** | 轻量 Dense/VLM | `sm_86;sm_80`（`ampere;portable`） | `axd` + `vx` | `v0.8.2` → **`v1.0.0`** |
| **`AdaXceed`** | MoE + Dense | `sm_89`（`ada;ampere;portable`） | `vx`（+ 全套件） | *（首发）* → **`v1.0.0`** |
| **`AdaXceed-Dense`** | 轻量 Dense/VLM | `sm_89`（`ada;ampere;portable`） | `adx` + `vx` | `v0.1.0` → **`v1.0.0`** |
| **`BlackwellXceed`** | MoE + Dense | `sm_100a/120a/121a`（`blackwell;ampere;portable`） | `vx`（+ 全套件） | *（首发）* → **`v1.0.0`** |
| **`BlackwellXceed-Dense`** | 轻量 Dense/VLM | `sm_120a/121a`（`blackwell;ampere;portable`） | `bxd` + `vx` | `v0.4.0` → **`v1.0.0`** |

---

## 6. 社区贡献者致谢

感谢以下外部贡献者的 Pull Request 与实机测试数据，进一步完善了 `v1.0.0` 全生态质量：

- **`@moamoa-code`**：`AmpereXceed-Dense#3`（面向 `kCodeT6` 的 `kWTiles=4` + `carveout=100` 与高 SM 数 Split-K）以及 `AmpereXceed-Dense#4`（可选比特精确 GPU packed→scaled-plain8 解包）。
- **`@roger-`**：`VoltaXceed-Dense#8`（由 `VXD_DECODE_SPLIT` 门控的 Split-K Flash-Decoding）。
- **`@canyn-8`**：`BlackwellXceed-Dense#4`（RTX 5070 Ti 16 GB Win16G 实测基准与 `docs/rtx5070ti-win16g.md` 复现指南）。
- **`@USSUERNAME`**：`VoltaXceed#63`（稀疏 VTQ MoE 预填充跳过 cuBLAS 优化）以及 `VoltaXceed#58`（Token logprobs）。
