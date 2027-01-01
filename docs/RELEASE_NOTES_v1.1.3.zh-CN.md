# CUDAXceed v1.1.3 发布说明 — Volta · Ampere · Hopper (`sm_70` / `sm_86` / `sm_90a`) 专用量化格式（`VXQ` / `ATXQ` / `TXQ` / `HXQ` / `XQ-KV v2` / `FITQ 2.0 MoE`）物理屋顶线优化

<p align="center">
  <a href="RELEASE_NOTES_v1.1.3.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.3.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.3.ja.md">日本語</a>
</p>

**CUDAXceed v1.1.3** 完成了面向 CUDAXceed 专用量化格式（**`VXQ`**、**`ATXQ`**、**`TXQ`**、**`HXQ WGMMA+TMA`**、**`XQ-KV v2`** 与 **`FITQ 2.0 MoE & Dense`**）的两阶段实机物理屋顶线优化，并在 **`Tesla V100-SXM2-16GB`（`sm_70`）**、**`RTX 3060 12GB`（`sm_86`）** 与 **`H100 80GB HBM3`（`sm_90a`）** 实机上通过 6 架构（`sm_70/75/80/86/89/90a`）`0 B` 本地溢出及全部合成与端到端无损一致性验证（`0 failure(s)`）。

---

## 1. 核心更新

### 1.1 Hopper `sm_90a` 专用量化屋顶线优化（`1× H100 80GB HBM3`，`132 SMs`）

- **4 级 TMA 2D+1D `HXQ WGMMA`（`src/arch/hopper/hxq_wgmma_sm90.cuh`）**：
  - 将 `ncu` 定位的 K 循环内 524 万次串行全局缩放 `LDG`（`stalled_long_scoreboard 70.3%`）全面替换为 4 级 TMA 1D SMEM 缩放管线（消费端 K 循环实现 `0` 次全局 `LDG` 与 `0` 分支），使 Tensor Core 活跃率提升 `5.5×`（`6.75% → 37.22%`，GateUp 峰值约 `680 TOPS`）。
  - 新增 `199 KiB` SMEM 的 4 级 `128×256` 2× A 复用超级内核（`k_hxq_wgmma_s8_128x256_tma_sm90<OutSegT, CONST_B_SCALE>`）、`2:2` `I2F:exact22` 晋升均衡、紧凑 `unroll 1` `OutSeg4` 边界尾声，以及面向 `TXQ` 跳过 K 循环 `b_sc` TMA 与每块 64 次 `FMUL` 的 `CONST_B_SCALE=true` 快速路径。
- **高 SM（`sm_cnt >= 80`）占用率与切换点调优（`src/dense/kern/gpu_fitq_sm86.cuh`）**：
  - 将 `kFitqLmArgmaxMaxChunks` 从 `256` 扩展至 `1024`（多趟 `stage2` 归约），将 Hopper 2-pass WGMMA 切换点提升至 `M >= 128`（`VX_HXQ_HOPPER_MIN_M`），为 `M=1` 增加 8-warp Split-K（`VXQ`/`ATXQ`）与 4× CTA 占用率（`TXQ` `GateUp`），并固化 `M=33..64` L2 驻留 A/B 实测最优默认值（`VX_XQ_M64_TILE`：`VXQ`/`ATXQ` 为 `mode=2`，`TXQ` 为 `mode=0`）。
- **`1× H100 80GB HBM3`（`sm_90a`，`Qwen3-8B`，INT8 KV，`T=0.0`，`lossless=yes`）实测结果**：

| 格式 | 场景 | 基线（Cycle 0） | v1.1.3（最终） | 提升幅度 |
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

### 1.2 `XQ-KV v2` 批处理 Tensor-Core 预填充与确定性多 CTA 均值（`gpu_xq_kv_v2.cuh`、`hybrid_engine.cu`、`tp2_engine.cu`）

- 引入 8-CTA/head × 16-M-stripe 确定性 FP32 `k_xq_kv2_compute_head_means_fast` / `_batch_fast`（同步接入 `hybrid_engine.cu` 与 `tp2_engine.cu`）、Stage-0 多序列因果 Tensor-Core 批处理预填充、CUDA Graph `xq_kv` 长度分桶哈希、Short-KV 低占用保护，以及 `sm_80+` 单次启动批处理解压 + `k_flash_batch_prefill_m16n8k16_d128_sm86` 融合路径（`n_seqs >= 4`、`max_seq_toks < 512`、`D=128`、非滑动窗口），将 `C=64` 的 `7,056` 次内核启动风暴（`31.3 ms`）压缩至 `72` 次（`1.34 ms`，**`23.3×`**）。
- **`XQ-KV v2`（`Qwen3-8B VXQ_T2 + --kv-xq3`，`T=0.0`，`lossless=yes`）实测结果**：
  - **H100（`sm_90a`）**：`C=64` Decode `1,116.3 / 1,223.5 →` **`2,945.9 / 4,955.0 tok/s`（`4.05×` pure_dec）**；`C=16 ~2.5K` Batched PF `wall 6,436.5 / TTFT 362.7 ms →` **`1,579.9 / 79.2 ms`（`4.07× / 4.58×`）**；`C=4 ~5K` Batched PF `wall 3,465.2 / TTFT 751.3 ms →` **`919.1 / 172.1 ms`（`3.77× / 4.37×`）**。
  - **V100（`sm_70`，160W 功耗墙）**：`C=16 ctx=4096` KO `635.27 →` **`774.36 tok/s`（+21.9%，`pure_dec 957.84`）**，EN `746.41 →` **`831.48 tok/s`（+11.4%，`pure_dec 975.19`）**；`C=16 ~2.5K` Batched PF `agg 13.96 / TTFT 4,335 ms →` **`63.24 tok/s`（+353%） / `828.3 ms`（`5.23×`）**；`C=4 ~5.1K` Batched PF `agg 5.87 / TTFT 10,131 ms →` **`28.56 tok/s`（+386%） / `1,821.2 ms`（`5.56×`）**。
  - **RTX 3060（`sm_86`）**：`C=16 ctx=4096` EN `458.17 →` **`628.83 / 750.48 tok/s`（+37.2%）**。

### 1.3 `FITQ 2.0 MoE & Dense` 多架构屋顶线优化（`gpu_fitq2_moe.cu`、`gpu_fitq2.cu`、`ds41`/`qwen4`）

- 新增 `M=1` 2 级寄存器预取双缓冲 + Gate↔Up 乒乓 + Split-K 占用率提升、`sm_75`/`sm_80+` 2 级 `cp.async` XOR-Swizzle IMMA、Volta `sm_70` `HMMA.884` 分组 MoE（`G_MAX=16`）、`32 MiB` L2-Strip 两趟预填充（`M >= 128`）、Hopper `sm_90a` 3-WG `128×256` TMA+WGMMA（`M >= 128`）、`M=4..32` 4-warp Split-K（`k_fitq2_packed_a8_imma_splitk16`）、稀疏 `M=16` MoE 分组门控（`VX_FITQ2_MOE_GRP_MIN_AVG=2`）、紧致 `gu_grid_y`/`dn_grid_y` 上限（消除 `M=256` 时 88–97% 空 CTA）、`ds41`/`qwen4` 成对/三联投影共享 Block-128 A8 量化，以及 `gpu_fitq2.cu` 中的 Turing `sm_75` IMMA 与 Ada `sm_89` Block-128 FP8 预填充。
- **`VX_FITQ2_MOE_BENCH=1` 实测结果（3 款 GPU 全部 `0 failure(s)`）**：
  - **H100（`sm_90a`，`132 SMs`）**：`MoE Qwen4-35B-A3B` `M=16` `0.274 →` **`0.216 ms`（`667.4 GB/s`，+26.9%）**，`M=256` `0.390 →` **`0.325 ms`（`546.5 GB/s`，`39.6 TOPS`，+20.0%）**；`Dense 4096×4096 fq3` `M=1 / 16 / 256` **`0.018 / 0.021 (3.19×) / 0.055 ms (156.2 TOPS, 1.78×)`**；`fq4` **`0.018 / 0.019 (3.05×) / 0.056 ms (153.0 TOPS, 1.77×)`**。
  - **V100（`sm_70`，160W 功耗墙）**：`MoE` `M=1` `0.120 →` **`0.090 ms`（+33.8%）**，`M=16` `1.066 →` **`0.849 ms`（+25.5%）**，`M=256` `2.275 →` **`1.239 ms`（`10.40 TOPS`，+83.7%）**；`Dense fq3` `M=256` `15.5 →` **`20.28 TOPS`（+30.8%）**。
  - **RTX 3060（`sm_86`）**：`MoE` `M=1` `0.293 →` **`0.173–0.198 ms`（+48–69%）**，`M=16` `1.661 →` **`0.932 ms`（+78.4%）**，`M=256` `2.250 →` **`1.432 ms`（+57.1%）**；`Dense fq3` `M=1` `0.142 →` **`0.050 ms`（`2.83×`）**，`M=256` `8.55 →` **`19.93 TOPS`（`2.33×`）**；`fq4` `M=256` `7.89 →` **`19.71 TOPS`（`2.50×`）**。

### 1.4 `XQ v4.0`（`VXQ` / `ATXQ` / `TXQ`）Volta 与 Ampere 改进（`gpu_xq_v22.cuh`、`ada_*.cuh`、`turingq_imma4_sm75.cuh`）

- 引入 `VXQ` 2 级 `cp.async`（`sm_80+`，同步消除 `sm_75` 4 B 溢出）、Volta `sm_70` `ATXQ` `M=2..47` `HMMA.884` 路径、Ada FP8 在 `sm_90a` 的死代码溢出清除（`56 B / 8 B`）及主机端 fail-closed 保护，以及多 GPU 与图捕获安全的 `turingq_device_sm_count()`。
- **`Qwen3-8B`（INT8 KV，`T=0.0`，`lossless=yes`）实测结果**：
  - **RTX 3060（`sm_86`）**：`VXQ_T2` `C=16` `501.78 →` **`721.00 / 869.86 tok/s`（+43.7%）**，`~5K` PF `1,718.7 →` **`2,126.5 tok/s`（+23.7%）**；`ATXQ_T2` `C=16` `689.89 →` **`776.05 / 950.42 tok/s`（+12.5%）**；`TXQ_T2` `M=1` `78.99 →` **`84.57 tok/s`（+7.1%）**。
  - **V100（`sm_70`，160W 功耗墙）**：`ATXQ_T2` `C=16` `579.91 / 660.85 →` **`796.20 / 967.60 tok/s`（+37.3% / +46.4%）**；`VXQ_T2` `C=16` **`843.86 / 1,035.65 tok/s`**。

---

## 2. 构建、溢出、自审与跨平台门禁验证矩阵

| 验证目标 | 硬件 / 工具链 | 验证结果 |
| :--- | :--- | :--- |
| **4 领域逐行自审（Self-Audit）** | 全部 17 个代码改动文件（`+9,287 / -865` 行） | 修复 1 项 P0（`k_hxq_wgmma_fp8_sm90` 未声明步长）、3 项 P1（`axd_kcheck` Test 7e Path 0a 覆盖、`Fitq2ActScratch::ensure_mid_a8` 设备跟踪、Hopper WGMMA 预分配与回退错误传播）及 10 项 P2/P3 加固 |
| **Codex PR 评审门禁（`gpt-6.3-astra`）** | 只读 R1（`max`）→ R2（`high`），`origin/main..d1ae21b` | R1 定位 1 项 P1（`k_hxq_wgmma_s8_sm90` 非 TMA 回退路径的缩放步长未对齐）→ `d1ae21b` 修复（5 种 HXQ `sm_90a` 内核全 `0 B` 溢出）→ R2 **`# READY TO MERGE`（`P0=0 / P1=0`）** |
| **Linux CUDA 12.9（`70;90a`，`-DVX_WERROR=ON`）** | `epyc-server` GCC 13 + CUDA 12.9 | 0 警告 / 0 错误；**`39/39` CTest 100% PASS**（含 `vx-audit-ptxas-spills`、`vx-kernel-stack-ratchet`、`vx-export-fork-selftest`） |
| **6 架构 `ptxas -v` 与 `cuobjdump` 溢出审计** | `sm_70 / 75 / 80 / 86 / 89 / 90a` | `gpu_fitq2_moe.cu` 6/6 架构 **`0 bytes spill`**；Phase 2 全部新内核 **`LOCAL:0`** |
| **实机 GPU 内核一致性（`kcheck`）** | `H100 80GB`（`sm_90a`）、`V100`（`sm_70`）、`RTX 3060`（`sm_86`） | `vx gpu-kcheck --synthetic` + `vx dense kcheck` 三大架构全部 **`0 failure(s)`** |
| **Windows MSVC（`/W4 /WX`，`sm_86`）** | VS 2022 BuildTools + CUDA 12.9 | `vx.exe`、`axd-host-tests.exe` **ALL HOST TESTS PASS（`0 failures`）** |
