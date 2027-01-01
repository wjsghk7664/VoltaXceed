# CUDAXceed v1.1.1 发布说明 — Hopper `sm_90a` Cycle 11b 与 `2× H200` 全显存 Cycle 2、`DeepSeek-V4.1` 真多槽连续批处理、`XQ v4.0` / `XQ-KV v2` 及社区 PR（`#21`、`#24`）

<p align="center">
  <a href="RELEASE_NOTES_v1.1.1.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.1.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.1.1.ja.md">日本語</a>
</p>

**CUDAXceed v1.1.1** 将 Hopper `sm_90a` 架构包推进至 **1× H100 80GB SXM5 Cycle 11b** 与 **2× H200 141GB HBM3e NV18 100% 全显存 Cycle 2** 屋顶线收敛阶段，正式为 `DeepSeek-V4.1-Flash`（`ds41`）推出 **真多槽连续批处理（`M = B` 显存常驻 KV，最高 `16` 槽）**，集成 **`XQ v4.0`** 与 **`XQ-KV v2`**（`#25`、`#26`），合并来自 `@USSUERNAME` 的 **2 个社区 PR**（`#21`、`#24`，附多架构保护），并新增面向 CUDA 12.8/12.9 与 CUDA 13.x 的 `nvcc --list-gpu-code` 自动探测。

---

## 1. 发布亮点

### 1.1 Hopper `sm_90a` Cycle 11b（`1× H100 80GB SXM5`）与 `2× H200 141GB HBM3e` 全显存 Cycle 2

- **原生 `MXFP8` WGMMA（`VX_HOPPER_MXFP8_WGMMA=1`，`0 B` 溢出）**：
  - 将 `GgmlType::MXFP8`（`33 B / 32 元素`）通过精确指数移位 Block-128 E4M3 剥离输入 `128×128` / `128×256` FP8 WGMMA（`TMA 2D + PDL`），在 `1× H100 80GB SXM5` 上实测 **`667.0 TFLOPS`**（`0.32 ms`），在 `2× H200 141GB SXM5` GPU 0 / GPU 1 上实测 **`695.9 / 700.8 TFLOPS`**（`0.31 ms`）（`4096×5120×5120`，`vx gpu-kcheck --synthetic` Test 17 与 `vx dense kcheck` `0 failures`）。
- **1× H100 80GB HBM3 SXM5 Cycle 11b 屋顶线（`CUPTI dropped=0`，`STL=0`）**：
  - **`Muse-Glimmer-1.5-30B-FITQ2-16G-32k`** *（W1，100% HBM3，INT8 KV）*：4K/16K/32K 预填充 **`11,951.1 / 10,899.1 / 9,839.0 tok/s`**（较 C0 达 `7.01× / 6.51× / 6.00×`），`M=1` RAW **`133.58 tok/s`**，`C=16` RAW 总计 **`908.65`** / 纯解码 **`1,036.84`**（较 C0 达 `6.59×`）。
  - **`AX-Muse-Glimmer-1.5-30B-NVFP4`** *（W2，`W4A8-FP8` WGMMA，100% HBM3，INT8 KV）*：4K/16K/32K 预填充 **`12,235.0 / 10,956.6 / 9,896.4 tok/s`**（`6.58× / 6.01× / 5.57×`），`M=1` RAW **`127.74 tok/s`**（`5.81×`），`C=16` RAW 总计 **`1,106.24`** / 纯解码 **`1,248.65`**（较 C5 提升 `+40.2% / +43.4%`）。
  - **`VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw`** *（W3，QSA `br4/br8` ITS 死锁修复 + V2 Q8 GEMV/Q8S HC，`VX_HOPPER_W3_Q8_V2=1`）*：4K/16K/32K 预填充 **`23,262.9 / 20,747.8 / 19,212.5 tok/s`**，无损 `DFlash2-B16` `T=0.0` EN Struct **`826.59 tok/s`**（`E[τ]=9.07`）、EN Code **`690.58`**（`8.94`）、KO Struct **`742.73`**（`8.47`），`T=0.7` EN Code **`667.92`**（`9.81`），`C=16` RAW **`1,260.41`** steady / **`1,328.43`** overlap-dec。
  - **`BX-NemoChonk-Nano-95B-Uncensored-MXFP4`** *（W4，100% HBM3）*：4K/16K/32K 预填充 **`13,189.2 / 13,254.0 / 12,175.6 tok/s`**（`6.68× / 6.75× / 6.31×`），`M=1` RAW **`209.61`**（可选 `VX_HOPPER_M5_MOE_R1=1` 达 `213.30`），无损 `MTP` `T=0.0` EN Struct **`373.41`**（`E[τ]=2.90`），`C=16` RAW **`1,252.93`** steady / **`1,316.92`** overlap-dec。
  - **单卡 H100 大规模 MoE 卸载（`W5` / `W6`）**：`NemoChonk-422B-MXFP4` 32K 预填充 **`2,816.2 tok/s`**、`MTP` Struct **`62.71`**、`C=16` RAW **`152.04`**；`DeepSeek-V4.1-Flash-1214-VTQ-T3`（自动冷专家窃取）无损 `DSpark` KO Struct **`49.08 tok/s`**（`E[τ]=6.35`）、EN Struct **`44.46`**（较 C0 `+18.8%`）。
- **`2× NVIDIA H200 141GB HBM3e SXM5 NV18` 100% 全显存 Cycle 2（`CUPTI dropped=0`）**：
  - **`NemoChonk-Flash-422B-Pruned-MXFP4`** *（W5，`TP+EP-2` NV18，100% HBM3e `179.95 GB`，预反量化 FP16 稠密影子池 `VX_M5_HOPPER_DENSE_F16=1`，免参数 `mistral5` Auto-DP 旁路）*：4K/16K/32K 预填充 **`6,023.7 / 6,235.8 / 6,103.9 tok/s`**（严格 `next=1095/1009/27602`），`M=1` RAW **`115.33`**（`45 ms` TTFT），无损 `MTP` EN Struct **`166.72`**（C1 全 7 项 KO Code **`229.33`**），免参数 `C=16` RAW Struct **`578.54`** steady / **`642.69`** overlap-dec（较 C1 误触发自动 DP `168.75` 达 `3.81×`，较 C1 TP+EP `+34.0% / +32.0%`）。
  - **`VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3`** *（W6，`TP+EP-2` NV18，100% HBM3e `15,360/15,360` 专家，`lamport2=0ULP`，`P4B coop4`，自动 `pf_super=16384`，`PINNED_RAM` Engram-FP8 + `VRAM` DSpark）*：4K/16K/32K 预填充 **`6,241.0 / 7,920.9 / 8,227.0 tok/s`**（较 C1 提升 `+55.5% / +56.3% / +52.3%`，默认 `VX_HOPPER_DS41_MHC_TF32=0`，严格 `next=223/685/4693`），`M=1` RAW **`130.00`**（`38 ms` TTFT），无损 `DSpark` `T=0.0` EN Struct **`320.41`**（`E[τ]=6.35`）、KO Struct **`322.38`**（`6.35`）、KO Code **`305.03`**（`6.51`），`T=0.7` EN Struct **`295.26`**（`6.35`）。

### 1.2 `DeepSeek-V4.1-Flash`（`ds41`）真多槽连续批处理（`M = B` 常驻 KV，最高 `16` 槽）

- **架构与内核（`src/ds41/`、`src/arch/hopper/hopper_ds41_sm90.cu`、`src/serve/ds41_backend.cpp`）**：
  - 将原先串行单槽 KV 交换解码替换为按槽跨步 `[S, ...]` GPU 常驻 CSA2 KV（`win_kv_cache`、`compress_kv`、`index_k`、L2/L8/L14 `r=2` 结转），由 `ds41_select_resident_kv_slots()`（支持 `VXDS_RESIDENT_KV_SLOTS` 手动覆盖，上限 `kDs41MaxSlots = 16`）自动核算容量，使全显存机器常驻全部 `16` 槽而不挤压卸载机器上的 `GpuExpertPool`。
  - 在 1-GPU / PP / `TP+EP-2`（`lamport2=0ULP`） / `TP+EP-4`（`lamport4`）全拓扑实现单遍 `forward_decode_batch(M = B)`，配套按槽批处理 RoPE、window-KV、压缩器、scatter、indexer 与 CSA2 稀疏注意力内核（含 Hopper `sm_90a` `k_hop_ds41_csa2_sparse_attn_d512_sm90`：`108–110 regs`，`0 B` 溢出）。
  - 将 `Ds41Backend` 默认服务槽数提升至 `8`（遵循 `--slots` / `--max-active` 最高 `16`，`vx chat` 仍显式固定 `slots=1`），内置 O(1) 零拷贝 `ensure_slot_resident_locked`、固定 LRU 驱逐回退、`dspark_kv_stale` 保护，以及经 Codex 验证的 0 号槽预填充恢复隔离与 `kv_global_reset_epoch_` 同步机制。
- **真机 GPU 受控 A/B 验证（`VX-DeepSeek-V4.1-Flash-1214-VTQ-T2`，`ctx=4096`，`T=0.0`，`PINNED_RAM` Engram-FP8）**：
  - **`4× Tesla V100-SXM2 16GB`（`sm_70`，PP-4，显存常驻 `37.4%` + CPU AVX2 卸载）**：`C=1` **`30.14 tok/s`**，旧串行 `C=8`（`VXDS_RESIDENT_KV_SLOTS=1`）**`29.09 tok/s`**（`0.97×`），新真 `M = B` 批处理 `C=4` **`61.60 tok/s`**（`2.04×`），`C=8` **`78.45 tok/s`**（**较 `C=1` 达 `2.60×` / 较旧串行 `C=8` 达 `2.70×`**），`C=16`（`kv_slots=16`）**`80.40 tok/s`**（较 `34.94` `C=1` 达 `2.30×`），固定 LRU 驱逐（`8` 槽共享 `4` 常驻槽）**`52.80 tok/s`**（较 `36.60` 达 `1.44×`），`DSpark` `C=1`（`63.66`）→ `C=4` 批处理（`61.38`）→ `C=1`（`63.54`，完全一致恢复）。
  - **`2× Tesla V100-SXM2 16GB` `TP+EP-2`（`lamport2=0ULP`，显存常驻 `13.9%`）**：`C=1` `32.27` → `C=8` 批处理 **`51.01 tok/s`**（`1.58×`，`8/8` 正常输出）。
  - *说明*：`docs/BENCHMARKS.zh-CN.md` 中 `2× H200` Cycle 2 的 `C=8` 数据（`80.14 tok/s`）采自批处理落地前的串行单槽交换路径，`2× H200` 真 `M = B` 批处理复测尚未测量。

### 1.3 `XQ v4.0`、`XQ-KV v2` 与 CUDA 13 兼容性

- **原生 `XQ v4.0` 与 `XQ-KV v2`（`#25`、`#26`）**：集成零屏障 4-warp `dp4a`、单次启动 FA+Rot128、144 组混合 VXQ（`VXQ v2.1` / `ATXQ v2` / `TXQ v1`）、原生 `XQ-KV v2`、`sm_75+` VXQ IMMA 预填充以及 MoE AVX2 INT8 卸载。
- **CUDA 12.8/12.9 与 CUDA 13.x 自动探测（`CMakeLists.txt`）**：在 `enable_language(CUDA)` 前查询 `nvcc --list-gpu-code`，使 CUDA 13.x 干净构建 `sm_75..sm_121a` 而不传入已移除的 `sm_61`/`sm_70` 参数，同时 CUDA 12.8/12.9 继续完整构建含 Volta `sm_70` 在内的全部架构。

---

## 2. 合并的社区 PR

感谢 **`@USSUERNAME`** 为 `CUDAXceed v1.1.1` 贡献的两项 Volta `sm_70` 优化 PR（保留原始提交作者并在全 7 架构上验证 `cc==70` 保护）：

- **`@USSUERNAME`**（**`CUDAXceed#21`**）：Volta `sm_70` FP16 解码（`dp4a` / `HMMA.884`）与批处理服务改进。
- **`@USSUERNAME`**（**`CUDAXceed#24`**）：Volta `sm_70` `Q4_K` / `Q6_K` / `Q8_0` Tensor Core 预填充与解码优化。

---

## 3. 构建、测试与审查验证矩阵

| 验证项目 | 硬件 / 工具链 | 验证结果 |
| :--- | :--- | :--- |
| **Linux CUDA 12.9（`70-real;90a-real`，`-DVX_WERROR=ON`）** | `epyc-server` GCC 13 + CUDA 12.9 | **`257/257` 目标**，0 警告/错误，**`39/39` CTest 100% PASS**，`vx-export-fork-selftest` **`12/12` PASS** |
| **Windows MSVC 19.44（`/W4 /WX`）+ CUDA 12.9** | Windows x64（`86-real`，`-DVX_WERROR=ON`） | 0 警告/错误，`vx-ds41-rdma-fixture` PASS（默认及 `VXDS_RESIDENT_KV_SLOTS=1`），RTX 3060 `ds41_multislot_kcheck` **0 failures** |
| **溢出审计（`cuobjdump -res-usage`）** | `sm_70` + `sm_90a` 目标文件 | `hopper_ds41_sm90`：**0 / 143** 非零 stack/local（`108–110 regs`）；全部新增/修改 `ds41_kernels`：**0 B** spill/stack |
| **真机 Volta `sm_70` 内核自检** | Tesla V100-SXM2 16GB（`vx gpu-kcheck --synthetic`） | **0 failure(s)**（`ds41_multislot_kcheck` `S=8 B=8 pos=0..16385`，`worst_max_abs=6.104e-05`，`worst_relL2=9.121e-05`） |
| **发布前 PR 审查门禁** | Codex PR Review Gate v2.1（`gpt-6.3-astra`，`-s read-only`） | Round 1（`max`）关闭 2 项 P1（`7d1b788`）→ Round 2（`high`，范围锁定）**`# READY TO MERGE`（`P0=0 / P1=0`）** |
