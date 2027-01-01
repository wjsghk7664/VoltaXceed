# CUDAXceed v1.2.3 发布说明 — 低内存部分 PLE 头常驻固定、TP+EP 单实例 `PleTier` 共享、TP+EP `KvTier::Ram` 解耦（`VoltaXceed#73`）与社区 PR（`#40`、`#41`）

<p align="center">
  <a href="RELEASE_NOTES_v1.2.3.md">English</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.3.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.3.ja.md">日本語</a>
</p>

**CUDAXceed v1.2.3** 针对低内存多卡主机运行 120B Engram/PLE 模型（如在 `4× V100-16GB` + `31 GiB` 主机内存上运行带 `28.80 GB` 16 头 PLE 表的 `VX-P6-Uncensored-VTQ-3.4bpw`）交付 **`VoltaXceed #73`** 完整方案，合入社区修复 **`CUDAXceed #40`** 与 **`#41`**，并根除 `tests/close_fixture.cpp` 中的偶发 Windows CI 抖动。

---

## 1. 核心更新

### 1.1 部分扁平内存 PLE 头常驻固定与紧凑开放寻址 CLOCK 缓存（`VoltaXceed #73`）

- **统一部分 PLE 内存预算规划器（`src/tier/ple_budget.h`）**：
  - 在 `vx serve`、`vx run` 与 `vx-spec` 全入口新增 `--ple-ram-gb <GB|auto>`（`VX_PLE_RAM_GB`）与 `--ple-pin-heads <auto|trigram|bigram|none|h0,h1,...>`（`VX_PLE_PIN_HEADS`）（`src/serve/cli.cpp`、`src/serve/gpu_backend.cpp`、`src/cli/vx_main.cpp`、`src/cli/vx_gpu_cmd.cpp`、`src/spec/vx_spec_gpu.cpp`、`src/core/env_registry.h`、`docs/CLI_AND_ENV.md`）。
  - 将小于完整 PLE 表的部分主机内存预算划分为**零额外开销的扁平固定头分区**（按 `2 MiB` 对齐块顺序 `O_DIRECT` 批量载入，零操作系统页缓存污染）与面向未固定头的**紧凑 CLOCK 行缓存**。
  - 默认 `auto` 策略**优先固定 trigram 头**（冷缺失率最高、时间复用最低），将时间复用更高的 bigram 头交由紧凑 CLOCK 缓存承接，并将不足整头的剩余内存全部返还给 CLOCK 缓存，确保零内存浪费。
- **紧凑开放寻址扁平哈希表（`src/tier/ple_tier.{h,cpp}`）**：
  - 将对 90 字节 PLE 行存在较高堆节点开销的 `std::unordered_map<int64_t, uint32_t>` 替换为连续 2 的幂线性探测扁平哈希表（`ht_key_` + `ht_val_`，Knuth Algorithm R 无墓碑后移删除），并通过 `ple_clock_slots_for_budget()` 精确计入行数据、元数据与哈希桶总内存。
  - 为固定头行新增 100% 无锁 `gather()`/`prefetch()` 快速路径（在 `io_report()` 中独立汇报 `pinned_hits`），将默认 `--ple-qd` 从 `16` 提升至 `32`，并修复未传 `--ple-ram-gb` 时 `--ple-pin-heads none --ple-cache-gb` 严格遵循显式缓存上限的边界行为。
- **TP+EP 全 Rank 单实例 `PleTier` 共享（`src/gpu/engine.{h,api.cuh,impl.cuh}`、`src/multi/multi_engine.{h,cpp}`、`src/tier/engine_track.cuh`、`src/spec/engine_track.cuh`）**：
  - 将 `Engine::Impl::ple_reader` 改为 `std::shared_ptr<tier::PleTier>`，由 rank 0 持有唯一固定+CLOCK `PleTier` 实例并供 TP+EP 其余 rank 复用（`PLE mode=shared(rank0)`），消除 `K×` 重复主机内存与 `K×` 冗余 SSD 读取，并在 `SpecEngine::ple_prefetch_all()` 中按 `PleTier*` 指针去重预取。

### 1.2 TP+EP + `KvTier::Ram` 专家显存预算解耦（`VoltaXceed #73`）

- **保持每卡 100% 专家显存常驻（`src/multi/split_plan.{h,cpp}`、`src/multi/multi_engine.{h,cpp}`、`src/plan/ledger.cpp`、`src/gpu/engine_impl.cuh`、`src/serve/gpu_backend.cpp`）**：
  - 新增 `--kv-ram-gb <GB|auto|0>`（`VX_KV_RAM_GB`）控制跨 rank 总锁定映射 `KvTier::Ram` 上限（`0` 关闭 `KvTier::Ram`）。
  - 在 `plan_tp_ep_range()` 中将 `KvTier::Ram` 与每卡 `expert_vram` 解耦，使 `--parallel tp_ep` 在 `Auto`（真机）或显式 `--kv-ram=1` / `--kv-ram-gb` 模式下，即使 `--slots >= 3` 且上下文达 `28K–32K`，也为全部 `K` 个 rank 分配一致锁步 `(kv_vram_pages, kv_ram_pages)` 而不挤占专家显存。
  - 仅在直接加载（`!prepare_pipeline`）TP+EP 中为尚未构建的对端 rank 预扣 `kv_ram_peer_reserve_bytes`（避免 Hybrid 预备路径重复扣除），在非对称 `--gpu-share` 专家分配前先预留公共锁步 KV 显存页，新增单卡固定 `--ctx` `KvTier::Ram` 容量不足时的启动期 fail-closed 检测（`kv_ram_overflow_shortfall()`）、显式 `--ple-pin-heads` 列表主机内存上限校验与 `stage-plan` `[0, 1e6]` GB 边界校验，在 `evaluate_startup_budget()` 对齐 `tp_dense_supported()` `kv_div` 并计入 `placement.kv_ram`，在 `ledger.cpp::evaluate()` 将 `c.kv_ram > 0` 标记为可执行，并阻止 `gpu_backend.cpp::resolve_kv_budget()` 在 `KvTier::Ram` 生效时对 `planned_tp_ep` 写死未切分的 `kv_pool_pages`。

### 1.3 元数据误报清理、社区 PR 合入与 CI 抖动修复

- **静默误报 QSA/GDN 元数据提示（`src/model/qwen4exp.cpp`）**：
  - 新增 `has_nonzero_cr` 判定，使 `compress_ratios` 为空或全零的 GGUF（如 `VX-P6-Uncensored-VTQ-3.4bpw`、`VX-P6-Uncensored-NL4`）不再输出误报 `note: layer N: metadata says GDN, tensors say QSA`，同时保留真实非零不匹配警告。
- **合入社区 PR（`wjsghk7664/CUDAXceed`）**：
  - **PR `#40`（`@USSUERNAME`）**：独立 `hy4` 预填充基准测试遵循 `--chunk`（`993efac`）。
  - **PR `#41`（`@USSUERNAME`）**：按 VTQ Direct 模式隔离 Volta QP HC3 前缀缓存（`4033849`）。
- **确定性 CI 修复（`tests/close_fixture.cpp`）**：
  - 为 `TypedFaultBackend` 设置 `ac_no_share.temperature = 0.0f`，消除默认 `temperature=1.0` 在第 1 个词元偶发采样 EOS 跳过 `decode()` 引发的 `check 1002` 抖动。

---

## 2. 真机 Tesla V100-SXM2-16GB（`sm_70`）验证

以下实测全部在 **`1× Tesla V100-SXM2-16GB`**（`sm_70`，GPU 0，Linux GCC 13 + CUDA 12.9，`-DVX_WERROR=ON`）上针对 **`VX-P6-Uncensored-VTQ-3.4bpw`**（`83.845 GB`，路由专家 `49.703 GB`，位于 `/dev/sdc4` SSD `O_DIRECT` 的 `28.80 GB` 16 头 PLE 表）完成。

### 2.1 受控 6 组 PLE 部分常驻 A/B（`sparkDash` `structured` + `code` + `prose`，每条生成 `256` 词元）

条件：`vx run --device 0 --gen 256 --kv f16 --max-context 1024 --max-requests 4 --expert-vram-gb 8.0 --vram-margin-gb 2.0 --load-threads 8`（`909` 窗口、`14,608` 次 PLE 行查询，全部配置误报 QSA 提示为 `0`）：

| 配置 | PLE 内存（`total_ram`） | 固定头（`0 SSD`） | CLOCK 缓存 | SSD QD | 总 PLE 命中率 | SSD 直接读取（字节） | 每窗口 PLE gather | 进程 RSS（`anon` + `file`） | 解码（`tok/s`） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A. 基线**（`--ple-cache-gb 2.0 --ple-pin-heads none --ple-qd 16`） | `2.00 GB` | `0/16` | `1,438 MB`（`16.0M` 行） | `16` | `31.5%` | `11,440`（`47.90 MB`） | `725.4 µs`（`690.2 µs/read`） | `53.04 GB`（`52.89 + 0.14`） | `13.04` |
| **B. QD=32**（`--ple-cache-gb 2.0 --ple-pin-heads none --ple-qd 32`） | `2.00 GB` | `0/16` | `1,438 MB`（`16.0M` 行） | `32` | `36.1%` | `10,744`（`44.97 MB`） | `500.3 µs`（`-31.0%`） | `53.04 GB`（`52.89 + 0.14`） | `17.80` |
| **E. 14 GB 纯 CLOCK**（`--ple-ram-gb 14 --ple-pin-heads none --ple-qd 32`） | `14.00 GB` | `0/16` | `9,701 MB`（`107.8M` 行） | `32` | `31.7%` | `11,383`（`47.69 MB`） | `477.3 µs`（`-34.2%`） | `65.04 GB`（`64.89 + 0.14`） | `24.78` |
| **D. 14 GB Bigram 优先**（`--ple-ram-gb 14 --ple-pin-heads bigram --ple-qd 32`） | `14.00 GB` | `6/16`（`10.80 GB`） | `2,155 MB`（`23.9M` 行） | `32` | `52.3%`（固定 `37.5%` + CLOCK `14.8%`） | `7,903`（`-30.9%`，`33.11 MB`） | `403.0 µs`（`-44.4%`） | `65.04 GB`（`64.89 + 0.14`） | `25.33` |
| **C. 14 GB Trigram 优先（`auto` 默认）**（`--ple-ram-gb 14 --ple-pin-heads trigram --ple-qd 32`） | **`14.00 GB`** | **`6/16`（`10.80 GB`）** | **`2,155 MB`（`23.9M` 行）** | **`32`** | **`62.0%`**（固定 `37.5%` + CLOCK `24.5%`） | **`6,352`**（`-44.5%`，`26.57 MB`） | **`268.1 µs`**（**`-63.0%` / `2.71×`**） | **`65.04 GB`**（`64.89 + 0.14`） | **`25.53`** |
| **F. 全表映射参考**（`--ple-map`） | `28.80 GB`（OS 页缓存） | 映射 | `0 MB` | — | 页缓存 | — | 映射 | `79.83 GB`（`50.89 + 28.93`） | `23.74` |

- 在完全相同的 `14.00 GB` PLE 内存预算下（`RSS 65.04 GB`，相对 `2.00 GB` 精确增量 `+12.00 GB`），**Trigram 优先固定（`C`，`auto` 默认）**较基线 `A` 将 PLE gather 延迟降低 **`63.0%`（`2.71×`）**、较同容量纯 CLOCK 缓存 `E` 降低 **`43.8%`（`1.78×`）**，将 SSD 直接读取减少 **`44.5%`**，且较 `--ple-map`（`F`）节省 **`14.79 GB` RSS**。

### 2.2 真机逐比特可复现性、`vx serve` HTTP 与 `vx inspect` 验证

- **100% 逐比特贪心一致（`--mode reproducible`）**：在 `sparkDash` `code_c1.json`（`--device 0 --mode reproducible --gen 16`，`83` 窗口 / `1,392` PLE 行）对比 `--ple-map`、`--ple-ram-gb 14 --ple-pin-heads trigram`、`--ple-ram-gb 14 --ple-pin-heads bigram`、`--ple-cache-gb 2.0 --ple-pin-heads none`，4 组输出 **100% 逐比特一致**。
- **真机 `vx serve` HTTP 服务（1× V100 GPU 0）**：`vx serve --device 0 --storage ssd --no-drafter --slots 3 --ctx 28672 --kv f16 --kv-ram-gb 8 --expert-vram-gb 8.0 --vram-margin-gb 2.0 --ple-direct 1 --ple-ram-gb 14 --ple-pin-heads trigram` 成功启用 `[KV-RAM]`（`12` VRAM 页 `18.0 MB` + `756` 锁定映射 RAM 页 `1,134.0 MB`）、`PLE mode=partial-ram`（`6/16` 固定 `10.80 GB` + `2,155 MB` CLOCK = `14.00 GB`，`self-check 64/64`）、`0` 条误报 QSA 提示，并返回 `HTTP 200`（`17.72 tok/s`）。
- **`vx inspect`**：`VX-P6-Uncensored-VTQ-3.4bpw`（`1,224` 张量、`0` 未知、`0` 缺失、`0` 误报 QSA 提示）与 `VX-P6-Uncensored-NL4`（`0` 误报 QSA 提示）均通过。
- **4× V100 TP+EP 验证范围说明**：4× V100-16GB + `31 GiB` 主机内存下的 TP+EP 锁步 `KvTier::Ram` 解耦（`ForceOff`、`Auto`、`--kv-ram-gb 12`、`--kv-ram-gb 0.1`）与 rank 0 `PleTier` 共享路径已由 `tests/realworld_hardening_fixture.cpp` 套件 #12 自动化验证；本次发布验证期间 `epyc-server` GPUs 1–5 正在运行并发任务，因此未执行 4 卡真机实跑。

---

## 3. 构建与回归门禁验证矩阵

| 验证目标 | 硬件 / 工具链 | 验证结果 |
| :--- | :--- | :--- |
| **Linux GCC 13 Host（`-DVX_CUDA=OFF -DVX_WERROR=ON`）** | `epyc-server` GCC 13 | `0` 警告，**CTest `41/41` PASS**，`vx-realworld-hardening-fixture` 套件 #12（**`197/197`** 项检查）PASS，`test_export_fork.py` **`12/12` 分支 PASS** |
| **Windows MSVC 19.44 Host（`-DVX_CUDA=OFF -DVX_WERROR=ON`）** | Windows x64 MSVC 19.44 `/W4 /WX` | `0` 警告，`vx-realworld-hardening-fixture`（**`197/197`** 项检查，Windows `NO_BUFFERING`/IOCP `PleTier` 固定 + CLOCK 压测）、`vx-plan-fixture`、`vx-close-fixture`（`1,803/1,803`）PASS |
| **Volta CUDA 12.9（`-DVX_CUDA=ON -DVX_WERROR=ON -DCMAKE_CUDA_ARCHITECTURES=70`）** | `epyc-server` CUDA 12.9 + 1× V100-SXM2-16GB | 零警告编译，`vx-realworld-hardening-fixture`（`197/197`），真机 `VX-P6` 6 组 PLE A/B + 4 组 `--mode reproducible` 逐比特一致 + 真机 `vx serve` HTTP PASS |
| **3 轮有界 Codex 审查门禁** | `gpt-6.3-astra`（`read-only`，R1 `max` + R2 `resume` + R3 干净会话） | 修复 R1 全部 7 项（`P0=1, P1=6`）、R2 遗留 2 项与 R3 干净会话边界缺陷 5 项，并补充套件 #12 永久回归断言（`197/197`） |
| **12 分支版本对齐** | `scripts/export_fork.py` + `tests/test_export_fork.py` | 同步 `1.2.3` 至 `CMakeLists.txt`、`src/core/version.h`、`scripts/{vx_pull,export_fork}.py`、`docker-ghcr.yml` 及全部 12 个 `fork/profiles/*.cmake` |
