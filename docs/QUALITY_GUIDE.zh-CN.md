# 生成质量与异语种混入/乱码排查指南（异语种泄漏、拼写错乱、工具调用）

<p align="center">
  <a href="QUALITY_GUIDE.md">English</a> &nbsp;|&nbsp; <a href="QUALITY_GUIDE.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="QUALITY_GUIDE.ja.md">日本語</a>
</p>

在本地部署 Qwen4 / Qwen3.8 时，可能会出现意外混入汉字/假名/西里尔字符、词形错乱（破碎韩语音节或无意义英文词）或长上下文工具调用退化等问题。

下文列出了在 **`v0.4.0`** 中彻底修复的 5 项根本原因，以及确保纯净输出的实测推荐配置。

---

## 1. `v0.4.0` 开箱自动修复的 5 大根因

在 `Qwen4-35B-A3B`（`4.2bpw` / `2.2bpw`）对照审计与社区长上下文（`32K–256K`）精度排查中，定位并修复了以下 **5 个具体根因**：

| 根本原因 | `v0.4.0` 之前症状 | `v0.4.0` 默认修复 |
|---|---|---|
| **1. 未过滤 API 默认采样**（`T=1.0, top_p=1.0, top_k=0, min_p=0.0`） | 省略采样参数时从 248K 多语种长尾词表采样（**混入 292 / 580 个异语种字符**）。 | 默认值改为 **`T=0.7, top_p=0.95, top_k=20, min_p=0.05`**（支持 100% 覆盖）。 |
| **2. BF16 FWHT-128 逐行 INT8 Dense 预填充**（`VX_PF_Q8_MODE=2`） | 将 `Q8_0` 权重与激活压缩至每行单一缩放因子，导致预填充 KL 翻倍（`0.0415 → 0.0744`）。 | 默认切换为 **精确 `Q8_0→FP16` HMMA**（`sm_86+`）/ **cuBLAS FP32 累加**（`sm_80`）。 |
| **3. INT8 KV `dp4a` Q-INT8 二次量化**（`--kv i8`） | 将 Query 量化为 64 元素 INT8 引发 `--kv i8` 韩语漂移与路径不一致。 | 在解码、投机验证与预填充全路径恢复 **精确 FP32/FP16 `Q × dequant(K_i8)`**。 |
| **4. 贪心解码默认开启 `--relax 0.30`** | `T=0` 代码、工具调用与基准测试中静默替换为非 argmax token。 | `--mode default` 现为**严格无损（`relax=0`）**；松弛模式移至 **`--mode fast`**。 |
| **5. 激进的 `VramBudget` 自动降级** | 在 20–24 GB GPU 的 32K–256K 场景下，`kv_f16_share > 0.08` 会降级 KV 或权重。 | 将第 3 级阈值提高（`0.08 → 0.14`）并新增 **`VX_AUTO_VRAM_PLAN=lossless`**。 |

### 实测审计细节

1. **API 默认采样参数**：
   - 未传 `top_p`/`top_k`/`min_p` 的客户端（curl、Agent 框架、Open WebUI）在 4 条短韩语提示词中出现 **292 个（`4.2bpw`）/ 580 个（`2.2bpw`）异语种字符**与乱码。
   - `vx serve` / `vx chat` 现默认应用安全采样参数（可通过 CLI 或单请求 JSON 覆盖），彻底消除西里尔/阿拉伯/词表噪声崩溃并提升投机接受率。
2. **Dense `Q8_0` 预填充**：
   - 将 `Q8_0` 稠密权重（每行 64 个缩放因子）和激活经 BF16 Hadamard 旋转压缩为每行 1 个缩放因子，导致预填充 KL 翻倍（`0.0415 → 0.0744`）。
   - 尾部误差同样飙升（`p99 0.547 → 1.14`，首 token `|Δlp| 0.0023 → 0.1382`）。
   - 现默认采用 `VX_PF_Q8_MODE=1`（`sm_86+` 下 `KL 0.0415 / |Δlp| 0.0042`）及 cuBLAS FP16→FP32 累加（`sm_80` 下 `|Δlp| 0.0023`）。
   - `VX_PF_Q8_MODE=2` 仅保留为极限预填充基准的可选开关。
3. **INT8 KV 精确 Query**：
   - 移除解码（`dense_ops.cuh`、`tree_ops.cuh`）与预填充（`pf_attn_gdn_sm86.cu`）中的 64 元素 INT8 Query 量化，消除 `ops.cuh` 与 `tree_ops.cuh` 之间的偏差。
   - 解码速度零损失（仅 `VX_PF_QSA_SM86=2` 保留可选 INT8-Q IMMA）。
4. **严格无损贪心解码**：
   - 此前除非显式传入 `--no-relax`，否则 `T=0` 仍启用松弛接受。
   - 现在 `--mode default` 强制 `relax=0`；如需松弛模式可通过 `--mode fast`、`--relax 0.30` 或 `VX_DEFAULT_RELAX=1` 显式开启。
5. **显存预算保护**：
   - `VX_AUTO_VRAM_PLAN=lossless` 仅保留对目标模型无损的第 1–2 级草稿/暂存区显存节省，拦截全部 `f16 KV → i8/q4 KV` 或稠密层/输出头有损重量化降级。

---

## 2. 推荐质量配方

### A. 日常纯净韩语与英语服务（推荐默认）

```bash
# 单卡 12-24 GB（默认 T=0.7, top_p=0.95, top_k=20, min_p=0.05，T=0 无损校验）
VX_DFLASH2_MODEL=./qwen4-dflash2-b16 \
./vx serve ./VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --lang-guard auto --kv f16 --ctx 32768 --slots 2
```

- **何时开启 `--lang-guard auto`**：
  - 强烈推荐用于**仅限韩语/英语的对话、编程与写作**（尤其是 `2.2bpw`–`3.4bpw` 低比特量化）。
  - 在 GPU 端使用 1-bit 禁止掩码屏蔽 CJK 汉字/假名、西里尔、阿拉伯、泰文、印度系文字及破损 CJK UTF-8 首字节（`0xE4..0xE9`）。
  - 在目标模型与投机草稿头完全一致生效，将异语种泄漏降至**严格 0**。
- **何时保持 `--lang-guard off`（默认）**：
  - 若你的韩/英提示词要求模型**翻译或输出中文、日文、俄文等其他文字**，请保持 `off`。
  - `auto` 仅在输入提示词本身已包含异语种字符时才会自动解除。

### A-2. 可选：仅限韩语对话的柔和英文词惩罚（`v0.4.1`，`--ko-en-penalty on`）

```bash
# 组合异语种防护（--lang-guard auto）与仅在韩语对话轮次生效的柔和英文散文词惩罚：
VX_DFLASH2_MODEL=./qwen4-dflash2-b16 \
./vx serve ./VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --lang-guard auto --ko-en-penalty on --kv f16 --ctx 32768 --slots 2
```

- **默认严格 `off`**：未开启时零额外显存、零额外内核启动，对英语、代码、翻译和基准测试零影响。
- **按需开关**：`--ko-en-penalty on|<0..10>`、`VX_KO_EN_PENALTY` 或单请求 JSON `"vx_ko_en_penalty": 0|false|<float>`。
  - **仅作用于韩语对话轮次**：遇到英语/非韩语提示词、代码/SQL/JSON/标记语言、显式英文翻译要求、语法约束请求、工具调用请求或 `"Respond in English"` 系统指令时自动退让为 `0.0`。
  - **仅针对普通拉丁散文词**：仅对小写/首字母大写的普通英文散文词（如 `counter`、`dryer`、`shelf`）施加 `-1.5`（默认）软减益，并在目标模型、MTP 与 DFlash2/DMTP 头上保持一致。
  - **保留缩写、品牌与 SI 单位**：完整保留全大写缩写（`AI`、`GPU`、`API`、`VRAM`、`TV`、`KTX`）、驼峰品牌名（`iPhone`、`OpenAI`、`mL`、`kWh`）和 SI 单位（`cm`、`kg`、`ml`、`ms`、`GB`）。

### A-3. 全球英语（`en` / `latin`）与纯韩语（`ko-only`）语言配置

```bash
# 纯英语服务 + 英文专用 DFlash2-B16（自动选用 vocab64k_en.txt / qwen4_en_vocab64k_ids.txt）：
VX_DFLASH2_MODEL=./qwen4-en-dflash2-b16 \
./vx serve ./Qwen4-35B-A3B-FITQ-4.2bpw.gguf \
  --lang-guard auto-en --kv f16 --ctx 32768 --slots 2

# 纯韩语对话（纯韩语提示下禁用英文/拉丁字母，遇到英文/代码提示自动解除）：
./vx serve ./VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --lang-guard auto-ko-only --kv f16 --ctx 32768 --slots 2
```

- **支持的配置**：`--lang-profile ko-en|en|latin|ko` 或简写 `--lang-guard auto-en|force-en|auto-latin|force-latin|auto-ko-only|force-ko-only`：
  - **`ko-en`（默认）**：保留谚文 + 英文/拉丁 + 代码/数学/希腊/表情；屏蔽 CJK/假名/西里尔/阿拉伯/泰文/印度/希伯来/越南文。粘贴的全角中文标点（`【】，《》。`）在输出中仍被屏蔽且不会解除 `auto`。
  - **`en`**：严格英语 + ASCII + 代码/数学/希腊/表情（同时屏蔽谚文和欧洲重音拉丁字母），自动优先选用纯英文 64K 草稿词表（`vocab64k_en.txt`、`assets/qwen4_en_vocab64k_ids.txt`、`assets/qwen38fn_en_vocab64k_ids.txt`）。
  - **`latin`**：西欧拉丁语 + 英语 + 代码/数学/表情（屏蔽谚文/CJK/假名/西里尔等），同样优先选用纯英文 64K 草稿词表。
  - **`ko`**：纯韩语对话（连同拉丁字母一并屏蔽）。在 `auto` 模式下忽略 `<|im_start|>` 后的对话模板角色头（`system/user/assistant/tool/developer`），且要求提示词中至少含 1 个谚文 token。

### B. 零漂移长上下文与工具调用（`24K–256K`）

```bash
# 在保留第 1-2 级草稿显存节省的同时，确保目标模型、KV 与稠密/输出头 100% 无损：
VX_AUTO_VRAM_PLAN=lossless VX_DFLASH2_MODEL=./qwen4-dflash2-b16 \
./vx serve ./VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw-00001-of-00003.gguf \
  --kv f16 --ctx 65536 --slots 1 --lang-guard auto
```

- **显存允许时优先保持 `--kv f16`**：INT8 KV（`--kv i8`）的 KL 散度约为 `4.2–4.5bpw` FITQ 模型自身的 `~10–13×`；仅在超出 `f16 KV` 容量时再使用 `--kv i8`（`v0.4.0` 恢复精确 FP32-Q 后，`--kv i8` 已较 `v0.3.2` 显著改善）。
- **长上下文高精度任务避免使用 `--opt-in pf_far` / `--mode fast`**：`pf_far` 会剪枝远距上下文 MoE 专家，可能在超过 16K token 后削弱检索与语义细节。
- **高精度韩语写作或复杂工具调用避免使用 `2.2–2.8bpw`**：`4.2bpw`（`FITQ_T4`）或 `5.1bpw`（`FITQ_T5`）的量化 KL 仅为 `2.2bpw` 的 `1/10`。

### C. 参考 / 比特精确校验模式

```bash
# 在 Ampere (sm_80 / sm_86) 上零有损内核（含 FITQ 模型）：
./vx serve ./model.gguf --mode lossless

# 采用 F16 KV 与 hilo 预填充的比特级批不变服务：
./vx serve ./model.gguf --mode reproducible
```

---

## 3. 客户端 / 前端检查清单（Open WebUI、SillyTavern、OpenClaw、Agent 框架）

即便 `v0.4.0` 已提供安全的服务端默认值，**许多 GUI 客户端仍会在每次请求中显式发送 `"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0`**，从而覆盖服务端默认设置。请核对你的客户端预设：

1. **对话 / 写作 / 通用**：
   - 推荐 `temperature = 0.7`、`top_p = 0.80–0.95`、`top_k = 20`、`min_p = 0.05`。
   - 高温创意写作（`T=0.9–1.2`）时，开启 **`top_nsigma = 1.0–1.5`** 以抑制尾部噪声而不损害多样性，并可加设 **`xtc_probability = 0.5, xtc_threshold = 0.1`** 减少套话。
2. **编程 / 工具调用 / Agent**：
   - 使用 `temperature = 0.0–0.3`、`top_p = 0.90`、`top_k = 20`、`min_p = 0.05`。
3. **切勿在 `temperature >= 0.8` 时同时发送 `top_p = 1.0` + `top_k = 0` + `min_p = 0.0`**：
   - 在 248K 词表多语种 MoE 模型上，未过滤的尾部噪声必然混入杂散的 CJK/西里尔/乱码 token。
4. **保持 `repetition_penalty = 1.0`（韩语场景避免 `>= 1.15`）**：
   - 过高的 `repetition_penalty` 会惩罚韩语助词（`은/는/이/가`），诱发生造词或绕道输出汉字。
   - 改用 `--dry-multiplier 0.6`（`dry_multiplier: 0.6`）和 `--repeat-stop 64` 优雅阻断短语复读。
5. **保留 GGUF 原生对话模板**：
   - 除非确认自定义模板不会改动 `<think>` 或工具调用标签，否则切勿替换原生模板。
