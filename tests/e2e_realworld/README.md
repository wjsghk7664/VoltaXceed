<!-- SPDX-License-Identifier: MIT -->
# CUDAXceed v1.0.0 — Real-World E2E Test Suite (`tests/e2e_realworld/`)

- [English](#english)
- [한국어](#한국어)
- [简体中文](#简体中文)
- [日本語](#日本語)

---

## English

### Overview

Production-grade end-to-end (E2E) test suite exercising real HTTP/TCP sockets, SSE streams, dual server modes (`vx serve` and `vx dense serve`), speculative decoding (`DFlash2` / `Native MTP` / `DFly2.1`), multimodal base64 vision, CLI resilience, Router Mode hot-swap, and graceful signal/VRAM teardown across Linux and Windows.

- **Zero mandatory non-stdlib breakage**: `helpers.py` uses Python 3.9+ stdlib (`http.client`, `socket`, `struct`, `zlib`, `subprocess`, `concurrent.futures`) out-of-the-box, and automatically enables official `openai`, `anthropic`, `httpx`, and `jsonschema` wire assertions whenever those packages are installed.
- **Zero binary blobs**: Valid PNG/JPEG images, corrupt/LFS/truncated GGUF & FITQ fixtures, and GPT-2 byte-level BPE mock tokenizer bundles are generated programmatically at runtime.

### Suite Layout

| File | Coverage |
| :--- | :--- |
| `helpers.py` / `conftest.py` | Dual-mode server harness (`vx serve` + `vx dense serve`), `/health` `503 -> 200` poll, stdout/stderr diagnostics, `SIGINT`/`CTRL_BREAK_EVENT` teardown, VRAM leak probe, raw TCP abort, UTF-8 `U+FFFD` assertions, programmatic fixtures, capability markers. |
| `test_00_harness_selfcheck.py` | Built-in fake HTTP server smoke suite validating the entire harness with zero external binaries. |
| `test_01_openai_wire.py` | `/v1/models`, non-stream & SSE + `stream_options.include_usage`, Korean/CJK/emoji zero-`U+FFFD` boundaries, `stop` sequences, multi-turn KV prefix reuse + reasoning-strip rollback (`VoltaXceed-Dense#10`), `json_object` & strict `json_schema`, single/parallel/DS4.1 DSML `tool_calls`, `reasoning_content`, `role: developer` + `max_completion_tokens`, sampler matrix, mid-stream TCP abort, 8× concurrent burst, over-context HTTP 400 (`stream=True/False`), `/v1/responses`. |
| `test_02_anthropic_wire.py` | Claude Code SSE state machine (`message_start` -> `content_block_*` -> `message_delta` -> `message_stop`), non-zero streaming `input_tokens`, `cache_control` / `cache_read_input_tokens`, `tool_use` + `tool_result` (`is_error`, image block, ordering), `thinking`, `stop_reason: "stop_sequence"`, unknown block tolerance, over-context HTTP 400 Anthropic error JSON, aborted SSE recovery, `/v1/messages/count_tokens`, missing `max_tokens` 400. |
| `test_03_spec_decode_realworld.py` | `DFlash2` / `MTP` / `DFly2.1` under `tools[] + tool_choice="auto"` (`VoltaXceed-Dense#9` `E[tau]` gate), strict JSON schema lossless parity (`--no-drafter` vs drafter at `T=0.0`), `T=0.7` + penalties, >2.2K multi-turn KV reuse after reasoning strip (`VoltaXceed-Dense#10`), mid-stream cancel KV integrity, `vx serve <dense>` vs `vx dense serve` parity. |
| `test_04_vision_multimodal.py` | Single & multi-image base64 PNG/JPEG turns, missing `--mmproj` HTTP 400 across `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, corrupt base64 & SSRF URL fail-closed. |
| `test_05_cli_ops_resilience.py` | `--help`/`--version`/`arch-matrix`/`env`, corrupt/LFS/truncated GGUF & FITQ fail-closed, spaces + Korean/CJK paths, `/health` `503->200`, CORS & SSE headers, Bearer & `x-api-key` auth, Router Mode hot-swap across all 7 endpoints, `SIGINT`/`CTRL_BREAK_EVENT` clean shutdown + VRAM check, `vx chat` & `vx dense chat` malformed slash-command safety, Windows WDDM `D:\` isolation. |

### Quickstart

```bash
# Optional: install pytest and client SDKs
pip install -r requirements.txt

# 0) Standalone stdlib self-verification (no vx binary or pytest required)
python3 verify_staging.py

# 1) Lane A: Fast CPU Mock CI (<45s, zero GPU)
VX_BIN=/path/to/vx ./run_ci_mock.sh

# 2) Lane B: Linux Live GPU (V100 / multi-GPU)
VX_BIN=/path/to/vx \
E2E_MOE_MODEL=/models/qwen4_35b.fitq \
E2E_DENSE_MODEL=/models/muse_glimmer.fitq \
E2E_DFLASH_PATH=/models/dflash2.gguf \
E2E_MMPROJ=/models/mmproj.gguf \
./run_live_gpu.sh
```

```powershell
# 3) Lane C: Windows Live GPU (RTX 3060 WDDM, all temp/cache kept on D:\)
.\run_live_gpu.ps1 `
  -VxBin D:\xceed-v1\cudaxceed\build\Release\vx.exe `
  -DenseModel D:\models\muse_glimmer.fitq `
  -DflashPath D:\models\dflash2.gguf
```

### Capability Markers & Environment Variables

- **Markers**: `selfcheck`, `mock`, `live_gpu`, `spec_decode`, `vision`, `windows`, `router_mode`
- **Key Env Vars**: `VX_BIN`, `VXD_BIN`, `E2E_LANE` (`mock|live_linux|live_windows`), `E2E_BASE_URL`, `E2E_API_KEY`, `E2E_MOE_MODEL`, `E2E_DENSE_MODEL`, `E2E_DFLASH_PATH`, `E2E_MTP_PATH`, `E2E_HY4_MODEL`, `E2E_DS41_MODEL`, `E2E_MMPROJ`, `E2E_TOK_DIR`, `E2E_ROUTER_MODELS_DIR`, `E2E_SPARKDASH_DIR`, `E2E_CTX`, `E2E_SLOTS`, `CUDA_VISIBLE_DEVICES`, `E2E_TEMP_DIR`.

---

## 한국어

### 개요

실제 HTTP/TCP 소켓, SSE 스트림, 이중 서버 모드(`vx serve` 및 `vx dense serve`), 추측 디코딩(`DFlash2` / `Native MTP` / `DFly2.1`), 멀티모달 base64 비전, CLI 내구성, Router Mode 핫스왑, 시그널/VRAM 정리까지 검증하는 프로덕션급 실사용 E2E 테스트 스위트입니다.

- **외부 패키지 비의존 실행**: `helpers.py`는 Python 3.9+ 표준 라이브러리(`http.client`, `socket`, `struct`, `zlib`, `subprocess`, `concurrent.futures`)만으로 즉시 동작하며, `openai`, `anthropic`, `httpx`, `jsonschema`가 설치되어 있으면 공식 SDK 와이어 검증을 자동으로 함께 수행합니다.
- **외부 바이너리 블롭 없음**: 유효한 PNG/JPEG 이미지, 손상/LFS/절단 GGUF·FITQ 픽스처, GPT-2 바이트 수준 BPE 모의 토크나이저 번들을 실행 시 코드로 자동 생성합니다.

### 스위트 구성

| 파일 | 검증 범위 |
| :--- | :--- |
| `helpers.py` / `conftest.py` | 이중 서버 하네스(`vx serve` + `vx dense serve`), `/health` `503 -> 200` 폴링, stdout/stderr 진단 캡처, `SIGINT`/`CTRL_BREAK_EVENT` 정상 종료, VRAM 누수 점검, 원시 TCP 중단, UTF-8 `U+FFFD` 검사, 코드 생성 픽스처, 기능 마커. |
| `test_00_harness_selfcheck.py` | 내장 가짜 HTTP 서버를 사용해 외부 바이너리 없이 하네스 전체를 검증하는 자가 점검 스위트. |
| `test_01_openai_wire.py` | `/v1/models`, 비스트림 및 SSE + `stream_options.include_usage`, 한글/CJK/이모지 `U+FFFD` 무결성, `stop` 시퀀스, 멀티턴 KV 프리픽스 재사용 + 추론 제거 롤백(`VoltaXceed-Dense#10`), `json_object` 및 엄격 `json_schema`, 단일/병렬/DS4.1 DSML `tool_calls`, `reasoning_content`, `role: developer` + `max_completion_tokens`, 샘플러 매트릭스, 스트림 중 TCP 강제 종료 슬롯 회수, 8개 동시 버스트, 컨텍스트 초과 HTTP 400(`stream=True/False`), `/v1/responses`. |
| `test_02_anthropic_wire.py` | Claude Code SSE 상태 머신(`message_start` -> `content_block_*` -> `message_delta` -> `message_stop`), 0이 아닌 스트리밍 `input_tokens`, `cache_control` / `cache_read_input_tokens`, `tool_use` + `tool_result`(`is_error`, 이미지 블록, 순서), `thinking`, `stop_reason: "stop_sequence"`, 미지 블록 허용, 컨텍스트 초과 HTTP 400 Anthropic 오류 JSON, 중단된 SSE 복구, `/v1/messages/count_tokens`, `max_tokens` 누락 400. |
| `test_03_spec_decode_realworld.py` | `tools[] + tool_choice="auto"` 환경에서의 `DFlash2`/`MTP`/`DFly2.1`(`VoltaXceed-Dense#9` `E[tau]` 게이트), 엄격 JSON 스키마 무손실 일치(`--no-drafter` 대비 `T=0.0`), `T=0.7` + 페널티, 2.2K 초과 멀티턴 추론 제거 후 KV 재사용(`VoltaXceed-Dense#10`), 스트림 중 취소 후 KV 무결성, `vx serve <dense>` vs `vx dense serve` 동등성. |
| `test_04_vision_multimodal.py` | 단일/다중 이미지 base64 PNG/JPEG 턴, `--mmproj` 미지정 시 `/v1/chat/completions`·`/v1/messages`·`/v1/responses` 전체 HTTP 400(500 금지), 손상 base64 및 SSRF URL fail-closed 차단. |
| `test_05_cli_ops_resilience.py` | `--help`/`--version`/`arch-matrix`/`env`, 손상/LFS/절단 GGUF·FITQ fail-closed, 공백+한글/CJK 경로, `/health` `503->200`, CORS 및 SSE 헤더, Bearer 및 `x-api-key` 인증, 7개 엔드포인트 전체 Router Mode 핫스왑, `SIGINT`/`CTRL_BREAK_EVENT` 정상 종료 + VRAM 검사, `vx chat`·`vx dense chat` 잘못된 슬래시 명령 방어, Windows WDDM `D:\` 격리. |

### 빠른 시작

```bash
# 선택 사항: pytest 및 클라이언트 SDK 설치
pip install -r requirements.txt

# 0) 표준 라이브러리 단독 자가 검증 (vx 바이너리·pytest 불필요)
python3 verify_staging.py

# 1) Lane A: 고속 CPU Mock CI (<45초, GPU 불필요)
VX_BIN=/path/to/vx ./run_ci_mock.sh

# 2) Lane B: Linux 실장 GPU (V100 / 멀티-GPU)
VX_BIN=/path/to/vx \
E2E_MOE_MODEL=/models/qwen4_35b.fitq \
E2E_DENSE_MODEL=/models/muse_glimmer.fitq \
E2E_DFLASH_PATH=/models/dflash2.gguf \
E2E_MMPROJ=/models/mmproj.gguf \
./run_live_gpu.sh
```

```powershell
# 3) Lane C: Windows 실장 GPU (RTX 3060 WDDM, 모든 임시·캐시 D:\ 격리)
.\run_live_gpu.ps1 `
  -VxBin D:\xceed-v1\cudaxceed\build\Release\vx.exe `
  -DenseModel D:\models\muse_glimmer.fitq `
  -DflashPath D:\models\dflash2.gguf
```

### 기능 마커 및 환경 변수

- **마커**: `selfcheck`, `mock`, `live_gpu`, `spec_decode`, `vision`, `windows`, `router_mode`
- **주요 환경 변수**: `VX_BIN`, `VXD_BIN`, `E2E_LANE` (`mock|live_linux|live_windows`), `E2E_BASE_URL`, `E2E_API_KEY`, `E2E_MOE_MODEL`, `E2E_DENSE_MODEL`, `E2E_DFLASH_PATH`, `E2E_MTP_PATH`, `E2E_HY4_MODEL`, `E2E_DS41_MODEL`, `E2E_MMPROJ`, `E2E_TOK_DIR`, `E2E_ROUTER_MODELS_DIR`, `E2E_SPARKDASH_DIR`, `E2E_CTX`, `E2E_SLOTS`, `CUDA_VISIBLE_DEVICES`, `E2E_TEMP_DIR`.

---

## 简体中文

### 概述

面向生产环境的真实端到端（E2E）测试套件，全面覆盖真实 HTTP/TCP 套接字、SSE 流式传输、双服务器模式（`vx serve` 与 `vx dense serve`）、推测解码（`DFlash2` / `Native MTP` / `DFly2.1`）、多模态 Base64 视觉、CLI 健壮性、Router Mode 热切换以及 Linux/Windows 下的信号与显存清理。

- **零强制第三方依赖**：`helpers.py` 开箱即用地基于 Python 3.9+ 标准库（`http.client`、`socket`、`struct`、`zlib`、`subprocess`、`concurrent.futures`）运行；若环境中已安装 `openai`、`anthropic`、`httpx`、`jsonschema`，则自动追加官方 SDK 协议校验。
- **零外部二进制资源**：运行时通过代码动态生成合法 PNG/JPEG 图片、损坏/LFS/截断的 GGUF 与 FITQ 夹具，以及 GPT-2 字节级 BPE 模拟分词器目录。

### 测试模块结构

| 文件 | 覆盖范围 |
| :--- | :--- |
| `helpers.py` / `conftest.py` | 双服务器启动框架（`vx serve` + `vx dense serve`）、`/health` `503 -> 200` 轮询、stdout/stderr 诊断捕获、`SIGINT`/`CTRL_BREAK_EVENT` 优雅退出、显存泄漏检查、原始 TCP 断开、UTF-8 `U+FFFD` 断言、动态夹具与能力标记。 |
| `test_00_harness_selfcheck.py` | 内置伪 HTTP 服务器自检套件，无需外部二进制文件即可完整验证测试框架。 |
| `test_01_openai_wire.py` | `/v1/models`、非流式与 SSE + `stream_options.include_usage`、韩文/CJK/Emoji 零 `U+FFFD` 边界、`stop` 序列、多轮 KV 前缀复用 + 剥离历史推理回滚（`VoltaXceed-Dense#10`）、`json_object` 与严格 `json_schema`、单/并行及 DS4.1 DSML `tool_calls`、`reasoning_content`、`role: developer` + `max_completion_tokens`、采样器矩阵、流中断 TCP 槽位恢复、8 路并发突发、超上下文 HTTP 400（`stream=True/False`）、`/v1/responses`。 |
| `test_02_anthropic_wire.py` | Claude Code SSE 状态机（`message_start` -> `content_block_*` -> `message_delta` -> `message_stop`）、非零流式 `input_tokens`、`cache_control` / `cache_read_input_tokens`、`tool_use` + `tool_result`（含 `is_error`、图像块及消息顺序）、`thinking`、`stop_reason: "stop_sequence"`、未知内容块容错、超上下文 HTTP 400 Anthropic 错误 JSON、SSE 异常断开恢复、`/v1/messages/count_tokens`、缺少 `max_tokens` 返回 400。 |
| `test_03_spec_decode_realworld.py` | `tools[] + tool_choice="auto"` 下的 `DFlash2`/`MTP`/`DFly2.1`（`VoltaXceed-Dense#9` `E[tau]` 门禁）、严格 JSON Schema 无损一致性（`--no-drafter` 对比 `T=0.0`）、`T=0.7` + 惩罚项、超 2.2K 多轮剥离推理后 KV 复用（`VoltaXceed-Dense#10`）、流中取消后 KV 完整性、`vx serve <dense>` 与 `vx dense serve` 一致性。 |
| `test_04_vision_multimodal.py` | 单图与多图 Base64 PNG/JPEG 对话、缺少 `--mmproj` 时 `/v1/chat/completions`·`/v1/messages`·`/v1/responses` 统一返回 HTTP 400（禁止 500）、损坏 Base64 与 SSRF URL 安全拒绝。 |
| `test_05_cli_ops_resilience.py` | `--help`/`--version`/`arch-matrix`/`env`、损坏/LFS/截断 GGUF 与 FITQ 安全报错、含空格与韩文/CJK 路径、`/health` `503->200`、CORS 与 SSE 响应头、Bearer 与 `x-api-key` 认证、全部 7 个端点的 Router Mode 热切换、`SIGINT`/`CTRL_BREAK_EVENT` 优雅退出与显存检查、`vx chat` 与 `vx dense chat` 异常斜杠命令防护、Windows WDDM `D:\` 隔离。 |

### 快速开始

```bash
# 可选：安装 pytest 及客户端 SDK
pip install -r requirements.txt

# 0) 独立标准库自检（无需 vx 二进制文件或 pytest）
python3 verify_staging.py

# 1) Lane A：快速 CPU Mock CI（<45s，无需 GPU）
VX_BIN=/path/to/vx ./run_ci_mock.sh

# 2) Lane B：Linux 实机 GPU（V100 / 多卡）
VX_BIN=/path/to/vx \
E2E_MOE_MODEL=/models/qwen4_35b.fitq \
E2E_DENSE_MODEL=/models/muse_glimmer.fitq \
E2E_DFLASH_PATH=/models/dflash2.gguf \
E2E_MMPROJ=/models/mmproj.gguf \
./run_live_gpu.sh
```

```powershell
# 3) Lane C：Windows 实机 GPU（RTX 3060 WDDM，所有临时/缓存目录固定在 D:\）
.\run_live_gpu.ps1 `
  -VxBin D:\xceed-v1\cudaxceed\build\Release\vx.exe `
  -DenseModel D:\models\muse_glimmer.fitq `
  -DflashPath D:\models\dflash2.gguf
```

### 能力标记与环境变量

- **标记**：`selfcheck`、`mock`、`live_gpu`、`spec_decode`、`vision`、`windows`、`router_mode`
- **常用环境变量**：`VX_BIN`、`VXD_BIN`、`E2E_LANE`（`mock|live_linux|live_windows`）、`E2E_BASE_URL`、`E2E_API_KEY`、`E2E_MOE_MODEL`、`E2E_DENSE_MODEL`、`E2E_DFLASH_PATH`、`E2E_MTP_PATH`、`E2E_HY4_MODEL`、`E2E_DS41_MODEL`、`E2E_MMPROJ`、`E2E_TOK_DIR`、`E2E_ROUTER_MODELS_DIR`、`E2E_SPARKDASH_DIR`、`E2E_CTX`、`E2E_SLOTS`、`CUDA_VISIBLE_DEVICES`、`E2E_TEMP_DIR`。

---

## 日本語

### 概要

実際の HTTP/TCP ソケット、SSE ストリーム、デュアルサーバーモード（`vx serve` および `vx dense serve`）、投機的デコード（`DFlash2` / `Native MTP` / `DFly2.1`）、マルチモーダル Base64 ビジョン、CLI 耐障害性、Router Mode ホットスワップ、Linux/Windows のシグナル・VRAM 解放まで検証する本番品質の E2E テストスイートです。

- **外部パッケージ非依存で動作**: `helpers.py` は Python 3.9+ 標準ライブラリ（`http.client`, `socket`, `struct`, `zlib`, `subprocess`, `concurrent.futures`）のみで動作し、`openai`・`anthropic`・`httpx`・`jsonschema` が導入されている場合は公式 SDK のワイヤ検証も自動実行します。
- **外部バイナリ不要**: 有効な PNG/JPEG 画像、破損/LFS/途中で切れた GGUF・FITQ フィクスチャ、GPT-2 バイトレベル BPE モックトークナイザを実行時にコードから自動生成します。

### スイート構成

| ファイル | 検証範囲 |
| :--- | :--- |
| `helpers.py` / `conftest.py` | デュアルサーバーハーネス（`vx serve` + `vx dense serve`）、`/health` `503 -> 200` ポーリング、stdout/stderr 診断取得、`SIGINT`/`CTRL_BREAK_EVENT` 正常終了、VRAM リーク確認、生 TCP 切断、UTF-8 `U+FFFD` 検証、動的フィクスチャ、機能マーカー。 |
| `test_00_harness_selfcheck.py` | 組み込み疑似 HTTP サーバーにより外部バイナリ不要でハーネス全体を検証するセルフチェック。 |
| `test_01_openai_wire.py` | `/v1/models`、非ストリームおよび SSE + `stream_options.include_usage`、韓国語/CJK/絵文字の `U+FFFD` ゼロ検証、`stop` シーケンス、マルチターン KV プレフィックス再利用 + 推論除去ロールバック（`VoltaXceed-Dense#10`）、`json_object`・厳格 `json_schema`、単一/並列/DS4.1 DSML `tool_calls`、`reasoning_content`、`role: developer` + `max_completion_tokens`、サンプラー行列、ストリーム途中 TCP 切断後のスロット回収、8 並列バースト、コンテキスト超過 HTTP 400（`stream=True/False`）、`/v1/responses`。 |
| `test_02_anthropic_wire.py` | Claude Code SSE ステートマシン（`message_start` -> `content_block_*` -> `message_delta` -> `message_stop`）、非ゼロのストリーム `input_tokens`、`cache_control` / `cache_read_input_tokens`、`tool_use` + `tool_result`（`is_error`・画像ブロック・順序）、`thinking`、`stop_reason: "stop_sequence"`、未知ブロック許容、コンテキスト超過 HTTP 400 Anthropic エラー JSON、中断 SSE 復旧、`/v1/messages/count_tokens`、`max_tokens` 欠落 400。 |
| `test_03_spec_decode_realworld.py` | `tools[] + tool_choice="auto"` 環境での `DFlash2`/`MTP`/`DFly2.1`（`VoltaXceed-Dense#9` `E[tau]` ゲート）、厳格 JSON Schema ロスレス一致（`--no-drafter` との `T=0.0` 比較）、`T=0.7` + ペナルティ、2.2K 超マルチターン推論除去後の KV 再利用（`VoltaXceed-Dense#10`）、ストリーム途中キャンセル後の KV 整合性、`vx serve <dense>` と `vx dense serve` の同等性。 |
| `test_04_vision_multimodal.py` | 単一・複数画像 Base64 PNG/JPEG ターン、`--mmproj` 未指定時の `/v1/chat/completions`・`/v1/messages`・`/v1/responses` 全エンドポイント HTTP 400（500 禁止）、破損 Base64 および SSRF URL の fail-closed 拒否。 |
| `test_05_cli_ops_resilience.py` | `--help`/`--version`/`arch-matrix`/`env`、破損/LFS/切損 GGUF・FITQ の fail-closed、スペース＋韓国語/CJK パス、`/health` `503->200`、CORS・SSE ヘッダ、Bearer・`x-api-key` 認証、全 7 エンドポイントでの Router Mode ホットスワップ、`SIGINT`/`CTRL_BREAK_EVENT` 正常終了と VRAM チェック、`vx chat`・`vx dense chat` の不正スラッシュコマンド耐性、Windows WDDM `D:\` 分離。 |

### クイックスタート

```bash
# 任意: pytest およびクライアント SDK の導入
pip install -r requirements.txt

# 0) 標準ライブラリ単独セルフ検証（vx バイナリ・pytest 不要）
python3 verify_staging.py

# 1) Lane A: 高速 CPU Mock CI（<45秒、GPU 不要）
VX_BIN=/path/to/vx ./run_ci_mock.sh

# 2) Lane B: Linux 実機 GPU（V100 / マルチ GPU）
VX_BIN=/path/to/vx \
E2E_MOE_MODEL=/models/qwen4_35b.fitq \
E2E_DENSE_MODEL=/models/muse_glimmer.fitq \
E2E_DFLASH_PATH=/models/dflash2.gguf \
E2E_MMPROJ=/models/mmproj.gguf \
./run_live_gpu.sh
```

```powershell
# 3) Lane C: Windows 実機 GPU（RTX 3060 WDDM、一時・キャッシュはすべて D:\ に分離）
.\run_live_gpu.ps1 `
  -VxBin D:\xceed-v1\cudaxceed\build\Release\vx.exe `
  -DenseModel D:\models\muse_glimmer.fitq `
  -DflashPath D:\models\dflash2.gguf
```

### 機能マーカーおよび環境変数

- **マーカー**: `selfcheck`, `mock`, `live_gpu`, `spec_decode`, `vision`, `windows`, `router_mode`
- **主な環境変数**: `VX_BIN`, `VXD_BIN`, `E2E_LANE` (`mock|live_linux|live_windows`), `E2E_BASE_URL`, `E2E_API_KEY`, `E2E_MOE_MODEL`, `E2E_DENSE_MODEL`, `E2E_DFLASH_PATH`, `E2E_MTP_PATH`, `E2E_HY4_MODEL`, `E2E_DS41_MODEL`, `E2E_MMPROJ`, `E2E_TOK_DIR`, `E2E_ROUTER_MODELS_DIR`, `E2E_SPARKDASH_DIR`, `E2E_CTX`, `E2E_SLOTS`, `CUDA_VISIBLE_DEVICES`, `E2E_TEMP_DIR`.
