# BlackwellXceed (`sm_120a` + `sm_121a`) 하드웨어 프로필 & 전략적 양자화

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

**BlackwellXceed**는 **소비자·워크스테이션 NVIDIA Blackwell(`sm_120a`: RTX 5060–5090, RTX PRO 6000 Blackwell 96 GB)** 및 **Grace Blackwell DGX Spark GB10(`sm_121a`: ARM64, 128 GB LPDDR5X UMA, 227 GB/s)** 환경에서 CUDA 12.8+ / 13.x로 MoE 추론 성능을 극대화하기 위해 `CUDAXceed`에서 분기한 **MoE 전용** 포크입니다. *(데이터센터 `sm_100a` B200/GB200 및 `gemma4` MoE는 특화 우선순위에서 제외합니다.)*

---

## 타깃 하드웨어 기준 매트릭스

| SKU / 모드 | 아키텍처 | SM | 메모리 | 최대 대역폭 | L2 캐시 | 주요 MoE 레시피 |
|---|---|---:|---|---:|---:|---|
| **RTX 5090 32 GB** | `sm_120a` | 170 | `32 GB` GDDR7 | `1,792 GB/s` | `96 MB` | `Qwen4-35B` NVFP4/MXFP4 + `DFlash2`/`DMTP`; `Mistral 5 Nano` **`win32g-nano`** (`NVFP4+VTQ_T2`, Full-VRAM!); `2× 5090` `Flash-Next 125.7B` **`2x5090`** (`NVFP4+VTQ_T3P5`, Full-VRAM!) |
| **RTX PRO 6000 Blackwell 96 GB** | `sm_120a` | 188 | `96 GB` GDDR7 (512-bit) | `1,792 GB/s` | `128 MB` | `Flash-Next 125.7B` All-VRAM NVFP4; `Mistral 5 Nano 95B` All-VRAM; `2× PRO 6000 (192 GB)` `Mistral 5 Flash 422B` **`2xpro6000-flash`** 및 `DS4.1 552B` (`FP8 32×32 + VTQ_T3`, Full-VRAM!) |
| **RTX 5080 / 5060 Ti 16 GB** | `sm_120a` | 84 / 36 | `16 GB` GDDR7 | `960 / 448 GB/s` | `64 / 32 MB` | `Qwen4-35B` **`win16g`** (`NVFP4` Attn/GDN/Shared/Head + `VTQ_T2P5` Experts = `~11.8 GB` + `DFlash2` Full-VRAM WDDM!) |
| **RTX 5070 12 GB** | `sm_120a` | 48 | `12 GB` GDDR7 | `672 GB/s` | `48 MB` | `Qwen4-35B` **`win12g`** (`NVFP4` Attn/GDN/Shared + `VTQ_T3P5` Head + `VTQ_T2` Experts = `~9.8 GB` Full-VRAM WDDM!) |
| **DGX Spark GB10 (ARM64 UMA)** | `sm_121a` | 48 | `128 GB` LPDDR5X UMA | `227 GB/s` | `24 MB` | `Flash-Next 125.7B` **`spark-128g`** (최고 품질) 또는 **`spark-fast`** (`NVFP4+VTQ_T3` 읽기 대역폭 `-31%`); `Mistral 5 Nano` **`spark-128g-nano`** |

---

## 전략적 `NVFP4 + VTQ` 하이브리드 MoE 양자화

MoE 아키텍처에서는 **전체 파라미터의 90–96%가 희소 Routed Experts에 집중**되어 있고, 민감한 라우팅·어텐션·잠재(Latent)·공유(Shared) 경로는 **4–10%**에 불과합니다. 민감 경로를 `F32`/`Q8_0`/`NVFP4`/`MXFP8`으로 보호하면서 Routed Experts에만 `VTQ 1.0` (`2.125–3.625 bpw`, `2×R_64` FWHT + E8 트렐리스)을 선택 적용하면 VRAM 절벽으로 인한 PCIe 페이징을 원천 차단(호스트 오프로드 대비 5–10× 가속)하고 DGX Spark UMA 메모리 트래픽을 크게 줄입니다.

| 우선순위 & 모델 | 프리셋 | Router / Norms | Dense / Attn / Shared / Latent / Head | Routed Experts | VRAM 가중치 | 타깃 배포 |
|---|---|---|---|---|---:|---|
| **P1 Qwen4-35B-A3B** | `nvfp4` | `F32` / `Q8_0` | `GGML_NVFP4` (`Q8_0` head) | `GGML_NVFP4` (4.50 bpw) | `~18.5 GB` | RTX 5090 32 GB / Spark |
| **P1 Qwen4-35B-A3B** | **`win16g`** | `F32` / `Q8_0` | **`GGML_NVFP4`** | **`VTQ_T2P5`** (2.625 bpw) | **`~11.8 GB`** | **1× RTX 5060 Ti / 5080 16 GB WDDM (+DF2)** |
| **P1 Qwen4-35B-A3B** | **`win12g`** | `F32` / `Q8_0` | **`GGML_NVFP4`** (`VTQ_T3P5` head) | **`VTQ_T2`** (2.125 bpw) | **`~9.8 GB`** | **1× RTX 5070 12 GB WDDM** |
| **P2 Flash-Next 125.7B** | `spark-128g` | `F32` / `Q8_0` | `Q8_0` | `GGML_NVFP4` (4.50 bpw) | `~73.0 GB` | RTX PRO 6000 96 GB / Spark 128 GB |
| **P2 Flash-Next 125.7B** | **`2x5090`** | `F32` / `Q8_0` | **`GGML_NVFP4`** (`Q8_0` head) | **`VTQ_T3P5`** (3.625 bpw) | **`~56.7 GB`** | **2× RTX 5090 64 GB Full-VRAM** |
| **P2 Flash-Next 125.7B** | **`spark-fast`** | `F32` / `Q8_0` | **`GGML_NVFP4`** | **`VTQ_T3`** (3.125 bpw) | **`~49.1 GB`** | **DGX Spark (디코드 BW `-31%`)** |
| **P3 Mistral 5 Nano 95B** | **`win32g-nano`** | `F32` / `Q8_0` | **`GGML_NVFP4`** (`D_lat=768` 보호!) | **`VTQ_T2`** (2.125 bpw) | **`~27.1 GB`** | **1× RTX 5090 32 GB Full-VRAM** |
| **P3 Mistral 5 Flash 422B** | **`2xpro6000-flash`** | `F32` / `Q8_0` | **`MXFP8`** Latent/Attn + `NVFP4` Shared | **`VTQ_T3`** (가변 `ffn_exp_ff`) | **`~168 GB`** | **2× RTX PRO 6000 192 GB Full-VRAM** |
| **P4 DeepSeek-V4.1 552B** | Raw HF / VTQ | `F32` / `BF16` | Raw HF `FP8 E4M3 + UE8M0 32×32` | Raw HF `MXFP4_BLK32` 또는 **`VTQ_T3`** | `~154 GB` (VTQ_T3) | **2× RTX PRO 6000 192 GB (Engram 0-VRAM)** |

> **변환기**: `tools/blackwell/convert_hf_qwen4exp_blackwell.py` 및 `tools/blackwell/convert_hf_mistral5_blackwell.py`가 위 모든 프리셋, GPU `vtq_encoder` 통합, 비-QAT BF16 체크포인트용 **Constant-RMS Norm 흡수(`--absorb-norm`)**를 지원합니다.

---

## 네이티브 5세대 Blackwell 커널 아키텍처 (`0 B` 레지스터 스필)

1. **P1/P2 — Qwen4-35B-A3B & Qwen3.8-Flash-Next 125.7B (`qwen4exp`)**
   - **프리필**: `GGML_NVFP4` (`scale_vec::4X.ue4m3`), `MXFP4` (`scale_vec::2X.ue8m0`, `BID∈{0,2}`), `VX_NVFP4` (1-Term 고속 & 2-Term 잔차 정밀, `2^-4` 프리-스케일 인-CTA `pf_x4` 양자화)용 5세대 `mma.sync.aligned.kind::mxf4nvf4.block_scale` (`m16n8k64`) 및 `MXFP8`·`VTQ_T2..T5`용 **풀레이트 MXFP8 (`m16n8k32.kind::mxf8f6f4`)**.
   - **디코드 / SpecTree (`B=16` `DFlash2`/`DMTP`/`@embedded MTP`)**: 무스필 스트리밍-`x` 1-사이클 `cvt.rn.f16x2.e2m1x2` 그룹 FP4 MoE (`hc3`) 및 제로-뱅크충돌 `VtqSmemLut<VTYPE>` + `rot128_2x64_in_reg` 그룹 VTQ MoE (`k_bw_vtq_hc3_gu_swiglu_sm120` & `down`), Q8 활성 손실 없는 혼합 `FP4+VTQ` 쌍 지원.
   - **PCIe Gen5 & UMA 튜닝**: `recommended_pull_ctas_for_cc`가 RTX 5090 / PRO 6000에서 `k_pull`을 `16` CTA, 5070 Ti / 5080에서 `12`, DGX Spark GB10에서 `8`로 자동 확장(`227 GB/s` UMA 이중 차감 방지).

2. **P3 — Mistral 5 Nano (95B) & Mistral 5 Flash (422B) (`mistral5`)**
   - **Flash-422B 가변(Ragged) 전문가**: 전문가별 `blk.L.ffn_exp_ff` (`I32[n_expert]`, 비활성 전문가 `0` 스킵, 밀집 VRAM/호스트 슬랩, GPU 가변 상주 버킷팅) 완벽 지원.
   - **네이티브 FP4, MXFP8 & VTQ**: `bw_m5_try_linear`, `bw_m5_try_moe_up`, `bw_m5_try_moe_down`이 프리필에서 5세대 `m16n8k64` (FP4) 및 `m16n8k32` (MXFP8 & VTQ→MXFP8) 텐서코어, 디코드/SpecTree에서 무스필 `e2m1x2` / `VtqSmemLut`을 실행하며 `.fitq` FITQ 1.0, 7 KvModes, `kv_ram`, `LL128-F16`, `mistral5_mtp`를 그대로 유지합니다.
   - **Pack #5J / #5K-Live (`ReLU²` 정확 희소 + CPU/GPU 하이브리드)**: 실측 `80.39%` 정확 영(0)을 활용하는 Neuron-Major `MXFP4_NM` ZeroSkip(`5.1×` `W_dn` 절감), 100% Coalesced 17B 워프 타일 GPU `NM` 역전치(`gpu_vs_cpu=99.00 dB`), 4-뉴런 `cn=2..4` AVX-512 커널, 전 CCD 균등 분산 `PIN=2` 기본화, 및 `-49.1 GB` Pinned RAM 절감 `AsymT2Q2` 모드(`VTQ_T2/T2P5` + `Q2opt_g128` 잔차).
   - **Pack #5L (무손실 오프로드 인지 Native MTP, `VX_M5_OFFLOAD_SPEC=1`)**: GGML `Q8_0` LM 헤드용 경량 그룹-32 **`Q8_0 → Q4` 드래프트 쇼트리스트**(`1.61 GB → 170 MB`, Flash-422B 드래프트 HBM 읽기 `9.5×` 절감, 타깃 검증은 100% 풀 어휘 유지), 1-Pass GPU 온라인 소프트맥스 확신도(`sum_exp`, 추가 커널/동기화 0, CUDA Graph 호환) 기반 폐루프 **`OffloadSpecPolicy`**(`src/spec/offload_spec_policy.h`, 온라인 2×2 WLS 하드웨어 기울기 학습 + 무편향 Robbins-Monro 보정)로 토큰별 조기 중단 / `R=1` AR 전환 / 고확신 `d=4..6` 동적 연장, Grammar Jump 상한(`R ≤ 7`, `en_guided` 99.1 ms 콜드 스파이크 제거) 및 자유 텍스트 구간 `d=0` 허용(`ko_guided` 역전 해소), RaggedLRU 검증 캐시 오염 차단을 구현합니다.

3. **P4 — DeepSeek-V4.1-Flash-1214 (552B) (`ds41`)**
   - **Dense / Attn / Shared / LM-Head (`FP8 E4M3 + UE8M0 32×32`)**: 풀레이트 5세대 `m16n8k32.kind::mxf8f6f4.scale_vec::1X` 프리필 + 1-사이클 `cvt.rn.f16x2.e4m3x2` 디코드/SpecTree + 무스필 융합 Shared Gate+Up+Clamped-SwiGLU.
   - **384 Routed + 128 DSpark 전문가**:
     - Raw HF `MXFP4_BLK32`: 5세대 `m16n8k64.scale_vec::2X.ue8m0` 프리필 + 무스필 1-사이클 `e2m1x2` 디코드/SpecTree (Volta의 4회 Q8/Q14 런치 대비 2회).
     - `VTQ 1.0` QP (`VTQ_T2..T5`): DS4.1 `[M=8 × K=128]` Quadpair 슈퍼타일 위에서 직접 구동되는 풀레이트 5세대 `m16n8k32.mxf8f6f4` MXFP8 TC 프리필(`k_bw_ds41_vtq_qp_mxfp8_gu/down_sm120`, 15.7 KiB SMEM, 0 스필).
   - **Pack #DS5 (무손실 오프로드 인지 TreeSpark + 무-`tail_sync` GPU-Cold, `VXDS_OFFLOAD_SPEC=1`)**: GPU가 이미 계산한 누적 `st->log_prob[u]`(+64 B 기존 Pinned D2H, 추가 동기화 0)를 내보내 분기형 `TreeSpark` 트리와 선형 체인 모두에 정확한 위상 최우선 **`OffloadSpecPolicy::prune_tree`**를 적용(`en_prose` `0.95×` 과다 드래프트 역전 제거 및 선형 축소 시 Suffix/Grammar Jump 자동 해금), `run_deferred_gpu_cold()`의 레이어별 블로킹 `cudaStreamSynchronize(h2d_stream_)`을 레이어 간 비동기 더블버퍼 스테이징으로 대체(`40L`당 `~18–20 ms` 정체 제거, AR·투기 공통 가속), 저상주 S3-FIFO VRAM 승격을 확정 커밋 루트 행 `m == 0`으로 한정합니다.

---

## 환경 변수 토글

| 변수 | 기본값 | 용도 |
|---|---:|---|
| `VX_BW_FP4_PF` | `1` | Blackwell 5세대 FP4 프리필 GEMM 활성/비활성 (`qwen4exp`) |
| `VX_BW_FP4_HC3` | `1` | Blackwell 네이티브 FP4 / VTQ 그룹 MoE 디코드 (`hc3`) 활성/비활성 |
| `VX_BW_VTQ_MXFP8_PF` | `1` | Blackwell 풀레이트 MXFP8 `VTQ 1.0` 프리필 활성/비활성 |
| `VX_BW_M5_FP4` | `1` | Blackwell 네이티브 FP4/MXFP8/VTQ Mistral 5 리니어 & Latent MoE 활성/비활성 |
| `VX_BW_DS41` | `1` | Blackwell 네이티브 MXFP8, MXFP4 & VTQ-MXFP8 DeepSeek-V4.1 커널 활성/비활성 |
| `VX_M5_NM_DOWN` | `0` | Pack #5J-A / #5K-Live: Neuron-Major `MXFP4_NM` 정확 `ReLU²` ZeroSkip (`80.39%` 정확 영(0), `W_dn` DDR5 트래픽 `5.1×` 절감; MTP/C16 및 대역폭 제한 CPU에서 우세) |
| `VX_M5_ASYM_T2Q2` | `0` | Pack #5J-B: 비대칭 `VTQ_T2/T2P5` (`VX_M5_ASYM_UP_TIER=t2\|t2p5`) + `Q2opt_g128` 활성 뉴런 잔차 (`VX_M5_UP_RES_PCT=15`) + `MXFP4_NM` (Flash-422B Pinned RAM `-49.1 GB`) |
| `VX_M5_CPU_PIN` | `auto` (서버 `2` / 하이브리드 `1`) | CPU MoE 스레드 피닝 (`2`: 전 CCD/NUMA 균등 분산, `1`: 밀집 배치, `0`: OS 스케줄러) |
| `VX_M5_SPARSITY_PROF` | `0` | 정확 `ReLU²` 영(0) 비율, `W_dn` 스킵률, `Q2opt` 보정률 실측 로깅 |
| `VX_M5_OFFLOAD_SPEC` | `1` | Pack #5L: Mistral 5 MTP 폐루프 `OffloadSpecPolicy` (무동기화 GPU 소프트맥스 조기중단/연장, Grammar Jump/Suffix 오프로드 상한, 산문 `d=0` 전환; `0` 비활성; `exact`/`reproducible` 자동 비활성) |
| `VXDS_OFFLOAD_SPEC` | `1` | Pack #DS5: DeepSeek-V4.1 폐루프 `OffloadSpecPolicy` 정확한 `TreeSpark` `log_prob` 가지치기 및 Suffix/Grammar 오프로드 상한 (`0` 비활성; 명시적 `VXDS_DSPARK_MIN_DRAFT`/`MIN_CONF` 지정 시 자동 양보) |
