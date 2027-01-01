# CUDAXceed v1.2.4 릴리즈 노트 — 5개 도메인 전방위 실사용 버그 51건 일괄 수정 (P0 6 · P1 26 · P2 19)

<p align="center">
  <a href="RELEASE_NOTES_v1.2.4.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.4.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="RELEASE_NOTES_v1.2.4.ja.md">日本語</a>
</p>

**CUDAXceed v1.2.4**는 `v1.2.3` 대상 5개 도메인 전방위 감사에서 소스로 교차 검증된 **총 51건의 실사용 버그(P0 6건 · P1 26건 · P2 19건)**를 코어 GPU·프리필·PLE/KV-RAM·서빙/HTTP/CLI·DeepSeek 4.1·Gemma 4·Mistral 5·HY4·Dense/VLM·12개 포크 패키징 전반에 걸쳐 일괄 수정한 안정화 릴리즈입니다.

---

## 1. 치명 결함 수정 (P0 — 6건)

1. **멀티-GPU TP+EP `--mode exact` (`w.exp_tp`) 프리필 GPU OOB 및 FITQ 크래시 (`src/prefill/pf_engine.cuh`)**:
   - Gate/Up·SiLU/prep·Down·`pf_kcheck` 전 구간에 `eff_ff = (w.exp_ff > 0) ? w.exp_ff : D.ff` 및 `ep_slice_lo(l)`/`ep_slice_hi(l)`를 적용하고 `all_layers_fitq()`에 `!lw.exp_tp` 가드를 추가해 멀티-GPU TP+EP `--mode exact` / `VX_TP_EXPERT_TP=1`에서의 `tp_world×` GPU OOB 및 워크스페이스 크래시를 제거했습니다.
2. **DeepSeek 4.1 Serial-PP 분할 `lm_head` (`pp_sharded_head_`) GPU OOB (`src/ds41/ds41_engine.cu`)**:
   - `forward_single_node()`(`try_gpu_verify_cb` 가드 포함)와 `run_super_chunk_prefill()`에 `run_pp_sharded_lm_head_eval()` 분기를 추가해 분할 할당된 `term.d_lm_head`/`term.d_logits` 경계 밖 전체 어휘 읽기·쓰기를 차단했습니다.
3. **DeepSeek 4.1 FITQ 2.0 `k_ds41f2_mhc_pre` 20-CTA 전역 메모리 데이터 레이스 (`src/ds41/ds41_fitq2_engine.cu`)**:
   - 20회 4×4 Sinkhorn 정규화를 스레드 로컬 레지스터로 옮기고 전역 `post_out`/`comb_out` 기록을 `blockIdx.x == 0 && threadIdx.x == 0`으로 제한했습니다.
4. **DeepSeek 4.1 FITQ 2.0 `k_ds41f2_mhc_pre` 필수 `rsqrt(mean(h^2)+eps)` 정규화 누락 (`src/ds41/ds41_fitq2_engine.cu`)**:
   - `4 * dim` 전체에 대한 1-CTA `k_ds41f2_mhc_rsqrt` 커널을 추가하고 정본 `ds41_kernels.cu`와 동일하게 `hc_mix[i] * rsqrt_val * sc + hc_base[i]`를 적용했습니다.
5. **Dense `JsonSchemaGrammar::allowed_bitset()` 힙 Use-After-Free (`src/dense/spec/json_grammar.{h,cpp}`, `speculative.cpp`, `batch_scheduler.cpp`)**:
   - `mask_cache_`를 `std::shared_ptr<const std::vector<uint64_t>>`로 전환하고 `allowed_bitset_shared()`를 추가해 4,096 엔트리 도달로 `mask_cache_.clear()`가 발생해도 추측 검증 중 비트셋 수명이 안전하게 유지되도록 수정했습니다.
6. **Dense GGUF TP=2/4 (`tp2_engine.cu`) 멀티모달 Vision KV `mm_tag=0` 교차 오염 (`src/dense/engine/tp2_engine.cu`)**:
   - `slot_had_mm != 0`일 때 `commit_slot_kv_tokens()`가 `<image_pad>` 블록을 `mm_tag=0`으로 봉인·중복 제거하지 않도록 차단하고, SWA·비-SWA VLM 모두에서 `prepare_slot_prefix()`/`can_reuse_slot_kv_prefix()` 격리를 보강했습니다.

---

## 2. 고영향 실사용 버그 수정 (P1 — 26건)

### 2.1 `v1.2.3` PLE · `KvTier::Ram` · 멀티-GPU · 코어 프리필/디코드
- **멀티슬롯 `vx serve` 고정 `--ctx` + `KvTier::Ram` RAM 0페이지 수정 (`src/gpu/kv_page_pool.h`, `src/gpu/engine_impl.cuh`)**: 순수 수학 플래너 `plan_kv_ram_overflow()`를 추가해 `usable_pages`를 단일 슬롯 `D.max_pages`가 아닌 멀티슬롯 `target_total_pages`와 비교하도록 고쳐 `fit.slots * fit.vram_ctx >= ctx`에서도 오버플로 RAM 페이지가 정상 할당되고 단일 슬롯 부족 fail-closed는 유지되도록 했습니다.
- **Windows IOCP `PleTier` 단명 스레드 영구 `-995`(`ERROR_OPERATION_ABORTED`) 수정 (`src/tier/ssd_io.{h,cpp}`, `src/tier/ple_tier.{h,cpp}`)**: Windows IOCP에서 백그라운드 `wanted_`/`qbg_` `ReadFile` 제출을 상주 `PleTier::loop()` 스레드로 한정해 단명 프리필 스레드 종료 시 `IoCancelThreadIo()`가 진행 중 프리페치를 취소하지 못하게 차단했습니다.
- **TP+EP rank 0 `mapped(auto)` + `--ple-lock` 피어 전파 (`src/gpu/engine.{h,api.cuh}`, `src/multi/multi_engine.cpp`)**: rank 0이 매핑 상주로 결정된 경우 피어 랭크에도 매핑 모드를 전파해 `mlock()`으로 인한 `MemAvailable` 감소로 `K-1`개 미공유 `PleTier`가 중복 생성되는 문제를 해결했습니다.
- **`vx-spec` 단독 `--kv-ram` 3-상태 파싱 (`src/spec/vx_spec_main.cpp`)**: `vx::cli::norm_tri_auto01`로 `vx serve`/`vx run`과 파싱 동작을 통일했습니다.
- **기본 `--kv q4` 1-bit QJL 프리필 QSA 우회 수정 (`src/prefill/pf_engine.cuh`)**: 모든 비-QJL QSA 프리필 분기를 `!has_q4_qjl`로 게이팅해 프리필·디코드 간 QJL 잔차 보정 정합성을 복구했습니다.
- **Ampere+ 디코드 LoRA 패스트 패스 가드 (`src/gpu/engine_impl.cuh`)**: `step_moe_shared_combine()`(`ffn_down_shexp`) 및 `hc_q4k_up_mix`(Q4_K `hc_*_up`)에 `lora_slot < 0` 가드를 추가했습니다.
- **`--opt-in gdn-fp16` `tier::state_out`/`state_in` 동기화 (`src/tier/engine_track.cuh`)**: 상태 스냅샷 저장·복원 전후 `P.gdn_state_f16 <-> P.gdn_state` 변환 커널을 연동했습니다.
- **`VX_PF_MOE_ZEROSYNC=0` 짧은 프롬프트 FITQ 프리필 크래시 (`src/prefill/host_plan.h`, `src/prefill/tpep_pf_ops.cu`)**: `fitq_imma_ws` 및 `pf_ampere_fitq_imma_env_enabled()`를 `VX_PF_MOE_ZEROSYNC != 0`에 연동했습니다.

### 2.2 서빙 HTTP · 보안 · 프로토콜 · CLI
- **Chunked HTTP 원격 이미지 `size_t` 오버플로 DoS 차단 (`src/serve/remote_image.cpp`)**: `read_exact()`, chunked 디코딩, EOF 읽기 루프의 모든 덧셈 상한 검사를 오버플로 안전 뺄셈 검사로 교체했습니다.
- **동적 `POST /v1/lora` 로드 후 핫스왑 롤백 영구 503 수정 (`src/serve/cli.cpp`)**: 스왑 실패 롤백 시 `prev_lora`에서 `rollback_args.opt["lora"]`를 직접 재구성하도록 수정했습니다.
- **`HttpServer::acquire_api_for_request` 선행 JSON 파싱 DoS 차단 (`src/serve/http_server.cpp`)**: 단일 모델 모드(`catalog.empty()`)에서는 본문 파싱을 생략하고, 라우터 모드에서는 `check_json_nesting_depth()` 및 유계 SAX `"model"` 추출기로 전환했습니다.
- **DS4.1 및 HY4 CLI 플래그 일괄 등록 (`src/serve/cli.cpp`, `src/cli/vx_main.cpp`, `src/hy4/hy4_backend.cpp`)**: `--vision`, `--ced-min`, `--tail-skip`, `--tail-skip-renorm`, `--w2-q8`, `--engram`, `--no-engram`, `--dfly`, `--no-draft`, `--draft-depth`, `--gpus`, `--cpu-threads`, `--max-tokens`, `--n`을 등록하고 HY4 `vx run`에서 `--raw`·`--no-think`를 반영했습니다.

### 2.3 Gemma 4 · Mistral 5 · HY4 · 로더 · Dense/VLM
- **Gemma 4 MoE (`src/gemma4/gemma4_engine.cu`)**: GGUF MoE 멀티웨이브 핀드 메타데이터 H2D 이벤트 동기화를 추가하고, 멀티-GPU 비전(`world > 1`)에서 각 랭크 자신의 디바이스·스트림에 `rc.h2d_img_done`을 기록·대기하도록 수정했습니다.
- **Mistral 5 `vtq_mod` (`src/mistral5/vtq_mod/`)**: DSA `scores_stride`(`cfg.max_context`)를 플랫 `kv_view.max_ctx`에서 분리해 `d_idx_scores` GPU OOB를 차단하고, `ensure_kv_pages` 및 MTP 실행 완료 후에만 `SlotMeta::mtp_draft_pos`/`mtp_kv_pos`를 갱신하며, `allocate_all_ranks_kv_cache()`에 `--kv-ram-gb`/`VX_KV_RAM_GB` 상한을 연결했습니다.
- **HY4 (`src/hy4/hy4_engine.{h,cu}`, `src/hy4/hy4_backend.cpp`)**: 멀티-GPU V100 `sharded_lm_head_ok_`에서 GPU temp verify를 비활성화하고, 전역 `last_h_t_dev_`를 슬롯별 `slot_last_h_t_dev_[slot]`로 교체했으며, DFly `want_k`를 `hard_max_draft`, `max_tokens_rem - 1`, `max_context - start_pos - 1`로 클램프했습니다.
- **DS4.1 로더 (`src/ds41/vxds_format.cpp`)**: `.vxds`/`.gguf`/`.safetensors` 전체 오프셋·크기·형상 연산에 `u64_add_in_bounds` 및 `u64_mul_checked`를 적용했습니다.
- **Dense/VLM (`src/dense/`)**: `Tokenizer::encode()`에 `std::optional<bool> add_bos_override`를 적용해 명시적 `false` 시 `<bos>`를 억제하고, `PipelineEngineBackend::extract_embedding()` `max_batch`/`max_context` 및 `ensure_capacity()` 실패 검증을 추가했으며, `fitq_dense_model.cpp` 전 구간을 null-안전 JSON 헬퍼로 교체하고 GGUF TP=2/4(`tp2_engine.cu`)에 Gemma 4 양방향 비전 어텐션(`d_vision_block_id`)과 청크 경계 정렬을 이식했습니다.

---

## 3. 경계 안정화 및 패키징 수정 (P2 — 19건)

- `MoeStage::before_launch` vs `pre_loop` `Scheduler::rb_` 데이터 레이스(`PreJob::baked_rb`), `vx stage-plan` `--ple-map`/`VX_PLE_RAM_GB`/`--kv-ram` 충돌 검증, `VX_PLE_DIRECT`/`--ple-ram-gb auto`/`--kv-ram-gb auto` CLI > Env 우선순위, `PleTier::ht_find()` `-1` 센티넬 순서 및 `MultiEngine::io_report()` 공유 PLE 텔레메트리 수정.
- `vx run` Dense 자동 라우팅 플래그 스캐너, `vx plan` `--devices`/`--kv-mode`/`--max-slots`, `POST /v1/models/swap`·`vx ctl swap` 디렉터리/번들 탐색 및 `--ctx auto`, `DenseBackend::lora_json()`·`--paged-kv-tokens`, Qwen4 XML `strict:true` 툴콜 `const` 및 폴백, `vx bench <dir>` 번들 탐색, 원격 `vx chat --url` 페널티/추론 예산 전달 수정.
- Mistral 5 `run_trunk_chunk` 비-엔트리 `pp_multi` null `d_emb` 가드, HY4 `io_uring` `intra` 오프셋 short-read 검사, `ModelFiles::open` 직접 `fitq_manifest.json` 경로 지원, Gemma 4·Mistral 5·DS4.1 `--dsampler 0` 연동 수정.
- `TuringXceed-Dense` `arch-matrix` Turing `sm_75` 표기 분리, `scripts/export_fork.py` MoE `docs/CLI_AND_ENV.md`·`docs/RELEASE_NOTES_v*.md`·48개 포크 README 버전 동기화, `scripts/install.ps1` User-Agent(`1.2.4`), Linux CUDA 릴리즈 `-DCMAKE_SHARED_LINKER_FLAGS="-static-libstdc++ -static-libgcc"` + `lib*.so` 이식성 검증, Dense `vision::decode_image_bytes()` `stbi_info_from_memory()` 디컴프레션 폭탄 상한 적용.

---

## 4. 빌드 및 회귀 검증 매트릭스

| 검증 대상 | 하드웨어 / 툴체인 | 검증 결과 |
| :--- | :--- | :--- |
| **Linux GCC 13 Host (`-DVX_CUDA=OFF -DVX_WERROR=ON`)** | `epyc-server` GCC 13 | 경고 `0`, **CTest `41/41` PASS**, `vx-realworld-hardening-fixture` 스위트 #1–#13(**`209/209`** 검증) PASS, `test_export_fork.py` **`12/12` 포크 PASS** |
| **Windows MSVC 19.44 Host (`-DVX_CUDA=OFF -DVX_WERROR=ON`)** | Windows x64 MSVC 19.44 `/W4 /WX` | 경고 `0`, `vx-realworld-hardening-fixture`(**`209/209`**), `vx-plan-fixture`, `vx-close-fixture`(`1,803/1,803`), `vx-serve-protocol-fixture`, `axd-host-tests` PASS |
| **Volta CUDA 12.9 (`-DVX_CUDA=ON -DVX_WERROR=ON -DCMAKE_CUDA_ARCHITECTURES=70`)** | `epyc-server` CUDA 12.9 | 클린 빌드(경고 `0`), `vx` + `vx-realworld-hardening-fixture`(**`209/209`**) PASS |
| **12-포크 버전 동기화** | `scripts/export_fork.py` + `tests/test_export_fork.py` | `CMakeLists.txt`, `src/core/version.h`, `scripts/{vx_pull,export_fork}.py`, `scripts/install.ps1`, `docker-ghcr.yml`, 12개 `fork/profiles/*.cmake` 전체 `1.2.4` 일치 |
