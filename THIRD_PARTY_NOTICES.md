# Third-party notices

VoltaXceed is MIT-licensed (see `LICENSE`). It includes or adapts the following third-party material.

## ggml & llama.cpp

- **`src/quant/ggml_tables.h` & `src/offload/e2cpu/vx_iq_tables.hpp`**:
  - Lookup grids and sign tables copied verbatim from ggml's `ggml-common.h` (MIT License).
  - Upstream: https://github.com/ggml-org/ggml (commit `3cf03257f219afbe7334045ff7c6a06ac68c627d`).
- **`src/quant/dequant.cpp` & `src/spec/drafter_file.cpp`** (MIT License; ggml `ggml-quants.c`, commit `3cf03257f219afbe7334045ff7c6a06ac68c627d`):
  - `src/quant/dequant.cpp`: Implements block dequantization routines matching the GGUF format specifications in `ggml-quants.c`.
  - `src/spec/drafter_file.cpp`: Adapts `quantize_row_q8_0_ref`, `quantize_row_iq4_nl_impl`, and `quantize_row_q4_K_ref` / `make_qkx2_quants`.
- **`src/spec/sampler.h` & `src/spec/sampler.cpp` (`apply_dry`)**:
  - Adapts DRY (Don't Repeat Yourself) n-gram repetition penalty parameters and suffix-match algorithm from llama.cpp's `src/llama-sampling.cpp`.
  - Upstream: https://github.com/ggml-org/llama.cpp (Copyright (c) 2023-2026 Georgi Gerganov and the ggml authors, MIT License).
- **`src/kern/pf_gemm.cuh` (`pf_tab16`)**:
  - Adapts `get_int_from_table_16` from llama.cpp's `ggml/src/ggml-cuda/vecdotq.cuh` (https://github.com/ggml-org/llama.cpp), under the same MIT License:

```text
MIT License

Copyright (c) 2023-2026 Georgi Gerganov and the ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Strata

Some kernels and functions are adapted from Strata (https://github.com/Niko1221/Strata; commit `8183c6b67162340c09b67360860177c577a65f2e`).

Each adapted piece is marked at its definition with its Strata source file and function, including:

- **INT8 KV Cache (`src/kern/kv_q8.cuh`)**:
  - Group-64 `fp16` scale and symmetric `[-127, 127]` code layout adapted from `include/strata/kernels/kv_q8.hpp` and `src/kernels/cuda/kv_q8.cu` (`commit 8183c6b6`).
- **CUDA Runtime Env (`src/platform/platform.h`, `src/platform/platform_common.cpp`)**:
  - `ensure_cuda_runtime_env` adapted from `src/apps/generate.cpp` (`commit 8183c6b6`).
  - Opt-in `CUDA_MODULE_LOADING=EAGER` when `VX_CUDA_EAGER_LOAD=1` and `CUDA_MODULE_LOADING` is unset, plus an always-on host `CUDA_LAUNCH_BLOCKING=1` diagnostic warning.
- **Offload Scheduling & Tail-Skip** (`commit 8183c6b6`):
  - Core scheduler files: `src/offload/sched.h`, `src/offload/sched.cpp`, `src/offload/moe_stage.h`.
  - Stage & tracking files: `src/offload/moe_stage_host.cuh`, `src/offload/engine_track.cuh`, `src/offload/s3_registry.cpp`.
  - `SplitPolicy::Strata` PCIe/CPU miss-share rule adapted from `src/program/generate.cpp` (`PcieAuto` / `expert_source.cpp`).
  - Cold-expert rank `>= 7` tail-skip rule (`STRATA_ROUTE_TAIL_SKIP` / `s3_tail_skip`).
- **GDN Stream Fork & Spec/Verify Kernel Shapes** (`commit 8183c6b6`):
  - Files: `src/gpu/engine.cu`, `src/kern/ops.cuh`, `src/spec/spec_engine.h`, `src/spec/spec_drafter_kernels.cuh`, `src/spec/tree_ops.cuh`.
  - Kernels: `gdn_conv`, `gdn_step`, `moe_plan`, `argmax`, `stamp`, `tree_gdn_conv`, `tree_gdn_step`, `tree_moe_plan`, `commit_gdn`.
  - Adapted from `verify_kernels.cu` (`gdn_conv_l2_multi`, `gdn_step_split`, `resident_plan_par`, `argmax_rows_kernel`, `gpu_stamp_kernel`).
- **GEMV, Dense & Expert Helpers** (`commit 8183c6b6`):
  - Core GEMV/dense files: `src/kern/gemv.cuh`, `src/kern/dense_gemv.cuh`, `src/kern/dense_gdn_input.cuh`, `src/kern/dense_register.h`.
  - TC2 & HC3 files: `src/kern/dense_tc2.cuh`, `src/kern/dense_tc2_16816.cuh`, `src/kern/dense_tc2_dispatch.cuh`, `src/kern/hc3_expert.cuh`.
  - Warp-per-row GEMV shape (`native_q6_k_mmvq_kernel`), s-ordered split tail, and power-of-two activation scale.
  - Expert helpers: `q8_1_finite`, `iq_kernels`, and `swiglu_q8_1_entries_kernel`.
- **Prefill GEMM, Indexer & Prompt QSA** (`commit 8183c6b6`):
  - Files: `src/kern/pf_gemm.cuh`, `src/kern/pf_idx.cuh`, `src/kern/pf_ops.cuh`, `src/prefill/pf_engine.cuh`.
  - Register-decode prefill GEMM technique, tensor-core indexer error-bound lineage, and prompt QSA attention on `mma.m8n8k4`.
- **Pinned Memory & Tokenizer** (`commit 8183c6b6`):
  - `src/tier/pinned.cpp`: `should_use_madv_hugepage` adapted from `src/core/pinned.cu`.
  - `src/serve/tokenizer.h` & `src/serve/tokenizer.cpp`: BPE merge order, byte-level mapping, and special-token matching adapted from `tools/strata_tokenizer.py`.

They are used under the MIT License:

```text
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Serving & Tokenizer Layer (`src/serve/`, `third_party/`)

The serving layer (OpenAI-compatible API, chat template, structured output, tokenizer) uses the following MIT-licensed code.

Vendored copies live in `third_party/` with their `LICENSE` file and a `SOURCE.txt` (origin, commit, and changes):

- **nlohmann/json 3.12.0** (`third_party/nlohmann/`):
  - Copyright (c) 2013-2025 Niels Lohmann, MIT (`third_party/nlohmann/LICENSE`).
  - From llama.cpp's `vendor/nlohmann` (`anyei/llamacpp-v100` `d6c02899`). Unchanged.
- **stb_image.h 2.30** (`third_party/stb/`):
  - Copyright (c) 2017 Sean Barrett, dual-licensed Public Domain / MIT (`third_party/stb/LICENSE`).
  - Used unchanged in `src/serve/ds41_backend.cpp` for in-memory image header validation (`stbi_info_from_memory`) and RGB decoding (`stbi_load_from_memory`).
- **minja** (`third_party/minja/`):
  - Copyright 2024 Google LLC, MIT (`third_party/minja/LICENSE`).
  - From llama.cpp's `vendor/minja` (via `lshAlgorithm/MoE-SpAc` `77bb9cf1`).
  - Changes (listed in `third_party/minja/SOURCE.txt`):
    - Added the `is undefined` test (used by the Qwen3.8 chat template).
    - Memory-safety, render work-budget, and hardening fixes.
- **cpp-httplib 0.51.0** (`third_party/httplib/`):
  - Copyright (c) 2017 yhirose, MIT (`third_party/httplib/LICENSE`).
  - From llama.cpp's `vendor/cpp-httplib` (`anyei/llamacpp-v100` `d6c02899`).
  - Changes (detailed in `third_party/httplib/SOURCE.txt`):
    - **Body draining**: Bounded `<= 64 KiB` / 50 ms unread-body draining on closing and keep-alive paths (`Stream::set_max_read_timeout`).
    - **Header deadline**: Monotonic total pre-auth header deadline (`Server::set_header_read_timeout`, default 10 s, returning 408 on timeout).
    - **Lengthless bodies**: RFC 9112 §6.3 zero-length body handling when neither `Content-Length` nor `Transfer-Encoding` is present.
    - **Pipelining & lifecycle**: Per-connection `SocketStream` reuse for HTTP/1.1 pipelining and shutdown-safe `keep_alive()` / `process_server_socket()`.
    - **Request smuggling defense**: Rejects malformed `Content-Length`, ambiguous/stacked/non-chunked `Transfer-Encoding`, and non-zero `Content-Length` + `Transfer-Encoding`.
    - **Chunked keep-alive close**: Closes keep-alive when `Content-Length: 0` accompanies chunked `Transfer-Encoding`.
    - **Responses & Range**: Omits `Content-Length: 0` on 1xx/204 responses, returns 400 on failed lengthless body reads, and uses overflow-safe `Range` parsing.
    - **100-continue**: Case-insensitive HTTP/1.1+ `Expect: 100-continue` via `write_data()` (`length <= 0` guard), without 417 fallthrough or sending 100 to HTTP/1.0.
    - **Connection & routing**: Case-insensitive multi-header `Connection` token handling and single-invocation WebSocket `pre_routing_handler_`.
    - **Chunked validation**: Strict CRLF/chunk-ext/trailer validation in chunked decoding.
    - **WebSocket hardening**: Hardened partial read/write loops, pre-append continuation size check, and race-free pong-timeout teardown.
    - **Socket & Win32 safety**: Atomic `svr_sock_` close in `Server::stop()` / `listen_internal()`, plus `_WIN32` (including `_WIN64`) `INT_MAX` write clamping in `SocketStream::write()`.
- **llama.cpp** (`third_party/llama/`):
  - Copyright (c) 2023-2026 The ggml authors, MIT (`third_party/llama/LICENSE`), from `anyei/llamacpp-v100` `d6c02899`.
  - `unicode-data.cpp/.h`: Unchanged.
  - `vx_gbnf.cpp/.h`: Adapted from `src/llama-grammar.cpp` (GBNF parser and stack matcher, without vocabulary/sampler coupling; changes listed in `vx_gbnf.h`).
  - `vx_json_schema_to_grammar.cpp/.h`: Adapted from `common/json-schema-to-grammar.cpp` (changes listed in `vx_json_schema_to_grammar.cpp`).
  - Pristine copies of the two originals are kept next to them for comparison.
  - `src/serve/tokenizer.cpp`: Follows `src/unicode.cpp`'s `qwen35` and `tekken` / `tekken-num3` (Tekken v15) pre-tokenizers.
- **Strata** (see the Strata section above for the license text):
  - `src/serve/tokenizer.cpp`: Follows `tools/strata_tokenizer.py` (BPE order, special-token rules, byte mapping) and was checked against it (0 mismatches).
  - `src/platform/platform_common.cpp` (`ensure_cuda_runtime_env`): Adapts `src/apps/generate.cpp`:
    - Sets `CUDA_MODULE_LOADING=EAGER` on opt-in `VX_CUDA_EAGER_LOAD=1` when `CUDA_MODULE_LOADING` is unset, plus an always-on host `CUDA_LAUNCH_BLOCKING=1` diagnostic warning.
  - `src/tier/pinned.cpp` (`should_use_madv_hugepage`, adapted from `src/core/pinned.cu`):
    - Advises `MADV_HUGEPAGE` by default (`VX_THP=1` or unset) and disables `MADV_HUGEPAGE` via `VX_THP=0`.
    - Under `VX_THP=auto`, checks Linux `/sys/kernel/mm/transparent_hugepage/enabled` and `/proc/buddyinfo` contiguous-2-MiB blocks.

## DFlash2 Architectural Reference

- **`src/spec/dflash2_engine.cuh` & `src/spec/dflash2_cuda.cu`**:
  - Clean-room C++/CUDA implementations following the public 5-layer block-diffusion drafter architecture specification (`z-lab/dflash/dflash/model.py`).
  - Covers multi-layer hidden-state fusion (`fc` + `hidden_norm`), bidirectional cross-attention KV conditioning, and parallel block-16 drafting.
  - No upstream source code is copied.

## cpp-httplib

`third_party/httplib/httplib.h` and `third_party/httplib/httplib.cpp` (`cpp-httplib` 0.51.0, https://github.com/yhirose/cpp-httplib) are included under the MIT License:

```text
The MIT License (MIT)

Copyright (c) 2017 yhirose

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## nlohmann/json

`third_party/nlohmann/json.hpp` (`nlohmann/json` 3.12.0, https://github.com/nlohmann/json) is included under the MIT License:

```text
MIT License

Copyright (c) 2013-2025 Niels Lohmann

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## minja

`third_party/minja/` (`minja`, https://github.com/google/minja) is included under the MIT License:

```text
MIT License

Copyright 2024 Google LLC

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## BASALT

Deployment safety and serving admission ideas are adapted from BASALT under the MIT License:

- **Upstream**: https://github.com/jesdga95/basalt (commit `588a4776ed4816aad7f825b754065e045c033b0f`).
- **Files**: `src/serve/sched.cpp`, `src/serve/openai.cpp`, `src/serve/cli.cpp`, `src/spec/sampler.cpp`.
- **Adapted Controls**:
  - Queue & memory guards: `--max-queue`, `--queue-timeout-s`, `--ram-guard-gb`.
  - Decoding & grammar guards: `--max-think-tokens` / `reasoning_budget_tokens`, `--repeat-stop`, and optional `VX_STRICT_GRAMMAR_MASK=0` fallback.

```text
MIT License

Copyright (c) 2026 Jesús Gulfo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## GeulPUv2

Algorithmic structure and safety ideas (no verbatim source code copied) are adapted from GeulPUv2 (https://github.com/wwoosshh/GeulPUv2; commit `9680de93`, MIT License):

- `src/spec/qsa_tree_fast.cuh`: Shared-prefix KV tile reuse across consecutive request rows (`커널/생성줄128.gl`).
- `src/spec/dsampler.h`, `src/spec/tree.cpp`, `src/spec/engine_track.cuh` (`엔진/추론기.gl`):
  - Excludes special/control tokens (`id >= 248044`) from relaxed speculative verification (`R > 0`) and filters non-finite draft logits (`zt`).
- `src/spec/sampler.cpp`: Grammar mask exhaustion fallback guard when all finite tokens are masked out (`commit 9680de93`, alongside BASALT `src/AirLLM/guard.cpp`).

```text
MIT License

Copyright (c) 2026 wwoosshh

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## FreeToken

The hybrid CPU/PCIe water-filling split formula is adapted from FreeToken under the Apache License, Version 2.0 (see the full `Apache License, Version 2.0` text below):

- **Formula**: `SplitPolicy::FreeToken` `q*` split ratio and host DRAM bandwidth contention term `B_H - B_P`.
- **Files**: `src/offload/sched.h`, `src/offload/sched.cpp`, `src/offload/engine_track.cuh`, `src/offload/s3_registry.cpp`.
- **Upstream**: https://github.com/FlashML-org/FreeToken (`python/freetoken/engine/engine.py`, `_resolve_hybrid_fetch`, commit `32056cf4`).
- **Copyright**: Copyright 2026 FreeToken Authors, Apache License, Version 2.0.

## Apache-2.0 Attributions & Clean-Room Algorithms

- **Hugging Face Transformers** (`src/ref/ref_model.cpp`, `src/gpu/engine.cu`):
  - CPU FP32 reference forward pass follows the mathematical specification of `qwen4_exp` from Hugging Face `transformers`.
  - Upstream: https://github.com/huggingface/transformers (commit `50e35cc0`, Apache License 2.0, Copyright 2024 The Qwen team, Alibaba Group and The HuggingFace Inc. team).
- **vLLM** (`src/spec/spec_engine.h`, `src/serve/backend.h`):
  - Joint `4 x H` MTP hidden-state RMSNorm convention (`mtp_joint_norm`, matching `vllm/model_executor/models/*_mtp.py`).
  - OpenAI-compatible repetition/presence/frequency penalty semantics.
  - Upstream: https://github.com/vllm-project/vllm (Apache License 2.0, Copyright 2023-2026 The vLLM team and contributors to the vLLM project).
- **FreeToken** (`src/offload/sched.h`, `src/offload/sched.cpp`, `src/offload/engine_track.cuh`, `src/offload/s3_registry.cpp`):
  - See the `## FreeToken` section above (`python/freetoken/engine/engine.py` `_resolve_hybrid_fetch`, commit `32056cf4`).
  - Upstream: https://github.com/FlashML-org/FreeToken (Copyright 2026 FreeToken Authors, Apache License 2.0).
- **KTransformers** (`src/ref/ref_model.h`, `src/ref/ref_model.cpp`):
  - Reference-evaluator expert deferral rule (`defer_n` lowest-ranked non-resident experts added to the next layer).
  - Follows the `max_deferred_experts_per_token` concept in KTransformers `kt-kernel` (`python/experts_base.py`).
  - Upstream: https://github.com/kvcache-ai/ktransformers (commit `a694e718`, Copyright (c) 2024 KVCache.AI, Apache License 2.0).
- **VTQ 1.0 (Volta Tensor Quant)** (`src/quant/vtq.h`, `src/kern/vtq_*.cuh`, `src/mistral5/mistral5_vtq.cuh`):
  - Block layout, quadpair codebooks, and reference decoder conform to VTQ 1.0.
  - Upstream: https://github.com/wjsghk7664/VTQ (Copyright 2026 VTQ Contributors, Apache License 2.0).
- **FITQ 1.0** (`src/quant/fitq.h`, `src/kern/fitq_*.cuh`):
  - Block descriptors, FWHT-128 Hadamard transform, and trellis codebooks conform to the FITQ 1.0 format specification.
  - Reference: `FORMAT.md` sections 6.1–6.3 (Apache License 2.0 reference decoder).
- **Mistral 5 & Tekken v15** (`src/model/mistral5.cpp`, `src/mistral5/`, `src/serve/tokenizer.cpp`, `src/serve/openai.cpp`):
  - Clean-room Volta `sm_70` C++/CUDA engine and serving support conforming to public Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`) specifications.
  - Covers Gated Delta Product + Sparse MQA/DSA + Wide Residual + Latent MoE + `mistral5_mtp`, Tekken v15 (`tekken-num3`), and Mistral v15 `[THINK]` / `[TOOL_CALLS]` formats.
  - No upstream source code is copied.
- **S3-FIFO** (`src/offload/s3_fifo.h`):
  - Clean-room C++20 implementation of the S3-FIFO eviction algorithm.
  - Reference: Juncheng Yang, Yazhuo Zhang, Ziyue Qiu, Yao Yue, and Rashmi Vinayak, *"FIFO queues are all you need for cache eviction"*, SOSP 2023.
- **Token Recycling** (`src/spec/token_recycling.h`):
  - Clean-room C++20 implementation of adjacency/trigram draft cache techniques.
  - Inspired by Luo et al., *"Turning Trash into Treasure: Accelerating Inference of Large Language Models with Token Recycling"*, 2024, and REST, He et al., NAACL 2024.

### Apache License, Version 2.0

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS
```

## Random123 (Philox4x32-10 Reference & Test Vectors)

- **`src/spec/philox.h`**: Implements the Philox-4x32-10 counter-based PRNG from its published specification:
  - John K. Salmon, Mark A. Moraes, Ron O. Dror, and David E. Shaw, *"Parallel random numbers: as easy as 1, 2, 3"*, SC '11, 2011.
  - Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis.
- **`src/spec/selftest.cpp`**:
  - Verifies `philox4x32_10` against the official Random123 known-answer test (KAT) vectors (https://github.com/DEShawResearch/random123).
  - Used under the BSD 3-Clause License:

```text
Copyright 2010-2012, D. E. Shaw Research.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

* Redistributions of source code must retain the above copyright
  notice, this list of conditions, and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright
  notice, this list of conditions, and the following disclaimer in the
  documentation and/or other materials provided with the distribution.

* Neither the name of D. E. Shaw Research nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
