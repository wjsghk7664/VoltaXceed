# AmpereXceed Reproducible Benchmark Prompt Sets

This directory contains the exact `.tok` (ASCII comma-separated decimal token IDs) and `.json` prompt sets used in:

- [README.md](../../README.md)
- [README.ko.md](../../README.ko.md)
- [profiles/ampere/README.md](../../profiles/ampere/README.md)

## Standard Benchmark Protocol (`sparkDash` + `sparkDash-KO`)

- **English / Global (`qwen4_35b/sparkdash/`)** — Exact TensorFold `sparkDash` prompts:
  - **Single-request (`C1`)**: `structured_c1.json` (`1→200`), `code_c1.json` (`binary_search`), `prose_c1.json` (`hash map`), `json_c1.json` (Free JSON), `json_guided_c1.json` (Grammar-Guided)
  - **Multi-request (`C2 / C4 / C8 / C16`)**: `structured_c16.json`, `code_c16.json`, `prose_c16.json`
- **Korean (`qwen4_35b/sparkdash_ko/`)** — 1:1 difficulty-matched Korean translations of `sparkDash`:
  - `structured_c1.json`, `code_c1.json`, `prose_c1.json`, `json_c1.json`, `json_guided_c1.json`
- **Pure Prefill (`vx-prefill`)**:
  - `qwen38_flash_next/en_4k.tok` (`4,120` tokens), `en_16k.tok` (`16,408` tokens), `en_32k.tok` (`32,792` tokens).
  - Separated from end-to-end TTFT; measured Best-of-3 excluding warmup.

## Directory Layout

### `qwen38_flash_next/` (Qwen3.8-Flash-Next)

- **4-Domain Decode Suite (`4 prompts`)**:
  - `prose_en_c26.tok`, `prose_ko_c52.tok`, `code_en_c00.tok`, `struct_en_c61.tok`
- **`#120` 12-Prompt Suite (`12 prompts`)**:
  - **Prose**: `prose_ko_c47.tok`, `prose_ko_c52.tok`, `prose_en_c19.tok`, `prose_en_c26.tok`
  - **Code**: `code_en_c00.tok`, `code_en_c01.tok`, `code_ko_c55.tok`, `code_ko_x2.tok`
  - **Structured**: `struct_en_c61.tok`, `struct_en_c66.tok`, `struct_ko_c65.tok`, `struct_ko_x2.tok`
- **Serving Manifests**:
  - `qwen120-serve.json` (canonical 12-prompt manifest)
  - `qwen120-serve-mix4.json` (balanced 4-domain interleaved manifest for `N=1,2,4,8`)
- **Long-Context S4 Prefill Prompts**:
  - `en_4k.tok` (`4,120` tokens), `en_16k.tok` (`16,408` tokens), `en_32k.tok` (`32,792` tokens)

### `qwen4_35b/` (Qwen4-35B-A3B)

- **`bench12/` (`p00.tok`..`p11.tok`)** — 12 Korean/English/code/structured benchmark prompts:
  - `qwen4-bench12-serve.json` (`vx bench --set` manifest with `items[].file`)
  - `bench12_prompts.json` (source prompt texts & token arrays)
- **`calib4/` (`p00.tok`..`p03.tok`)** + `calib4.json`:
  - 4 Korean/English calibration & fast-smoke decode prompts
- **`komix15/` (`p00.tok`..`p14.tok`)** + `ko_mix_test15.json`:
  - 15 Korean-heavy mixed prompts (used for `--lang-guard` verification and large-sample KL evaluation)
- **Parity & Language-Guard Tests**:
  - `parity.tok` + `parity_prompt.json` (short deterministic parity prompt)
  - `zh_test.tok`, `ja_test.tok` (Chinese/Japanese pass-through verification for `--lang-guard auto`)
- **Long-Context S4 Prefill Prompts**:
  - `ctx_4k.tok` (`4,096` tokens, committed directly)
  - `gen_long_ctx.py`: deterministically generates exact bit-identical `ctx_4k.tok` (`4,096`), `ctx_16k.tok` (`16,384`), `ctx_32k.tok` (`32,768`), `ctx_64k.tok` (`65,536`), and `ctx_128k.tok` (`131,072`):
    - Sources tokens from `bench12/p00.tok..p11.tok`:

    ```bash
    python3 benchmarks/prompts/qwen4_35b/gen_long_ctx.py --out-dir /tmp/vx_qwen4_ctx
    ```

## Checksums

Verify integrity of all committed prompt files:

```bash
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
```
