# VoltaXceed Reproducible Benchmark Prompt Sets

This directory contains the exact `.tok` (ASCII comma-separated decimal token IDs) and `.json` prompt sets used in [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md) and the top-level READMEs.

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

### `qwen4_35b/` (`sparkDash` / `sparkDash-KO` Unified Standard Suites & Qwen4 Prompts)

- **`sparkdash/` (`8 JSON files`) & `sparkdash_ko/` (`5 JSON files`)**:
  - **Single-request (`C=1`)**: `structured`, `code`, `prose`, `json` (free), and `json_guided` (JSON Schema grammar), plus 1:1 difficulty-matched Korean mirror (`sparkdash_ko/`).
  - **Batched (`C=16`)**: `structured_c16`, `code_c16`, `prose_c16` (`sparkDash`).
  - **Cross-model baseline**: Maintained `vx bench --set` baseline for **both `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next`**.
  - **Reported modes**: `--no-relax` (`T=0.0` & `T=0.7`) vs Default (`T=0.0`), Best-of-3 GOLD summaries excluding warmup.
- **`bench12/` (`p00.tok`..`p11.tok`)**:
  - Includes `qwen4-bench12-serve.json` (`vx bench --set` manifest with `items[].file`) and `bench12_prompts.json` (source prompt texts & token arrays).
  - 12 Korean/English/code/structured benchmark prompts (historical v0.2.0 comparison set).
- **`calib4/` (`p00.tok`..`p03.tok`)** + `calib4.json`: 4 Korean/English calibration & fast-smoke decode prompts
- **`komix15/` (`p00.tok`..`p14.tok`)** + `ko_mix_test15.json`: 15 Korean-heavy mixed prompts (used for `--lang-guard` verification and large-sample KL evaluation)
- **Parity & Language-Guard Tests**:
  - `parity.tok` + `parity_prompt.json` (short deterministic parity prompt)
  - `zh_test.tok`, `ja_test.tok` (Chinese/Japanese pass-through verification for `--lang-guard auto`)
- **Long-Context S4 Prefill Prompts**:
  - `ctx_4k.tok` (`4,096` tokens, committed directly)
  - **`gen_long_ctx.py`**: Deterministically generates bit-identical `ctx_4k.tok` (`4,096`), `ctx_16k.tok` (`16,384`), `ctx_32k.tok` (`32,768`), `ctx_64k.tok` (`65,536`), and `ctx_128k.tok` (`131,072`).
  - Built from `bench12/p00.tok..p11.tok`:

```bash
python3 benchmarks/prompts/qwen4_35b/gen_long_ctx.py --out-dir /tmp/vx_qwen4_ctx
```

## Checksums

Verify integrity of all committed prompt files:

```bash
(cd benchmarks/prompts && sha256sum -c SHA256SUMS.txt)
```
