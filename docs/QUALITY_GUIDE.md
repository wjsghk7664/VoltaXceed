# Inference Quality Tuning Guide (Preventing Foreign-Script Mixing & Coined Words)

**English** · [한국어](QUALITY_GUIDE.ko.md) · [Optimal Setup Guide](OPTIMAL_SETUP_GUIDE.md) · [Precision Modes](PRECISION_MODES.md) · [Back to README](../README.md)

> **Purpose**: Practical serving and client-parameter guidelines for `248K` multilingual MoE models (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`) via `vx serve` / `vx chat`.
>
> Targets minimal foreign-script leakage (CJK/Kana/Cyrillic/Vietnamese) and no garbled or coined words.

---

## 1. Top 5 Root Causes of Foreign-Script Mixing & Garbled Words

| # | Root Cause | Symptom | Fix |
| :-: | :--- | :--- | :--- |
| **1** | **Unbounded client sampling (`248K`)** | Clients override safe server defaults with `min_p=0.0`, pulling rare foreign tokens and broken UTF-8 Hangul fragments | Set client & server defaults: **`--temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05`** |
| **2** | **`--lang-guard` left `off` (default)** | Occasional CJK Hanzi, Kana, Cyrillic, Arabic, Vietnamese, or Chinese fullwidth punctuation leaks into KO/EN text | Pass **`--lang-guard auto`** (or **`--lang-guard force`** for strict KO/EN-only deployments) |
| **3** | **Base model / ultra-low `bpw` quant** | Unmerged base `Qwen4-35B` leaks `87.7×` more foreign tokens; `2.2–2.8 bpw` (`KL 0.28–0.52`) degrades particles | Use **`KO-VTQ 4.2–5.1 bpw`** for 35B (`3.4–5.1 bpw` for 120B Flash-Next) |
| **4** | **`T=0.0` greedy + `relax` on symbol-heavy prose** | Markdown pipe tables, brackets, or inline code shift `ProseState` (`R=0.10 -> 0.30`), accepting runner-up draft tokens | Use **`temperature > 0`** (lossless rejection sampling) for chat, or **`--no-relax`** for strict greedy |
| **5** | **High `repetition_penalty >= 1.15` & lossy knobs** | Penalizing Korean particles forces coined words/foreign synonyms; stacked lossy flags hurt long-context coherence | Keep **`--repeat-penalty 1.0`**; use **`--dry-multiplier 0.6`**; stay on `--kv f16` or `--mode lossless` (`f32`) |

**Root-Cause Details**:

- **Cause #1 (Client override)**:
  - `vx serve` defaults to quality-safe `--temperature 0.7 --top-p 0.95 --top-k 20 --min-p 0.05`.
  - OpenAI/Ollama clients (Open WebUI, SillyTavern) often override this with unbounded `temperature=1.0, top_p=1.0, top_k=0, min_p=0.0`, pulling tokens from the `248K` tail.
- **Cause #3 (Model & BPW)**:
  - Unmerged base `Qwen4-35B` leaks `87.7×` more foreign tokens than KO-LoRA merged `VX-Qwen4-35B-A3B-KO-*`.
  - `2.2–2.8 bpw` on `35B` (`KL 0.28–0.52`) degrades particles and coins nonsense words.
- **Cause #4 (Symbol-heavy prose)**:
  - Markdown tables (`|`), brackets (`[...]`, `{...}`), or inline code shift `ProseState` from `R=0.10` to `R=0.30`.
  - Setting `temperature > 0` automatically turns `relax` OFF (`100%` lossless rejection sampling).
- **Cause #5 (Stacked lossy knobs)**:
  - Penalizing frequent Korean particles/endings forces coined words or foreign synonyms.
  - Stacking `--kv i8` (`KL 0.074`), `--route-tau`, and `--pf-far-topk 2` hurts long-context coherence.

---

## 2. Copy-Paste Production Presets

### Preset A — General Korean/English Chat, Translation & Writing (Recommended)

```bash
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
./build-volta/vx serve ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --mode default \
  --lang-guard auto \
  --temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05 \
  --repeat-penalty 1.0 --dry-multiplier 0.6 --repeat-stop 64 \
  --host 127.0.0.1 --port 8080
```

- **Strict KO/EN deployments**: Use **`--lang-guard force`** if your app never expects CJK/non-KO/EN output (stays active even if a user pastes Hanzi into a multi-turn chat).
- **Fullwidth punctuation**: `--lang-guard auto` bans CJK fullwidth punctuation (`【`, `】`, `，`, `。`) in output without letting pasted fullwidth punctuation disarm auto mode.

### Preset A-2 — Opt-In Pure-Korean Chat / Creative Writing (Zero English & Foreign Leakage!)

> **When Korean chat users experience unwanted English word mixing**: default `--lang-guard auto` (`ko-en`) intentionally allows English for coding/technical chat.
>
> For pure Korean chat, storytelling, or customer support, opt into **`--lang-guard auto-ko-only`** (or **`--lang-guard force-ko-only`** / `--lang-profile ko`).

```bash
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
./build-volta/vx serve ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --mode default \
  --lang-guard auto-ko-only \
  --temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05 \
  --repeat-penalty 1.0 --dry-multiplier 0.6 --repeat-stop 64 \
  --host 127.0.0.1 --port 8080
```

- **`--lang-guard auto-ko-only`**:
  - Ignores chat-template role headers (`<|im_start|>user` / `assistant` / `system`) and enforces **0% English & 0% foreign-script output** on pure-Korean prompts.
  - Steps aside automatically whenever the user asks about English or code.
  - **English system prompt caveat**: If your client injects an English system prompt, switch the system prompt to Korean or use **`--lang-guard force-ko-only`**.
- **Soft alternative (`--ko-en-penalty auto`)**:
  - Combine `--lang-guard auto` with **`--ko-en-penalty auto`** to allow English acronyms/technical terms (`API`, `GPU`, `Python`) while discouraging casual English prose words.
  - Default penalty is `1.5` (accepts any `[0, 10]` float, or per-request `"vx_ko_en_penalty"`).
- **Advanced samplers (`v0.3.9+`)**:
  - `--top-nsigma <S>` (Top-N-Sigma noise floor) and `--xtc-probability <P> --xtc-threshold <T>` (exact lossless XTC diversity).
  - Fully compatible with `min_p`, `top_k`, `dry_multiplier`, and lossless speculative verification.

### Preset B — Coding, CLI Agents, Math & Strict Determinism

```bash
VX_DFLASH2_MODEL=./models/dflash2_qwen4 \
./build-volta/vx serve ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --mode default --no-relax \
  --lang-guard auto \
  --temperature 0.0 --repeat-stop 64 \
  --host 127.0.0.1 --port 8080
```

- For maximum numerical precision (`FP32 KV` + lossless S1 / `hilo` kernels), use **`--mode lossless`**.

### Preset C — Fast Prefill + High-Quality Decode (Hybrid)

- **Chat / RAG**: `--mode fast --lang-guard auto --temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05`
  - Combines fast prefill with automatic lossless rejection sampling at decode because `T > 0`.
- **Greedy Coding**: `--mode fast --no-relax --disable pf_far --lang-guard auto --temperature 0`
  - Keeps `pf_hi` + `pf_lastdead` prefill acceleration while disabling decode `relax` and far-context MoE top-k pruning.

### Preset D — Global English / Western-Language Deployment (Zero Hangul/CJK Leakage)

- **English & Western-language guards**:
  - Pass **`--lang-guard auto-en`** (or **`--lang-guard force-en`** for strict English/Code/Math).
  - Use **`--lang-guard auto-latin`** / **`force-latin`** to allow European accented Latin (`é, ü, ñ`) while blocking Hangul/CJK/Kana/Cyrillic.
- **Pure-English 64K draft vocabulary**:
  - Auto-prefers `assets/qwen4_en_vocab64k_ids.txt` / `assets/qwen38fn_en_vocab64k_ids.txt` (`99.86%` English corpus coverage vs `97.93%` for KO-64K — **`14.4×`** fewer English draft OOVs).
  - Auto-discovers co-located `vocab64k_en.txt` in EN drafters (`Qwen4-35B-A3B-EN-DFlash2-B16`, `VX-P6-EN-DFlash2-B16`) without `VX_DFLASH2_VOCAB`.

```bash
VX_DFLASH2_MODEL=./models/Qwen4-35B-A3B-EN-DFlash2-B16 \
./build-volta/vx serve ./models/qwen4-vtq51/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw-00001-of-00003.gguf \
  --stages 0,1,2,3 --parallel tp_ep \
  --lang-guard auto-en \
  --temperature 0.6 --top-p 0.90 --top-k 30 --min-p 0.05 \
  --repeat-penalty 1.0 --dry-multiplier 0.6 --repeat-stop 64 \
  --host 127.0.0.1 --port 8080
```

- **Pure-stock `4× V100 NVLink` A/B gains vs KO-DFlash2**:
  - `Qwen4-35B-A3B-EN-DFlash2-B16`: **`806.46 tok/s`** (`EN Code +5.1%`) / **`510.36 tok/s`** (`EN Free JSON +12.0%`).
  - `VX-P6-EN-DFlash2-B16` (`120B`, `4+1`): **`570.29 tok/s`** (`EN Code +11.2%`, `E[τ] = 13.39`); see [docs/BENCHMARKS.md](BENCHMARKS.md#23-english-specialized-dflash2-b16-drafters-en-dflash2-b16--en-64k--pure-stock-300-w--8775-mhz-ab-verification---lang-guard-auto-en).

---

## 3. Recommended OpenAI / Ollama Client Parameters

| Parameter | Chat / Writing / Translation | Coding / QA / Analysis | Notes |
| :--- | :---: | :---: | :--- |
| `temperature` | **`0.6`** (`0.5–0.7`) | **`0.0`** (or `0.2`) | Avoid `>= 0.9` with `min_p=0` |
| `top_p` | **`0.90`** (`0.85–0.92`) | `1.0` (`T=0`) / `0.85` (`T=0.2`) | Pair with `min_p` and `top_k` |
| `top_k` | **`30`** (`20–40`) | `0` (`T=0`) / `20` (`T=0.2`) | Cuts 248K vocabulary tail |
| `min_p` | **`0.05`** (`0.05–0.08`) | `0.0` (`T=0`) / `0.05` (`T=0.2`) | Most effective lever against coined/foreign tail tokens |
| `repetition_penalty` | **`1.0`** (`<= 1.05`) | **`1.0`** | Avoid `>= 1.15` (causes particle evasion & coined words) |
| `presence_penalty` / `frequency_penalty` | **`0.0`** | **`0.0`** | Keep at `0.0` for agglutinative languages like Korean |
| `dry_multiplier` | `0.0` (`0.5–0.8` if looping) | `0.0` | Stops phrase loops without penalizing grammar particles (`dry_allowed_length: 3`) |
| `vx_relax` | auto `0` (`T > 0`) | **`0`** (strict lossless) | Set `0` if greedy prose shows awkward token choices |
