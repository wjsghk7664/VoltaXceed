#!/usr/bin/env python3
"""Canonical Bidirectional Hugging Face <-> CUDAXceed & 10-Fork Catalog Sync Utility.

Single deterministic CLI providing:
1. Canonical engine compatibility matrix derived verbatim from `src/arch/execution_tier.h`.
2. Loading from a canonical catalog JSON (e.g. `hf_catalog_147.json`) OR live-fetching
   `https://huggingface.co/api/models?author=karwin7664&limit=500` with optional
   `--in-flight` repositories (automatically flipping in-flight entries to clickable live
   links once published on Hugging Face).
3. Generating all 4 language editions (`EN / KO / ZH-CN / JA`) of `docs/MODELS*.md` in
   `CUDAXceed` and syncing them into all 5 full MoE forks.
4. Idempotently updating `<!-- XCEED_HF_MODELS_START --> ... <!-- XCEED_HF_MODELS_END -->`
   in all 44 GitHub READMEs (`CUDAXceed` + 10 specialized architecture forks x 4 languages)
   tailored to each repository's exact compatible model scope (`MoE + Dense` vs lean `Dense`).
5. Idempotently syncing & publicly verifying `<!-- XCEED_ECOSYSTEM_LINKS_START --> ...`
   on `karwin7664/*` Hugging Face model cards (`--sync-hf` / `--verify-hf`).
6. Strict pre-push verification (`--verify-github`) checking markers, 4-language 1:1 parity,
   all live HF links, zero clickable in-flight links, zero MoE leaks in Dense forks, and
   zero broken relative Markdown links.

Usage examples:
  # Generate 4-language docs/MODELS*.md & update all 11 repos (44 READMEs) from catalog JSON:
  python scripts/sync_hf_catalog.py --catalog D:/xceed-v1/campaign/results/hf_catalog_147.json \
      --sync-github --cudaxceed-root D:/xceed-v1/cudaxceed --fanout-root D:/xceed-v1/fanout

  # Refresh live from Hugging Face API + sync GitHub repos (auto-promotes published repos):
  python scripts/sync_hf_catalog.py --fetch-live --sync-github \
      --cudaxceed-root . --fanout-root ../fanout

  # Verify all 11 GitHub repos (44 READMEs + 24 docs/MODELS*.md):
  python scripts/sync_hf_catalog.py --catalog D:/xceed-v1/campaign/results/hf_catalog_147.json \
      --verify-github --cudaxceed-root D:/xceed-v1/cudaxceed --fanout-root D:/xceed-v1/fanout

  # Sync or verify Hugging Face model cards (HF -> GitHub direction):
  python scripts/sync_hf_catalog.py --sync-hf --all --token-file /dev/shm/.hf_tok --workers 3
  python scripts/sync_hf_catalog.py --verify-hf --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Markers & Canonical Metadata (derived verbatim from src/arch/execution_tier.h)
# ---------------------------------------------------------------------------

HUB_BANNER_MARKER = "<!-- XCEED-HUB-BANNER-V1 -->"
HUB_BANNER_BLOCK = (
    "<!-- XCEED-HUB-BANNER-V1 -->\n"
    "> ⚡ **Run at native Tensor-Core speed with "
    "[CUDAXceed v1.0.0](https://github.com/wjsghk7664/CUDAXceed)**"
    " · [Interactive GPU Setup & Simulator](https://wjsghk7664.github.io/CUDAXceed/)"
    " · [Discussions & Benchmarks](https://github.com/wjsghk7664/CUDAXceed/discussions)"
    " · [X (@CudaXceed)](https://x.com/CudaXceed)"
    " · [Sponsor](https://github.com/sponsors/wjsghk7664)"
)

ECO_START = "<!-- XCEED_ECOSYSTEM_LINKS_START -->"
ECO_END = "<!-- XCEED_ECOSYSTEM_LINKS_END -->"

GH_START = "<!-- XCEED_HF_MODELS_START -->"
GH_END = "<!-- XCEED_HF_MODELS_END -->"

LANGS: Tuple[str, ...] = ("en", "ko", "zh-CN", "ja")

README_BY_LANG: Dict[str, str] = {
    "en": "README.md",
    "ko": "README.ko.md",
    "zh-CN": "README.zh-CN.md",
    "ja": "README.ja.md",
}

MODELS_DOC_BY_LANG: Dict[str, str] = {
    "en": "MODELS.md",
    "ko": "MODELS.ko.md",
    "zh-CN": "MODELS.zh-CN.md",
    "ja": "MODELS.ja.md",
}

LANG_LABEL: Dict[str, str] = {
    "en": "English",
    "ko": "한국어",
    "zh-CN": "简体中文",
    "ja": "日本語",
}

MOE_FORKS: Tuple[str, ...] = (
    "VoltaXceed",
    "TuringXceed",
    "AmpereXceed",
    "AdaXceed",
    "BlackwellXceed",
)

DENSE_FORKS: Tuple[str, ...] = (
    "VoltaXceed-Dense",
    "TuringXceed-Dense",
    "AmpereXceed-Dense",
    "AdaXceed-Dense",
    "BlackwellXceed-Dense",
)

ALL_FORKS: Tuple[str, ...] = MOE_FORKS + DENSE_FORKS

ENGINE_META: Dict[str, Dict[str, Any]] = {
    "CUDAXceed": {
        "name": "CUDAXceed",
        "url": "https://github.com/wjsghk7664/CUDAXceed",
        "arch": "All NVIDIA GPUs (Volta..Blackwell + Pascal)",
        "sm": "sm_61..sm_121a",
        "scope": "all",
        "role": "hub",
        "binaries": ["vx", "vx-serve", "vx-prefill", "vx-spec", "vx-tier"],
    },
    "VoltaXceed": {
        "name": "VoltaXceed",
        "url": "https://github.com/wjsghk7664/VoltaXceed",
        "arch": "Volta (V100 / Titan V)",
        "sm": "sm_70",
        "scope": "all",
        "role": "moe_fork",
        "sibling": "VoltaXceed-Dense",
        "binaries": ["vx", "vx-serve", "vx-prefill", "vx-spec", "vx-tier"],
    },
    "TuringXceed": {
        "name": "TuringXceed",
        "url": "https://github.com/wjsghk7664/TuringXceed",
        "arch": "Turing (Quadro RTX 6000/8000 / 2080 Ti / T4)",
        "sm": "sm_75",
        "scope": "all",
        "role": "moe_fork",
        "sibling": "TuringXceed-Dense",
        "binaries": ["vx", "vx-serve", "vx-prefill", "vx-spec", "vx-tier"],
    },
    "AmpereXceed": {
        "name": "AmpereXceed",
        "url": "https://github.com/wjsghk7664/AmpereXceed",
        "arch": "Ampere (A100 / CMP 170HX / RTX 30)",
        "sm": "sm_80/86",
        "scope": "all",
        "role": "moe_fork",
        "sibling": "AmpereXceed-Dense",
        "binaries": ["vx", "vx-serve", "vx-prefill", "vx-spec", "vx-tier"],
    },
    "AdaXceed": {
        "name": "AdaXceed",
        "url": "https://github.com/wjsghk7664/AdaXceed",
        "arch": "Ada Lovelace (RTX 40 / L40S / RTX 6000 Ada)",
        "sm": "sm_89",
        "scope": "all",
        "role": "moe_fork",
        "sibling": "AdaXceed-Dense",
        "binaries": ["vx", "vx-serve", "vx-prefill", "vx-spec", "vx-tier"],
    },
    "BlackwellXceed": {
        "name": "BlackwellXceed",
        "url": "https://github.com/wjsghk7664/BlackwellXceed",
        "arch": "Blackwell (B200 / RTX PRO 6000 / RTX 50 / DGX Spark)",
        "sm": "sm_100a/120a/121a",
        "scope": "all",
        "role": "moe_fork",
        "sibling": "BlackwellXceed-Dense",
        "binaries": ["vx", "vx-serve", "vx-prefill", "vx-spec", "vx-tier"],
    },
    "VoltaXceed-Dense": {
        "name": "VoltaXceed-Dense",
        "url": "https://github.com/wjsghk7664/VoltaXceed-Dense",
        "arch": "Volta (V100 / Titan V)",
        "sm": "sm_70",
        "scope": "dense",
        "role": "dense_fork",
        "sibling": "VoltaXceed",
        "binaries": ["vxd", "vx"],
    },
    "TuringXceed-Dense": {
        "name": "TuringXceed-Dense",
        "url": "https://github.com/wjsghk7664/TuringXceed-Dense",
        "arch": "Turing (Quadro RTX 6000/8000 / 2080 Ti / T4)",
        "sm": "sm_75",
        "scope": "dense",
        "role": "dense_fork",
        "sibling": "TuringXceed",
        "binaries": ["txd", "vx"],
    },
    "AmpereXceed-Dense": {
        "name": "AmpereXceed-Dense",
        "url": "https://github.com/wjsghk7664/AmpereXceed-Dense",
        "arch": "Ampere (A100 / CMP 170HX / RTX 30)",
        "sm": "sm_80/86",
        "scope": "dense",
        "role": "dense_fork",
        "sibling": "AmpereXceed",
        "binaries": ["axd", "vx"],
    },
    "AdaXceed-Dense": {
        "name": "AdaXceed-Dense",
        "url": "https://github.com/wjsghk7664/AdaXceed-Dense",
        "arch": "Ada Lovelace (RTX 40 / L40S / RTX 6000 Ada)",
        "sm": "sm_89",
        "scope": "dense",
        "role": "dense_fork",
        "sibling": "AdaXceed",
        "binaries": ["adx", "vx"],
    },
    "BlackwellXceed-Dense": {
        "name": "BlackwellXceed-Dense",
        "url": "https://github.com/wjsghk7664/BlackwellXceed-Dense",
        "arch": "Blackwell (RTX PRO 6000 / RTX 50 / DGX Spark)",
        "sm": "sm_120a/121a",
        "scope": "dense",
        "role": "dense_fork",
        "sibling": "BlackwellXceed",
        "binaries": ["bxd", "vx"],
    },
}

QUANTIZER_META: Dict[str, Dict[str, str]] = {
    "VTQ": {
        "name": "VTQ",
        "url": "https://github.com/wjsghk7664/VTQ",
        "role": "Calibration-free VTQ 1.0 GGUF v3 vector/lattice quantizer",
    },
    "fitq-Volta": {
        "name": "fitq-Volta",
        "url": "https://github.com/wjsghk7664/fitq-Volta",
        "role": "FITQ 1.0 / FITQ-128 trellis quantizer & verifier",
    },
    "fitq-engram-assembler": {
        "name": "fitq-engram-assembler",
        "url": "https://github.com/wjsghk7664/fitq-engram-assembler",
        "role": "Zero-dependency DeepSeek-V4.1 FITQ Engram table assembler",
    },
}

# Derived verbatim from src/arch/execution_tier.h
NATIVE_ARCHS_BY_EXEC_FAMILY: Dict[str, set] = {
    "Dense": {"Volta", "Turing", "Ampere", "Ada", "Blackwell"},
    "Qwen4Exp": {"Volta", "Turing", "Ampere", "Ada", "Blackwell"},
    "Mistral5": {"Volta", "Turing", "Ampere", "Ada", "Blackwell"},
    "Gemma4Moe": {"Turing", "Ampere", "Ada"},
    "DeepSeekV41": {"Volta", "Ampere", "Ada", "Blackwell"},
    "HyV4Flash": {"Volta", "Turing", "Ampere", "Ada", "Blackwell"},
}

TIER_BADGES: Dict[str, str] = {
    "primary_hub": "⭐ **Primary Hub** *(통합 허브 · 主仓库 · 統合ハブ)*",
    "primary_native": "⭐ **Primary (Native)** *(주력 네이티브 · 主力原生 · 主要ネイティブ)*",
    "primary_portable": "⭐ **Primary (Portable)** *(주력 호환 · 主力兼容 · 主要互換)*",
    "compatible_native": "✅ **Compatible (Native)** *(호환 네이티브 · 兼容原生 · 互換ネイティブ)*",
    "compatible_portable": "✅ **Compatible (Portable)** *(호환 포터블 · 兼容通用 · 互換ポータブル)*",
}

# Canonical 8 top-level catalog groups (matching docs/MODELS*.md and README summary tables)
CATALOG_GROUPS: List[Dict[str, Any]] = [
    {
        "key": "nemochonk_422b",
        "families": ("NemoChonk-Flash-422B",),
        "scope": "moe",
        "exec_family": "Mistral5",
        "title": {
            "en": "NemoChonk-Flash-422B",
            "ko": "NemoChonk-Flash-422B",
            "zh-CN": "NemoChonk-Flash-422B",
            "ja": "NemoChonk-Flash-422B",
        },
        "subtitle": {
            "en": "Mistral 5 Latent MoE (`mistral5`, 422B pruned / ragged `ffn_exp_ff` — Standard & Uncensored across `VTQ`, `FITQ`, `MXFP4`)",
            "ko": "Mistral 5 Latent MoE (`mistral5`, 422B 프루닝 / 가변 `ffn_exp_ff` — Standard 및 Uncensored, `VTQ`·`FITQ`·`MXFP4`)",
            "zh-CN": "Mistral 5 Latent MoE（`mistral5`，422B 剪枝 / 可变 `ffn_exp_ff` —— Standard 与 Uncensored，覆盖 `VTQ`、`FITQ`、`MXFP4`）",
            "ja": "Mistral 5 Latent MoE（`mistral5`、422B プルーニング / 可変 `ffn_exp_ff` — Standard・Uncensored、`VTQ`・`FITQ`・`MXFP4`）",
        },
        "formats_short": "`VTQ 1.0`, `FITQ 1.0`, `MXFP4`",
        "anchor": "1-nemochonk-flash-422b",
    },
    {
        "key": "hy41_flash",
        "families": ("Hy4.1-flash",),
        "scope": "moe",
        "exec_family": "HyV4Flash",
        "title": {
            "en": "Hy4.1-flash (220B)",
            "ko": "Hy4.1-flash (220B)",
            "zh-CN": "Hy4.1-flash (220B)",
            "ja": "Hy4.1-flash (220B)",
        },
        "subtitle": {
            "en": "Hybrid Gated-MLA + LatentMoE + 0-VRAM RAM Engram (`hy4`, 220B — Standard & Abliterated `Shared` + `VTQ`)",
            "ko": "하이브리드 Gated-MLA + LatentMoE + 0-VRAM RAM Engram (`hy4`, 220B — Standard 및 Abliterated `Shared` + `VTQ`)",
            "zh-CN": "混合门控 MLA + LatentMoE + 零显存 RAM Engram（`hy4`，220B —— Standard 与 Abliterated `Shared` + `VTQ`）",
            "ja": "ハイブリッド Gated-MLA + LatentMoE + 0-VRAM RAM Engram（`hy4`、220B — Standard・Abliterated `Shared` + `VTQ`）",
        },
        "formats_short": "`Shared`, `VTQ 1.0`",
        "anchor": "2-hy41-flash-220b",
    },
    {
        "key": "deepseek_v41",
        "families": ("DeepSeek-V4.1-Flash-1214",),
        "scope": "moe",
        "exec_family": "DeepSeekV41",
        "title": {
            "en": "DeepSeek-V4.1-Flash-1214",
            "ko": "DeepSeek-V4.1-Flash-1214",
            "zh-CN": "DeepSeek-V4.1-Flash-1214",
            "ja": "DeepSeek-V4.1-Flash-1214",
        },
        "subtitle": {
            "en": "CED MoE + Engram + DSpark (`ds41` — `Shared`, `VTQ`, `FITQ 1.0`, and `Engram-FITQ` sidecar)",
            "ko": "CED MoE + Engram + DSpark (`ds41` — `Shared`, `VTQ`, `FITQ 1.0`, `Engram-FITQ` 사이드카)",
            "zh-CN": "CED MoE + Engram + DSpark（`ds41` —— `Shared`、`VTQ`、`FITQ 1.0` 与 `Engram-FITQ` 旁路表）",
            "ja": "CED MoE + Engram + DSpark（`ds41` — `Shared`、`VTQ`、`FITQ 1.0`、`Engram-FITQ` サイドカー）",
        },
        "formats_short": "`Shared`, `VTQ 1.0`, `FITQ 1.0`, `Engram`",
        "anchor": "3-deepseek-v41-flash-1214",
    },
    {
        "key": "nemochonk_95b",
        "families": ("NemoChonk-Nano-95B",),
        "scope": "moe",
        "exec_family": "Mistral5",
        "title": {
            "en": "NemoChonk-Nano-95B",
            "ko": "NemoChonk-Nano-95B",
            "zh-CN": "NemoChonk-Nano-95B",
            "ja": "NemoChonk-Nano-95B",
        },
        "subtitle": {
            "en": "Mistral 5 Latent MoE (`mistral5`, 95B / 7B active — Preview & Uncensored across `VTQ`, `FITQ`, `MXFP4`)",
            "ko": "Mistral 5 Latent MoE (`mistral5`, 95B / 활성 7B — Preview 및 Uncensored, `VTQ`·`FITQ`·`MXFP4`)",
            "zh-CN": "Mistral 5 Latent MoE（`mistral5`，95B / 7B 激活 —— Preview 与 Uncensored，覆盖 `VTQ`、`FITQ`、`MXFP4`）",
            "ja": "Mistral 5 Latent MoE（`mistral5`、95B / 7B 活性 — Preview・Uncensored、`VTQ`・`FITQ`・`MXFP4`）",
        },
        "formats_short": "`VTQ 1.0`, `FITQ 1.0`, `MXFP4`",
        "anchor": "4-nemochonk-nano-95b",
    },
    {
        "key": "qwen38_vxp6",
        "families": ("Qwen3.8-Flash-Next (VX-P6)",),
        "scope": "moe",
        "exec_family": "Qwen4Exp",
        "title": {
            "en": "Qwen3.8-Flash-Next (125.7B / VX-P6)",
            "ko": "Qwen3.8-Flash-Next (125.7B / VX-P6)",
            "zh-CN": "Qwen3.8-Flash-Next (125.7B / VX-P6)",
            "ja": "Qwen3.8-Flash-Next (125.7B / VX-P6)",
        },
        "subtitle": {
            "en": "Hybrid GDN+QSA MoE (`qwen4exp`, 125.7B — `VTQ`, `FITQ-128`, `FITQ 1.0`, `NL3/NL4`, `Q8_0`, Mixed K/IQ & `DFlash2`/`DMTP` Drafters)",
            "ko": "하이브리드 GDN+QSA MoE (`qwen4exp`, 125.7B — `VTQ`, `FITQ-128`, `FITQ 1.0`, `NL3/NL4`, `Q8_0`, 표준 GGML 및 `DFlash2`/`DMTP` 드래프터)",
            "zh-CN": "混合 GDN+QSA MoE（`qwen4exp`，125.7B —— `VTQ`、`FITQ-128`、`FITQ 1.0`、`NL3/NL4`、`Q8_0`、标准 GGML 与 `DFlash2`/`DMTP` 草稿模型）",
            "ja": "ハイブリッド GDN+QSA MoE（`qwen4exp`、125.7B — `VTQ`、`FITQ-128`、`FITQ 1.0`、`NL3/NL4`、`Q8_0`、標準 GGML・`DFlash2`/`DMTP` ドラフター）",
        },
        "formats_short": "`VTQ`, `FITQ`, `NL3/NL4`, `Q8_0`, `GGML`, `Drafters`",
        "anchor": "5-qwen38-flash-next-1257b--vx-p6",
    },
    {
        "key": "qwen4_35b",
        "families": ("Qwen4-35B-A3B",),
        "scope": "moe",
        "exec_family": "Qwen4Exp",
        "title": {
            "en": "Qwen4-35B-A3B",
            "ko": "Qwen4-35B-A3B",
            "zh-CN": "Qwen4-35B-A3B",
            "ja": "Qwen4-35B-A3B",
        },
        "subtitle": {
            "en": "MoE (`qwen4exp`, 35B / 3B active — KO & Uncensored across `VTQ`, `FITQ-128`, `FITQ 1.0`, `Q8_0` & `DFlash2`/`DMTP` Drafters)",
            "ko": "MoE (`qwen4exp`, 35B / 활성 3B — KO 및 Uncensored, `VTQ`·`FITQ-128`·`FITQ 1.0`·`Q8_0` 및 `DFlash2`/`DMTP` 드래프터)",
            "zh-CN": "MoE（`qwen4exp`，35B / 3B 激活 —— KO 与 Uncensored，覆盖 `VTQ`、`FITQ-128`、`FITQ 1.0`、`Q8_0` 及 `DFlash2`/`DMTP` 草稿模型）",
            "ja": "MoE（`qwen4exp`、35B / 3B 活性 — KO・Uncensored、`VTQ`・`FITQ-128`・`FITQ 1.0`・`Q8_0`・`DFlash2`/`DMTP` ドラフター）",
        },
        "formats_short": "`VTQ`, `FITQ`, `Q8_0`, `DFlash2/DMTP`",
        "anchor": "6-qwen4-35b-a3b",
    },
    {
        "key": "gemma4_26b",
        "families": ("Gemma-4-26B-A4B",),
        "scope": "moe",
        "exec_family": "Gemma4Moe",
        "title": {
            "en": "Gemma-4-26B-A4B (MoE)",
            "ko": "Gemma-4-26B-A4B (MoE)",
            "zh-CN": "Gemma-4-26B-A4B (MoE)",
            "ja": "Gemma-4-26B-A4B (MoE)",
        },
        "subtitle": {
            "en": "SWA+Global MoE (`gemma4`, 26B / 4B active — Standard, Uncensored & Heretic `FITQ 1.0`)",
            "ko": "SWA+Global MoE (`gemma4`, 26B / 활성 4B — Standard, Uncensored 및 Heretic `FITQ 1.0`)",
            "zh-CN": "SWA+Global MoE（`gemma4`，26B / 4B 激活 —— Standard、Uncensored 与 Heretic `FITQ 1.0`）",
            "ja": "SWA+Global MoE（`gemma4`、26B / 4B 活性 — Standard・Uncensored・Heretic `FITQ 1.0`）",
        },
        "formats_short": "`FITQ 1.0`",
        "anchor": "7-gemma-4-26b-a4b-moe",
    },
    {
        "key": "universal_dense",
        "families": (
            "Muse-Glimmer-1.5-30B",
            "Gemma-4-31B-it",
            "G4-MeroMero-31B",
            "Gemma-4-12B-it",
            "Llama-3.3-70B-Instruct",
            "Qwen3-32B",
        ),
        "scope": "dense",
        "exec_family": "Dense",
        "title": {
            "en": "Universal Dense & VLM",
            "ko": "범용 Dense & VLM",
            "zh-CN": "通用 Dense 与 VLM",
            "ja": "汎用 Dense & VLM",
        },
        "subtitle": {
            "en": "`Muse-Glimmer-1.5-30B`, `Gemma-4-31B-it` / `G4-MeroMero-31B`, `Gemma-4-12B-it`, `Llama-3.3-70B-Instruct`, `Qwen3-32B` — Standard & Uncensored across `VX-* VTQ`, `AX-* FITQ`, `AX-* NVFP4`, `BX-* NVFP4/Win12G/Win16G`",
            "ko": "`Muse-Glimmer-1.5-30B`, `Gemma-4-31B-it` / `G4-MeroMero-31B`, `Gemma-4-12B-it`, `Llama-3.3-70B-Instruct`, `Qwen3-32B` — `VX-* VTQ`, `AX-* FITQ`, `AX-* NVFP4`, `BX-* NVFP4/Win12G/Win16G` (Standard 및 Uncensored)",
            "zh-CN": "`Muse-Glimmer-1.5-30B`、`Gemma-4-31B-it` / `G4-MeroMero-31B`、`Gemma-4-12B-it`、`Llama-3.3-70B-Instruct`、`Qwen3-32B` —— 覆盖 `VX-* VTQ`、`AX-* FITQ`、`AX-* NVFP4`、`BX-* NVFP4/Win12G/Win16G`（Standard 与 Uncensored）",
            "ja": "`Muse-Glimmer-1.5-30B`、`Gemma-4-31B-it` / `G4-MeroMero-31B`、`Gemma-4-12B-it`、`Llama-3.3-70B-Instruct`、`Qwen3-32B` — `VX-* VTQ`、`AX-* FITQ`、`AX-* NVFP4`、`BX-* NVFP4/Win12G/Win16G`（Standard・Uncensored）",
        },
        "formats_short": "`VTQ 1.0`, `FITQ 1.0`, `NVFP4`, `NVFP4+VTQ`",
        "anchor": "8-universal-dense--vlm",
    },
]

DENSE_SUBSECTIONS: List[Tuple[str, Tuple[str, ...]]] = [
    ("8.1 Muse-Glimmer-1.5-30B", ("Muse-Glimmer-1.5-30B",)),
    ("8.2 Gemma-4-31B-it & G4-MeroMero-31B", ("Gemma-4-31B-it", "G4-MeroMero-31B")),
    ("8.3 Gemma-4-12B-it", ("Gemma-4-12B-it",)),
    ("8.4 Llama-3.3-70B-Instruct", ("Llama-3.3-70B-Instruct",)),
    ("8.5 Qwen3-32B", ("Qwen3-32B",)),
]

DENSE_FAMILY_ORDER: Tuple[str, ...] = (
    "Muse-Glimmer-1.5-30B",
    "Gemma-4-31B-it",
    "G4-MeroMero-31B",
    "Gemma-4-12B-it",
    "Llama-3.3-70B-Instruct",
    "Qwen3-32B",
)

# ---------------------------------------------------------------------------
# Localization Dictionary (strict 4-language 1:1 parity)
# ---------------------------------------------------------------------------

I18N: Dict[str, Dict[str, str]] = {
    "en": {
        "models_doc_title": "CUDAXceed — Pre-Quantized Hugging Face Model Catalog (`karwin7664`)",
        "models_doc_intro": (
            "Complete catalog of all **{total}** pre-quantized checkpoints hosted under "
            "[**`karwin7664`**](https://huggingface.co/karwin7664) (**{live}** live + **{inflight}** uploading), "
            "mapped directly to [`src/arch/execution_tier.h`](../src/arch/execution_tier.h) across "
            "[**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) and all **10** specialized architecture forks."
        ),
        "inflight_note": (
            "> [!NOTE]\n"
            "> **In-Progress Uploads (`{inflight}` checkpoints)**: Checkpoints marked `⏳ Uploading` are currently "
            "being quantized/uploaded and are displayed in backticks (non-clickable) to avoid 404 links. "
            "Re-running `python scripts/sync_hf_catalog.py --fetch-live --sync-github` automatically switches them "
            "to clickable live links as soon as publication completes."
        ),
        "v11_note": (
            "> [!NOTE]\n"
            "> **Quantization Scope (`v1.0.0` → `v1.1`)**: All live checkpoints below ship in verified `v1.0.0` "
            "formats (`VTQ 1.0`, `FITQ 1.0`, `FITQ-128`, `NVFP4`, `MXFP4`, `NL3`/`NL4`, `Q8_0`, standard GGUF). "
            "Dedicated **`FITQ 2.0`** support is scheduled for the upcoming **`v1.1`** release."
        ),
        "overview_h2": "Catalog Overview by Model Family",
        "col_family": "Model Family",
        "col_scope": "Scope",
        "col_count": "Checkpoints",
        "col_formats": "Formats",
        "col_exec_tier": "Execution Tier",
        "col_repo": "Hugging Face Repository (`karwin7664`)",
        "col_variant": "Variant",
        "col_format": "Format",
        "col_size": "Size (GiB)",
        "col_engines": "Primary & Compatible Xceed Engines",
        "col_flagship": "Flagship Checkpoints (Standard & Uncensored)",
        "col_fork_models": "Primary / Recommended & Compatible Checkpoints (`karwin7664`)",
        "compat_h2": "Engine Compatibility Matrix (`src/arch/execution_tier.h`)",
        "col_engine_repo": "Repository",
        "col_target_gpu": "Target GPU Architecture",
        "col_compat_total": "Compatible Checkpoints",
        "col_primary_total": "Primary Checkpoints",
        "quantizers_line": "Companion Quantization Toolchains",
        "scope_moe": "MoE",
        "scope_dense": "Dense/VLM",
        "scope_all": "MoE + Dense",
        "uploading_badge": "⏳ Uploading",
        "uploading_word": "uploading",
        "live_word": "live",
        "variant_standard": "Standard",
        "variant_uncensored": "Uncensored",
        "variant_shared_sidecar": "Shared Sidecar",
        "variant_drafter": "Drafter",
        "variant_finetune": "Fine-tune",
        "tier_native": "⭐ Native Specialized",
        "tier_portable": "✅ Portable Compat",
        "lbl_primary": "Primary",
        "lbl_standard": "Standard",
        "lbl_uncensored": "Uncensored",
        "lbl_sidecar": "Shared / Engram",
        "lbl_drafter": "Drafters",
        "lbl_finetune": "Fine-tune",
        "lbl_all_dense_forks": "All 5 Dense + 5 MoE forks",
        "lbl_other_moe_forks": "All 5 MoE forks",
        "maint_h2": "Refreshing & Verifying This Catalog",
        "maint_desc": (
            "This 4-language catalog and all 44 GitHub READMEs (`CUDAXceed` + 10 forks) are deterministically "
            "generated and bidirectionally linked with Hugging Face via `scripts/sync_hf_catalog.py`:"
        ),
        "hub_intro": (
            "Curated, SHA-256-verified bundles with speculative drafters live on Hugging Face under "
            "[**`karwin7664`**](https://huggingface.co/karwin7664) — **{total}** checkpoints total "
            "(**{live}** live · **{inflight}** uploading; full 4-language catalog: {doc_links}):"
        ),
        "hub_footer": (
            "- **Full {total}-Checkpoint Catalog**: {doc_links} · Pull VRAM-matched presets via `vx pull --list`.\n"
            "- **Bidirectional Sync**: Keep GitHub catalogs and Hugging Face model cards synchronized with "
            "`python scripts/sync_hf_catalog.py --fetch-live --sync-github`."
        ),
        "fork_h2": "Pre-Quantized Hugging Face Models (`karwin7664`)",
        "fork_intro_moe": (
            "**{repo}** supports **{total}** compatible Hugging Face checkpoints under "
            "[**`karwin7664`**](https://huggingface.co/karwin7664) (**{live}** live + **{inflight}** uploading; "
            "**{primary}** primary targets for this architecture, derived from `src/arch/execution_tier.h`). "
            "In-progress uploads are listed in backticks without links until publication completes."
        ),
        "fork_intro_dense": (
            "**{repo}** is a lean **Universal Dense & VLM** engine supporting **{total}** compatible "
            "Dense/VLM checkpoints under [**`karwin7664`**](https://huggingface.co/karwin7664) "
            "(all **{live}** live; MoE checkpoints are intentionally excluded — see sibling "
            "[**{sibling}**]({sibling_url}) for MoE + Dense)."
        ),
        "fork_footer_moe": (
            "- **Full {all_total}-Checkpoint 4-Language Catalog (Local)**: {local_links}\n"
            "- **Upstream Catalog & Quantizers**: [**CUDAXceed `docs/MODELS.md`**]({upstream_doc_url}) · "
            "[**VTQ**](https://github.com/wjsghk7664/VTQ) · "
            "[**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) · "
            "[**fitq-engram-assembler**](https://github.com/wjsghk7664/fitq-engram-assembler) · "
            "`vx pull --list`"
        ),
        "fork_footer_dense": (
            "- **Full 4-Language Model Catalog (`CUDAXceed`)**: {upstream_links}\n"
            "- **Companion Quantizers & Full MoE Sibling**: "
            "[**VTQ**](https://github.com/wjsghk7664/VTQ) · "
            "[**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) · "
            "[**{sibling}**]({sibling_url})"
        ),
        "license_h2": "## License",
        "hub_section_h2": "## Pre-Quantized Companion Model Hub",
        "docmap_h2": "## Documentation Map",
        "docmap_models_desc": "Complete 4-language catalog of all {total} `karwin7664/*` Hugging Face checkpoints ({live} live + {inflight} uploading) & engine compatibility",
        "extra_group_title": "Additional Checkpoints",
        "extra_group_sub": "Newly published checkpoints auto-discovered via Hugging Face API",
        "total_row": "**Total**",
        "more_in_catalog": "+{n} more in full catalog",
    },
    "ko": {
        "models_doc_title": "CUDAXceed — 사전 양자화 Hugging Face 모델 카탈로그 (`karwin7664`)",
        "models_doc_intro": (
            "Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664)에 호스팅된 전체 **{total}**종 "
            "사전 양자화 체크포인트(**{live}**종 라이브 + **{inflight}**종 업로드 중) 통합 카탈로그입니다. "
            "모든 엔진 호환성은 [`src/arch/execution_tier.h`](../src/arch/execution_tier.h)를 기준으로 "
            "[**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) 및 **10개** 아키텍처 특화 포크에 직접 매핑됩니다."
        ),
        "inflight_note": (
            "> [!NOTE]\n"
            "> **업로드 진행 중 (`{inflight}`종)**: `⏳ 업로드 중`으로 표시된 체크포인트는 현재 양자화·업로드 "
            "진행 중이며 404 링크를 방지하기 위해 백틱(비클릭)으로 표기합니다. 게시 완료 후 "
            "`python scripts/sync_hf_catalog.py --fetch-live --sync-github`를 재실행하면 자동으로 라이브 링크로 전환됩니다."
        ),
        "v11_note": (
            "> [!NOTE]\n"
            "> **양자화 포맷 범위 (`v1.0.0` → `v1.1`)**: 아래 모든 라이브 체크포인트는 검증된 `v1.0.0` 포맷"
            "(`VTQ 1.0`, `FITQ 1.0`, `FITQ-128`, `NVFP4`, `MXFP4`, `NL3`/`NL4`, `Q8_0`, 표준 GGUF)으로 제공됩니다. "
            "전용 **`FITQ 2.0`** 지원은 차기 **`v1.1`** 릴리즈에 예정되어 있습니다."
        ),
        "overview_h2": "모델 패밀리별 카탈로그 요약",
        "col_family": "모델 패밀리",
        "col_scope": "범위",
        "col_count": "체크포인트",
        "col_formats": "포맷",
        "col_exec_tier": "실행 계층",
        "col_repo": "Hugging Face 저장소 (`karwin7664`)",
        "col_variant": "유형",
        "col_format": "포맷",
        "col_size": "크기 (GiB)",
        "col_engines": "주력 및 호환 Xceed 엔진",
        "col_flagship": "대표 체크포인트 (Standard & Uncensored)",
        "col_fork_models": "주력 / 권장 및 호환 체크포인트 (`karwin7664`)",
        "compat_h2": "엔진 호환성 매트릭스 (`src/arch/execution_tier.h`)",
        "col_engine_repo": "저장소",
        "col_target_gpu": "대상 GPU 아키텍처",
        "col_compat_total": "호환 체크포인트",
        "col_primary_total": "주력 체크포인트",
        "quantizers_line": "동반 양자화 툴체인",
        "scope_moe": "MoE",
        "scope_dense": "Dense/VLM",
        "scope_all": "MoE + Dense",
        "uploading_badge": "⏳ 업로드 중",
        "uploading_word": "업로드 중",
        "live_word": "라이브",
        "variant_standard": "표준 (Standard)",
        "variant_uncensored": "Uncensored",
        "variant_shared_sidecar": "공유 사이드카",
        "variant_drafter": "드래프터",
        "variant_finetune": "파인튜닝",
        "tier_native": "⭐ 네이티브 특화",
        "tier_portable": "✅ 포터블 호환",
        "lbl_primary": "주력",
        "lbl_standard": "표준",
        "lbl_uncensored": "Uncensored",
        "lbl_sidecar": "공유 / Engram",
        "lbl_drafter": "드래프터",
        "lbl_finetune": "파인튜닝",
        "lbl_all_dense_forks": "전체 5 Dense + 5 MoE 포크",
        "lbl_other_moe_forks": "전체 5 MoE 포크",
        "maint_h2": "카탈로그 갱신 및 검증",
        "maint_desc": (
            "이 4개국어 카탈로그와 44개 GitHub README(`CUDAXceed` + 10개 포크)는 `scripts/sync_hf_catalog.py`로 "
            "결정론적 생성되며 Hugging Face 모델 카드와 양방향 동기화됩니다:"
        ),
        "hub_intro": (
            "SHA-256 검증이 완료된 사전 양자화 번들과 투기적 드래프터가 Hugging Face "
            "[**`karwin7664`**](https://huggingface.co/karwin7664)에 공개되어 있습니다 — 총 **{total}**종 "
            "(**{live}**종 라이브 · **{inflight}**종 업로드 중, 전체 4개국어 카탈로그: {doc_links}):"
        ),
        "hub_footer": (
            "- **전체 {total}종 상세 카탈로그**: {doc_links} · `vx pull --list`로 VRAM 맞춤 프리셋 즉시 다운로드.\n"
            "- **양방향 자동 동기화**: `python scripts/sync_hf_catalog.py --fetch-live --sync-github`로 "
            "GitHub 카탈로그와 Hugging Face 모델 카드를 상시 동기화할 수 있습니다."
        ),
        "fork_h2": "사전 양자화 Hugging Face 모델 (`karwin7664`)",
        "fork_intro_moe": (
            "**{repo}**는 Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664)의 호환 체크포인트 "
            "**{total}**종(**{live}**종 라이브 + **{inflight}**종 업로드 중, 이 아키텍처 주력 타깃 **{primary}**종, "
            "`src/arch/execution_tier.h` 기준)을 지원합니다. 업로드 중인 저장소는 게시 완료 전까지 404 방지를 위해 백틱으로 표기합니다."
        ),
        "fork_intro_dense": (
            "**{repo}**는 경량 **범용 Dense & VLM 전용** 엔진으로 Hugging Face "
            "[**`karwin7664`**](https://huggingface.co/karwin7664)의 호환 Dense/VLM 체크포인트 **{total}**종"
            "(전체 **{live}**종 라이브)을 지원합니다(MoE 모델 제외 — MoE + Dense 통합은 형제 저장소 "
            "[**{sibling}**]({sibling_url}) 참고)."
        ),
        "fork_footer_moe": (
            "- **전체 {all_total}종 4개국어 카탈로그 (로컬)**: {local_links}\n"
            "- **업스트림 카탈로그 및 양자화 도구**: [**CUDAXceed `docs/MODELS.ko.md`**]({upstream_doc_url}) · "
            "[**VTQ**](https://github.com/wjsghk7664/VTQ) · "
            "[**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) · "
            "[**fitq-engram-assembler**](https://github.com/wjsghk7664/fitq-engram-assembler) · "
            "`vx pull --list`"
        ),
        "fork_footer_dense": (
            "- **전체 4개국어 모델 카탈로그 (`CUDAXceed`)**: {upstream_links}\n"
            "- **동반 양자화 도구 및 통합 MoE 형제 저장소**: "
            "[**VTQ**](https://github.com/wjsghk7664/VTQ) · "
            "[**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) · "
            "[**{sibling}**]({sibling_url})"
        ),
        "license_h2": "## 라이선스",
        "hub_section_h2": "## 사전 양자화 모델 허브",
        "docmap_h2": "## 문서 안내",
        "docmap_models_desc": "전체 {total}종 `karwin7664/*` Hugging Face 체크포인트({live}종 라이브 + {inflight}종 업로드 중) 및 엔진 호환성 4개국어 카탈로그",
        "extra_group_title": "추가 체크포인트",
        "extra_group_sub": "Hugging Face API로 자동 감지된 신규 게시 체크포인트",
        "total_row": "**합계**",
        "more_in_catalog": "외 {n}종 (전체 카탈로그)",
    },
    "zh-CN": {
        "models_doc_title": "CUDAXceed — 预量化 Hugging Face 模型目录（`karwin7664`）",
        "models_doc_intro": (
            "托管于 Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664) 的全部 **{total}** 个"
            "预量化检查点完整目录（**{live}** 个已上线 + **{inflight}** 个上传中），"
            "直接依据 [`src/arch/execution_tier.h`](../src/arch/execution_tier.h) 映射至 "
            "[**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) 与全部 **10** 个架构特化分支仓库。"
        ),
        "inflight_note": (
            "> [!NOTE]\n"
            "> **上传中检查点（`{inflight}` 个）**：标注 `⏳ 上传中` 的检查点正在量化或上传中，为避免 404 链接，"
            "暂以反引号（不可点击）显示。发布完成后重新运行 `python scripts/sync_hf_catalog.py --fetch-live --sync-github` "
            "即可自动转换为可点击的上线链接。"
        ),
        "v11_note": (
            "> [!NOTE]\n"
            "> **量化格式范围（`v1.0.0` → `v1.1`）**：下表所有已上线检查点均采用经过验证的 `v1.0.0` 格式"
            "（`VTQ 1.0`、`FITQ 1.0`、`FITQ-128`、`NVFP4`、`MXFP4`、`NL3`/`NL4`、`Q8_0` 与标准 GGUF）。"
            "专用 **`FITQ 2.0`** 支持已排期在即将发布的 **`v1.1`** 版本中提供。"
        ),
        "overview_h2": "按模型家族汇总",
        "col_family": "模型家族",
        "col_scope": "范围",
        "col_count": "检查点数",
        "col_formats": "量化格式",
        "col_exec_tier": "执行层级",
        "col_repo": "Hugging Face 仓库（`karwin7664`）",
        "col_variant": "变体",
        "col_format": "格式",
        "col_size": "大小 (GiB)",
        "col_engines": "主力与兼容 Xceed 引擎",
        "col_flagship": "旗舰检查点（Standard 与 Uncensored）",
        "col_fork_models": "主力 / 推荐与兼容检查点（`karwin7664`）",
        "compat_h2": "引擎兼容性矩阵（`src/arch/execution_tier.h`）",
        "col_engine_repo": "仓库",
        "col_target_gpu": "目标 GPU 架构",
        "col_compat_total": "兼容检查点",
        "col_primary_total": "主力检查点",
        "quantizers_line": "配套量化工具链",
        "scope_moe": "MoE",
        "scope_dense": "Dense/VLM",
        "scope_all": "MoE + Dense",
        "uploading_badge": "⏳ 上传中",
        "uploading_word": "上传中",
        "live_word": "已上线",
        "variant_standard": "标准版 (Standard)",
        "variant_uncensored": "Uncensored",
        "variant_shared_sidecar": "共享旁路",
        "variant_drafter": "草稿模型",
        "variant_finetune": "微调版",
        "tier_native": "⭐ 原生特化",
        "tier_portable": "✅ 通用兼容",
        "lbl_primary": "主力",
        "lbl_standard": "标准版",
        "lbl_uncensored": "Uncensored",
        "lbl_sidecar": "共享 / Engram",
        "lbl_drafter": "草稿模型",
        "lbl_finetune": "微调版",
        "lbl_all_dense_forks": "全部 5 个 Dense + 5 个 MoE 分支",
        "lbl_other_moe_forks": "全部 5 个 MoE 分支",
        "maint_h2": "刷新与校验本目录",
        "maint_desc": (
            "本四语模型目录及全部 44 份 GitHub README（`CUDAXceed` + 10 个分支）均由 `scripts/sync_hf_catalog.py` "
            "确定性生成，并与 Hugging Face 模型卡保持双向互链："
        ),
        "hub_intro": (
            "附带 SHA-256 校验与配套推测草稿模型的精选检查点托管于 Hugging Face "
            "[**`karwin7664`**](https://huggingface.co/karwin7664) —— 共 **{total}** 个"
            "（**{live}** 个已上线 · **{inflight}** 个上传中；完整四语目录：{doc_links}）："
        ),
        "hub_footer": (
            "- **完整 {total} 模型四语目录**：{doc_links} · 亦可通过 `vx pull --list` 拉取按显存匹配的预设。\n"
            "- **双向自动同步**：运行 `python scripts/sync_hf_catalog.py --fetch-live --sync-github` "
            "即可保持 GitHub 目录与 Hugging Face 模型卡实时同步。"
        ),
        "fork_h2": "预量化 Hugging Face 模型（`karwin7664`）",
        "fork_intro_moe": (
            "**{repo}** 兼容 Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664) 下的 **{total}** 个"
            "预量化检查点（**{live}** 个已上线 + **{inflight}** 个上传中；其中 **{primary}** 个为本架构主力目标，"
            "依据 `src/arch/execution_tier.h`）。上传中的仓库在发布前以反引号显示，不提供 404 链接。"
        ),
        "fork_intro_dense": (
            "**{repo}** 为精简 **通用 Dense 与 VLM 专用** 引擎，兼容 Hugging Face "
            "[**`karwin7664`**](https://huggingface.co/karwin7664) 下的 **{total}** 个 Dense/VLM 检查点"
            "（全部 **{live}** 个已上线；不包含 MoE 模型 —— 如需 MoE + Dense 请前往兄弟仓库 "
            "[**{sibling}**]({sibling_url})）。"
        ),
        "fork_footer_moe": (
            "- **完整 {all_total} 模型四语目录（本地）**：{local_links}\n"
            "- **上游目录与量化工具**：[**CUDAXceed `docs/MODELS.zh-CN.md`**]({upstream_doc_url}) · "
            "[**VTQ**](https://github.com/wjsghk7664/VTQ) · "
            "[**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) · "
            "[**fitq-engram-assembler**](https://github.com/wjsghk7664/fitq-engram-assembler) · "
            "`vx pull --list`"
        ),
        "fork_footer_dense": (
            "- **完整四语模型目录（`CUDAXceed`）**：{upstream_links}\n"
            "- **配套量化工具与完整 MoE 兄弟仓库**："
            "[**VTQ**](https://github.com/wjsghk7664/VTQ) · "
            "[**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) · "
            "[**{sibling}**]({sibling_url})"
        ),
        "license_h2": "## 许可证",
        "hub_section_h2": "## 预量化配套模型库",
        "docmap_h2": "## 文档导航",
        "docmap_models_desc": "全部 {total} 个 `karwin7664/*` Hugging Face 检查点（{live} 个已上线 + {inflight} 个上传中）与引擎兼容性四语完整目录",
        "extra_group_title": "其他检查点",
        "extra_group_sub": "通过 Hugging Face API 自动发现的新发布检查点",
        "total_row": "**总计**",
        "more_in_catalog": "另见完整目录 +{n} 个",
    },
    "ja": {
        "models_doc_title": "CUDAXceed — 事前量子化 Hugging Face モデルカタログ（`karwin7664`）",
        "models_doc_intro": (
            "Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664) で公開されている全 **{total}** 件の"
            "事前量子化チェックポイント（公開済み **{live}** 件 + アップロード中 **{inflight}** 件）の完全カタログです。"
            "すべてのエンジン互換性は [`src/arch/execution_tier.h`](../src/arch/execution_tier.h) に基づき "
            "[**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) および全 **10** 特化アーキテクチャフォークに対応付けられています。"
        ),
        "inflight_note": (
            "> [!NOTE]\n"
            "> **アップロード中のチェックポイント（`{inflight}` 件）**：`⏳ アップロード中` と記載されたリポジトリは現在量子化・"
            "アップロード中であり、404 リンクを防ぐためバッククォート（非リンク）で表記しています。公開完了後に "
            "`python scripts/sync_hf_catalog.py --fetch-live --sync-github` を再実行すると自動で公開リンクに切り替わります。"
        ),
        "v11_note": (
            "> [!NOTE]\n"
            "> **量子化フォーマット範囲（`v1.0.0` → `v1.1`）**：以下の公開済みチェックポイントはすべて検証済みの `v1.0.0` "
            "フォーマット（`VTQ 1.0`、`FITQ 1.0`、`FITQ-128`、`NVFP4`、`MXFP4`、`NL3`/`NL4`、`Q8_0`、標準 GGUF）で提供されています。"
            "専用 **`FITQ 2.0`** サポートは次期 **`v1.1`** リリースで導入予定です。"
        ),
        "overview_h2": "モデルファミリー別カタログ概要",
        "col_family": "モデルファミリー",
        "col_scope": "スコープ",
        "col_count": "チェックポイント数",
        "col_formats": "フォーマット",
        "col_exec_tier": "実行ティア",
        "col_repo": "Hugging Face リポジトリ（`karwin7664`）",
        "col_variant": "バリアント",
        "col_format": "フォーマット",
        "col_size": "サイズ (GiB)",
        "col_engines": "主要・対応 Xceed エンジン",
        "col_flagship": "主要チェックポイント（Standard・Uncensored）",
        "col_fork_models": "主要 / 推奨・対応チェックポイント（`karwin7664`）",
        "compat_h2": "エンジン互換性マトリクス（`src/arch/execution_tier.h`）",
        "col_engine_repo": "リポジトリ",
        "col_target_gpu": "対象 GPU アーキテクチャ",
        "col_compat_total": "対応チェックポイント",
        "col_primary_total": "主要チェックポイント",
        "quantizers_line": "コンパニオン量子化ツールチェーン",
        "scope_moe": "MoE",
        "scope_dense": "Dense/VLM",
        "scope_all": "MoE + Dense",
        "uploading_badge": "⏳ アップロード中",
        "uploading_word": "アップロード中",
        "live_word": "公開済み",
        "variant_standard": "標準 (Standard)",
        "variant_uncensored": "Uncensored",
        "variant_shared_sidecar": "共有サイドカー",
        "variant_drafter": "ドラフター",
        "variant_finetune": "ファインチューン",
        "tier_native": "⭐ ネイティブ特化",
        "tier_portable": "✅ ポータブル互換",
        "lbl_primary": "主要",
        "lbl_standard": "標準",
        "lbl_uncensored": "Uncensored",
        "lbl_sidecar": "共有 / Engram",
        "lbl_drafter": "ドラフター",
        "lbl_finetune": "ファインチューン",
        "lbl_all_dense_forks": "全 5 Dense + 5 MoE フォーク",
        "lbl_other_moe_forks": "全 5 MoE フォーク",
        "maint_h2": "カタログの更新と検証",
        "maint_desc": (
            "この 4 言語カタログと全 44 件の GitHub README（`CUDAXceed` + 10 フォーク）は `scripts/sync_hf_catalog.py` "
            "により決定論的に生成され、Hugging Face モデルカードと双方向リンクされます："
        ),
        "hub_intro": (
            "SHA-256 検証済み・投機ドラフター同梱の厳選チェックポイントは Hugging Face "
            "[**`karwin7664`**](https://huggingface.co/karwin7664) で公開しています — 全 **{total}** 件"
            "（公開済み **{live}** 件 · アップロード中 **{inflight}** 件；4 言語完全カタログ：{doc_links}）："
        ),
        "hub_footer": (
            "- **全 {total} チェックポイント 4 言語完全カタログ**：{doc_links} · `vx pull --list` から VRAM 別プリセットを取得可能。\n"
            "- **双方向自動同期**：`python scripts/sync_hf_catalog.py --fetch-live --sync-github` により "
            "GitHub カタログと Hugging Face モデルカードを常に同期できます。"
        ),
        "fork_h2": "事前量子化 Hugging Face モデル（`karwin7664`）",
        "fork_intro_moe": (
            "**{repo}** は Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664) の対応チェックポイント "
            "**{total}** 件（公開済み **{live}** 件 + アップロード中 **{inflight}** 件、本アーキテクチャ主要ターゲット **{primary}** 件、"
            "`src/arch/execution_tier.h` 準拠）をサポートしています。アップロード中のリポジトリは公開完了までバッククォート表記とし 404 リンクを防いでいます。"
        ),
        "fork_intro_dense": (
            "**{repo}** は軽量 **汎用 Dense & VLM 専用** エンジンとして Hugging Face "
            "[**`karwin7664`**](https://huggingface.co/karwin7664) の対応 Dense/VLM チェックポイント **{total}** 件"
            "（全 **{live}** 件公開済み）をサポートします（MoE モデルは除外 — MoE + Dense 統合は兄弟リポジトリ "
            "[**{sibling}**]({sibling_url}) を参照してください）。"
        ),
        "fork_footer_moe": (
            "- **全 {all_total} チェックポイント 4 言語カタログ（ローカル）**：{local_links}\n"
            "- **アップストリームカタログ・量子化ツール**：[**CUDAXceed `docs/MODELS.ja.md`**]({upstream_doc_url}) · "
            "[**VTQ**](https://github.com/wjsghk7664/VTQ) · "
            "[**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) · "
            "[**fitq-engram-assembler**](https://github.com/wjsghk7664/fitq-engram-assembler) · "
            "`vx pull --list`"
        ),
        "fork_footer_dense": (
            "- **4 言語完全モデルカタログ（`CUDAXceed`）**：{upstream_links}\n"
            "- **コンパニオン量子化ツール・フル MoE 兄弟リポジトリ**："
            "[**VTQ**](https://github.com/wjsghk7664/VTQ) · "
            "[**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) · "
            "[**{sibling}**]({sibling_url})"
        ),
        "license_h2": "## ライセンス",
        "hub_section_h2": "## 事前量子化コンパニオンモデルハブ",
        "docmap_h2": "## ドキュメントマップ",
        "docmap_models_desc": "全 {total} 件の `karwin7664/*` Hugging Face チェックポイント（公開済み {live} 件 + アップロード中 {inflight} 件）とエンジン互換性の 4 言語カタログ",
        "extra_group_title": "追加チェックポイント",
        "extra_group_sub": "Hugging Face API 経由で自動検出された新規公開チェックポイント",
        "total_row": "**合計**",
        "more_in_catalog": "ほか {n} 件（完全カタログ参照）",
    },
}

# ---------------------------------------------------------------------------
# Repo Classification (verbatim compatibility logic from execution_tier.h)
# ---------------------------------------------------------------------------


def _arch_prefix(engine_name: str) -> str:
    for prefix in ("Volta", "Turing", "Ampere", "Ada", "Blackwell"):
        if engine_name.startswith(prefix):
            return prefix
    return "Hub"


def classify_repo(repo_id: str) -> Dict[str, Any]:
    """Classify a `karwin7664/*` HF repo into exact engine/quantizer compatibility metadata."""
    name = repo_id.split("/")[-1]
    nl = name.lower()

    if any(k in nl for k in ("dflash2", "dmtp")):
        variant = "drafter"
    elif nl.endswith("-shared") or "engram-fitq" in nl:
        variant = "shared_sidecar"
    elif "meromero" in nl:
        variant = "finetune"
    elif any(k in nl for k in ("uncensored", "abliterated", "heretic")):
        variant = "uncensored"
    else:
        variant = "standard"

    if "muse-glimmer" in nl:
        family, scope, exec_family = "Muse-Glimmer-1.5-30B", "dense", "Dense"
    elif "gemma-4-12b" in nl:
        family, scope, exec_family = "Gemma-4-12B-it", "dense", "Dense"
    elif "gemma-4-31b" in nl:
        family, scope, exec_family = "Gemma-4-31B-it", "dense", "Dense"
    elif "g4-meromero" in nl:
        family, scope, exec_family = "G4-MeroMero-31B", "dense", "Dense"
    elif "llama-3.3-70b" in nl:
        family, scope, exec_family = "Llama-3.3-70B-Instruct", "dense", "Dense"
    elif "qwen3-32b" in nl:
        family, scope, exec_family = "Qwen3-32B", "dense", "Dense"
    elif "gemma-4-26b-a4b" in nl:
        family, scope, exec_family = "Gemma-4-26B-A4B", "moe", "Gemma4Moe"
    elif "hy4.1-flash" in nl:
        family, scope, exec_family = "Hy4.1-flash", "moe", "HyV4Flash"
    elif "deepseek-v4.1-flash" in nl:
        family, scope, exec_family = "DeepSeek-V4.1-Flash-1214", "moe", "DeepSeekV41"
    elif "nemochonk-flash-422b" in nl:
        family, scope, exec_family = "NemoChonk-Flash-422B", "moe", "Mistral5"
    elif "nemochonk-nano-95b" in nl:
        family, scope, exec_family = "NemoChonk-Nano-95B", "moe", "Mistral5"
    elif "qwen4-35b-a3b" in nl:
        family, scope, exec_family = "Qwen4-35B-A3B", "moe", "Qwen4Exp"
    elif "vx-p6" in nl or "qwen3.8-flash-next" in nl:
        family, scope, exec_family = "Qwen3.8-Flash-Next (VX-P6)", "moe", "Qwen4Exp"
    elif any(k in nl for k in ("moe", "a3b", "a4b", "a7b", "a24b")):
        family, scope, exec_family = name, "moe", "Qwen4Exp"
    else:
        family, scope, exec_family = name, "dense", "Dense"

    quantizers: List[str] = []
    force_portable = set()

    if variant == "drafter":
        qfmt = "Speculative Drafter (DFlash2)" if "dflash2" in nl else "Speculative Drafter (DMTP)"
        primary = ["CUDAXceed", "VoltaXceed", "TuringXceed", "AmpereXceed", "AdaXceed", "BlackwellXceed"]
        compat: List[str] = []
    elif scope == "dense":
        if name.startswith("AX-Muse-") and "nvfp4" in nl:
            qfmt = "NVFP4 (Pure QAT GGUF)"
            primary = ["CUDAXceed", "AdaXceed-Dense"]
            compat = ["BlackwellXceed-Dense", "AdaXceed", "BlackwellXceed"]
        elif name.startswith("BX-"):
            if "nvfp4-vtq" in nl:
                qfmt = "NVFP4 + VTQ 1.0 Hybrid (GGUF)"
                quantizers = ["VTQ"]
            elif "dflash-vtq" in nl:
                qfmt = "VTQ 1.0 + DFlash (GGUF)"
                quantizers = ["VTQ"]
            elif "nvfp4" in nl:
                qfmt = "NVFP4 (GGUF)"
            else:
                qfmt = "Blackwell Dense (GGUF)"
            primary = ["CUDAXceed", "BlackwellXceed-Dense"]
            compat = ["AdaXceed-Dense", "BlackwellXceed", "AdaXceed"]
        elif name.startswith("TX-") and "tq4" in nl:
            qfmt = "TuringQ TQ4 (GGUF)"
            primary = ["CUDAXceed", "TuringXceed-Dense"]
            compat = [
                "VoltaXceed-Dense", "AmpereXceed-Dense", "AdaXceed-Dense", "BlackwellXceed-Dense",
                "VoltaXceed", "TuringXceed", "AmpereXceed", "AdaXceed", "BlackwellXceed",
            ]
        elif (name.startswith("VX-") and "vtq" in nl) or ("-vtq" in nl and "nvfp4" not in nl):
            qfmt = "VTQ 1.0 (GGUF)"
            primary = ["CUDAXceed", "VoltaXceed-Dense"]
            compat = [
                "TuringXceed-Dense", "AmpereXceed-Dense", "AdaXceed-Dense", "BlackwellXceed-Dense",
                "VoltaXceed", "TuringXceed", "AmpereXceed", "AdaXceed", "BlackwellXceed",
            ]
            quantizers = ["VTQ"]
        elif "fitq" in nl:
            if name.startswith("AX-"):
                qfmt = "FITQ (GGUF)"
                primary = ["CUDAXceed", "AmpereXceed-Dense", "VoltaXceed-Dense"]
            elif "sm70" in nl:
                qfmt = "FITQ 1.0 (.fitq)"
                primary = ["CUDAXceed", "VoltaXceed-Dense", "AmpereXceed-Dense"]
            else:
                qfmt = "FITQ 1.0 (.fitq)"
                primary = ["CUDAXceed", "AmpereXceed-Dense", "VoltaXceed-Dense"]
            compat = [
                "TuringXceed-Dense", "AdaXceed-Dense", "BlackwellXceed-Dense",
                "VoltaXceed", "TuringXceed", "AmpereXceed", "AdaXceed", "BlackwellXceed",
            ]
            quantizers = ["fitq-Volta"]
        else:
            qfmt = "Universal Dense (GGUF)"
            primary = [
                "CUDAXceed", "VoltaXceed-Dense", "TuringXceed-Dense",
                "AmpereXceed-Dense", "AdaXceed-Dense", "BlackwellXceed-Dense",
            ]
            compat = ["VoltaXceed", "TuringXceed", "AmpereXceed", "AdaXceed", "BlackwellXceed"]
    else:
        if "mxfp4" in nl and name.startswith("BX-"):
            qfmt = "MXFP4 MoE + Q8_0 Dense (GGUF)"
            primary = ["CUDAXceed", "BlackwellXceed"]
            compat = ["AdaXceed", "AmpereXceed", "TuringXceed", "VoltaXceed"]
            force_portable = {"AdaXceed", "AmpereXceed", "TuringXceed", "VoltaXceed"}
        elif "fitq" in nl:
            if exec_family == "Gemma4Moe":
                qfmt = "FITQ 1.0 (.fitq)"
                primary = ["CUDAXceed", "AmpereXceed", "TuringXceed", "AdaXceed"]
                compat = ["VoltaXceed", "BlackwellXceed"]
                quantizers = ["fitq-Volta"]
            elif exec_family == "DeepSeekV41":
                qfmt = "FITQ 1.0 Engram Sidecar (.fitq)" if "engram" in nl else "FITQ 1.0 (.fitq)"
                primary = ["CUDAXceed", "AmpereXceed", "VoltaXceed"]
                compat = ["AdaXceed", "BlackwellXceed", "TuringXceed"]
                quantizers = ["fitq-Volta", "fitq-engram-assembler"]
            else:
                qfmt = "FITQ-128 (GGUF)" if name.startswith("VX-") else "FITQ 1.0 (.fitq)"
                primary = ["CUDAXceed", "AmpereXceed", "VoltaXceed", "TuringXceed"]
                compat = ["AdaXceed", "BlackwellXceed"]
                quantizers = ["fitq-Volta"]
        elif "vtq" in nl or (name.startswith("VX-") and nl.endswith("-shared")):
            qfmt = "Shared Sidecars (GGUF)" if nl.endswith("-shared") else "VTQ 1.0 (GGUF)"
            if exec_family == "DeepSeekV41":
                primary = ["CUDAXceed", "VoltaXceed"]
                compat = ["AmpereXceed", "AdaXceed", "BlackwellXceed", "TuringXceed"]
            else:
                primary = ["CUDAXceed", "VoltaXceed"]
                compat = ["TuringXceed", "AmpereXceed", "AdaXceed", "BlackwellXceed"]
            quantizers = ["VTQ"]
        elif any(k in nl for k in ("-nl3-", "-nl4", "-q8_0", "-t4-", "-t5-", "-t6-")):
            if "-nl3-" in nl:
                qfmt = "NL3 Custom (GGUF)"
            elif "-nl4" in nl:
                qfmt = "NL4 Custom (GGUF)"
            elif "-q8_0" in nl:
                qfmt = "Q8_0 (GGUF)"
            else:
                qfmt = "Mixed K/IQ Tier (GGUF)"
            primary = ["CUDAXceed", "VoltaXceed", "TuringXceed", "AmpereXceed", "AdaXceed", "BlackwellXceed"]
            compat = []
        else:
            qfmt = "MoE Checkpoint (GGUF)"
            primary = ["CUDAXceed", "VoltaXceed", "TuringXceed", "AmpereXceed", "AdaXceed", "BlackwellXceed"]
            compat = []

    m = re.search(
        r"(\d+(?:\.\d+)?bpw(?:-tp\d+)?|mixed-160g|Win12G|Win16G|16G-32k|80G-256k-bf16kv|sm70-16G-32k|"
        r"NL3-CNY256|NL3-XXS|NL4|Q8_0|T4-IQ4XS-IQ4NL|T5-Q5K-Q51|T6-Q6K-Q80|VTQ-T3|MXFP4|NVFP4-VTQ|"
        r"NVFP4|Shared|DFlash2-B16|DMTP-B16|DMTP-v3|DMTP-v4|dflash2-gen3|dmtp-b16|dmtp)",
        name,
        re.I,
    )
    tier = m.group(1) if m else qfmt

    native_archs = NATIVE_ARCHS_BY_EXEC_FAMILY[exec_family]
    engine_tiers: Dict[str, str] = {}
    for eng in primary:
        if eng == "CUDAXceed":
            engine_tiers[eng] = "primary_hub"
        else:
            engine_tiers[eng] = "primary_native" if _arch_prefix(eng) in native_archs else "primary_portable"
    for eng in compat:
        if eng in force_portable or _arch_prefix(eng) not in native_archs:
            engine_tiers[eng] = "compatible_portable"
        else:
            engine_tiers[eng] = "compatible_native"

    return {
        "repo_id": repo_id,
        "name": name,
        "model_family": family,
        "execution_family": exec_family,
        "scope": scope,
        "variant": variant,
        "quant_format": qfmt,
        "tier": tier,
        "primary_engines": primary,
        "compatible_engines": compat,
        "all_engines": primary + compat,
        "engine_tiers": engine_tiers,
        "quantizers": quantizers,
    }


# ---------------------------------------------------------------------------
# Catalog Loading & Live Hugging Face API Fetch
# ---------------------------------------------------------------------------


def _http_get_json(url: str, token: Optional[str] = None, timeout: int = 30) -> Any:
    headers = {"User-Agent": "CUDAXceed-Catalog-Sync/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_live_catalog(
    author: str = "karwin7664",
    in_flight_repos: Sequence[str] = (),
    token: Optional[str] = None,
    with_sizes: bool = False,
) -> Dict[str, Any]:
    """Fetch live HF models under `author` and merge any unpublished `--in-flight` entries."""
    q = urllib.parse.urlencode({"author": author, "limit": 500, "full": "true"})
    raw_models = _http_get_json(f"https://huggingface.co/api/models?{q}", token=token)
    rows: List[Dict[str, Any]] = []
    seen: set = set()

    for item in sorted(raw_models, key=lambda x: str(x.get("id", "")).lower()):
        rid = str(item.get("id", "")).strip()
        if not rid:
            continue
        seen.add(rid.lower())
        cls = classify_repo(rid)
        siblings = item.get("siblings") or []
        total_bytes = sum(int(s.get("size") or 0) for s in siblings)
        if with_sizes and total_bytes == 0:
            try:
                detail = _http_get_json(
                    f"https://huggingface.co/api/models/{urllib.parse.quote(rid, safe='/')}?blobs=true",
                    token=token,
                )
                siblings = detail.get("siblings") or siblings
                total_bytes = sum(int(s.get("size") or 0) for s in siblings)
            except Exception:
                pass
        rows.append({
            "repo_id": rid,
            "name": rid.split("/")[-1],
            "url": f"https://huggingface.co/{rid}",
            "status": "live",
            "gcp_step": None,
            **cls,
            "file_count": len(siblings),
            "total_bytes": total_bytes,
            "total_gib": round(total_bytes / (1024 ** 3), 2) if total_bytes > 0 else 0.0,
            "downloads": int(item.get("downloads") or 0),
            "likes": int(item.get("likes") or 0),
            "last_modified": str(item.get("lastModified") or ""),
            "tags": list(item.get("tags") or []),
        })

    for raw_rid in in_flight_repos:
        rid = raw_rid.strip()
        if not rid:
            continue
        if "/" not in rid:
            rid = f"{author}/{rid}"
        if rid.lower() in seen:
            # Already published on HF — automatically promoted to live!
            continue
        seen.add(rid.lower())
        cls = classify_repo(rid)
        rows.append({
            "repo_id": rid,
            "name": rid.split("/")[-1],
            "url": f"https://huggingface.co/{rid}",
            "status": "in_flight",
            "gcp_step": None,
            **cls,
            "file_count": 0,
            "total_bytes": 0,
            "total_gib": 0.0,
            "downloads": 0,
            "likes": 0,
            "last_modified": "",
            "tags": [],
        })

    rows.sort(key=lambda r: r["repo_id"].lower())
    live_count = sum(1 for r in rows if r["status"] == "live")
    per_engine_compat = Counter(e for r in rows for e in r["all_engines"])
    per_engine_primary = Counter(e for r in rows for e in r["primary_engines"])
    return {
        "schema_version": "1.0",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_repos": len(rows),
        "live_count": live_count,
        "in_flight_count": len(rows) - live_count,
        "engines": ENGINE_META,
        "quantizers": QUANTIZER_META,
        "summary": {
            "per_engine_compatible_count": {k: per_engine_compat[k] for k in ENGINE_META},
            "per_engine_primary_count": {k: per_engine_primary[k] for k in ENGINE_META},
        },
        "repos": rows,
    }


def load_catalog(path: Path) -> Dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    # Ensure every entry has derived fields consistent with classify_repo
    for r in doc.get("repos", []):
        if "all_engines" not in r:
            r.update(classify_repo(r["repo_id"]))
        if "url" not in r:
            r["url"] = f"https://huggingface.co/{r['repo_id']}"
        if "status" not in r:
            r["status"] = "live"
    return doc


# ---------------------------------------------------------------------------
# Formatting & Sorting Helpers for Markdown Generation
# ---------------------------------------------------------------------------


def write_text_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def _bpw_sort_key(name: str) -> Tuple[int, float, str]:
    m = re.search(r"(\d+(?:\.\d+)?)bpw", name, re.I)
    if m:
        return (0, float(m.group(1)), name.lower())
    return (1, 0.0, name.lower())


def _variant_order(variant: str) -> int:
    return {
        "shared_sidecar": 0,
        "standard": 1,
        "finetune": 2,
        "uncensored": 3,
        "drafter": 4,
    }.get(variant, 9)


def sort_repos(repos: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        repos,
        key=lambda r: (
            _variant_order(r["variant"]),
            0 if r["status"] == "live" else 1,
            r["quant_format"].lower(),
            _bpw_sort_key(r["name"]),
        ),
    )


def format_repo_ref(repo: Dict[str, Any], lang: str, label: Optional[str] = None, bold: bool = False) -> str:
    """Render a live repo as a clickable HF link, or an in-flight repo in backticks with uploading badge."""
    t = I18N[lang]
    if repo["status"] == "live":
        disp = label or repo["name"]
        link = f"[{disp}]({repo['url']})"
        return f"**{link}**" if bold else link
    return f"`{repo['repo_id']}` ({t['uploading_badge']})"


def format_size(repo: Dict[str, Any], lang: str) -> str:
    t = I18N[lang]
    if repo["status"] != "live":
        return t["uploading_badge"]
    gib = float(repo.get("total_gib") or 0.0)
    if gib <= 0.0:
        return "—"
    return f"`{gib:.2f} GiB`"


def format_variant(variant: str, lang: str) -> str:
    t = I18N[lang]
    return t.get(f"variant_{variant}", variant)


def format_engines_cell(repo: Dict[str, Any], lang: str) -> str:
    t = I18N[lang]
    prim = [e for e in repo["primary_engines"] if e != "CUDAXceed"]
    comp = [e for e in repo["compatible_engines"] if e != "CUDAXceed"]

    def _short_list(names: List[str]) -> str:
        return ", ".join(f"`{n}`" for n in names)

    if repo["scope"] == "dense":
        dense_all = [e for e in repo["all_engines"] if e.endswith("-Dense")]
        moe_all = [e for e in repo["all_engines"] if e in MOE_FORKS]
        prim_str = _short_list(prim) if prim else "`CUDAXceed`"
        if len(dense_all) == 5 and len(moe_all) == 5:
            return f"⭐ `CUDAXceed`, {prim_str} · ✅ {t['lbl_all_dense_forks']}"
        return f"⭐ `CUDAXceed`, {prim_str} · ✅ {_short_list(comp)}"
    else:
        if len(prim) == 5 and not comp:
            return f"⭐ `CUDAXceed` + {t['lbl_other_moe_forks']}"
        prim_str = _short_list(prim) if prim else "`CUDAXceed`"
        comp_str = _short_list(comp)
        return f"⭐ `CUDAXceed`, {prim_str}" + (f" · ✅ {comp_str}" if comp_str else "")


def short_label_for_repo(repo: Dict[str, Any]) -> str:
    """Produce a concise, unambiguous inline link label for compact README tables."""
    name = repo["name"]
    nl = name.lower()
    fam = repo["model_family"]

    if fam == "NemoChonk-Flash-422B":
        if "mxfp4" in nl:
            return "BX-MXFP4"
        if "fitq" in nl:
            return "AX-FITQ"
        return "VX-VTQ mixed-160g"

    if fam == "Hy4.1-flash":
        if nl.endswith("-shared"):
            return "Shared"
        m = re.search(r"(\d+(?:\.\d+)?bpw)", name, re.I)
        return f"VTQ {m.group(1)}" if m else name

    if fam == "DeepSeek-V4.1-Flash-1214":
        if nl.endswith("-shared"):
            return "VX-Shared"
        if "engram" in nl:
            return "Engram-FITQ 4.0bpw"
        if "vtq" in nl:
            return "VX-VTQ-T3"
        m = re.search(r"(\d+(?:\.\d+)?bpw(?:-tp\d+)?)", name, re.I)
        return f"FITQ {m.group(1)}" if m else name

    if fam == "NemoChonk-Nano-95B":
        if "mxfp4" in nl:
            return "BX-MXFP4"
        m = re.search(r"(\d+(?:\.\d+)?bpw)", name, re.I)
        bpw = m.group(1) if m else repo["tier"]
        if "vtq" in nl:
            return f"VTQ {bpw}"
        return f"FITQ {bpw}"

    if fam == "Qwen3.8-Flash-Next (VX-P6)":
        if repo["variant"] == "drafter":
            if "dflash2" in nl:
                return "DFlash2-gen3"
            if "dmtp-b16" in nl:
                return "DMTP-B16"
            return "DMTP-B8"
        if "80g-256k" in nl:
            return "FITQ 80G-256k"
        if "fitq-3.25bpw-tp2" in nl:
            return "FITQ 3.25bpw-tp2"
        if "fitq-3.25bpw" in nl:
            return "FITQ 3.25bpw"
        m = re.search(r"-(FITQ|VTQ)-(\d+(?:\.\d+)?bpw)$", name, re.I)
        if m:
            return f"{m.group(1).upper()} {m.group(2)}"
        for tok in ("NL3-CNY256", "NL3-XXS", "NL4", "T4-IQ4XS-IQ4NL", "T5-Q5K-Q51", "T6-Q6K-Q80", "Q8_0"):
            if tok.lower() in nl:
                return tok
        return name

    if fam == "Qwen4-35B-A3B":
        if repo["variant"] == "drafter":
            m = re.search(r"(DFlash2-B16|DMTP-B16|DMTP-v\d+)", name, re.I)
            return m.group(1) if m else name
        if "q8_0" in nl:
            return "Q8_0"
        m = re.search(r"-(FITQ|VTQ)-(\d+(?:\.\d+)?bpw)$", name, re.I)
        if m:
            tag = "FITQ-128" if (m.group(1).upper() == "FITQ" and name.startswith("VX-")) else m.group(1).upper()
            return f"{tag} {m.group(2)}"
        return name

    if fam == "Gemma-4-26B-A4B":
        m = re.search(r"(\d+(?:\.\d+)?bpw)", name, re.I)
        bpw = m.group(1) if m else ""
        if "heretic" in nl:
            return f"Heretic FITQ {bpw}"
        return f"FITQ {bpw}"

    # Dense families
    if fam == "Muse-Glimmer-1.5-30B":
        if name.startswith("AX-Muse-") and "nvfp4" in nl:
            return "AX-NVFP4"
        if "win12g" in nl:
            return "BX-Win12G NVFP4+VTQ"
        if "win16g" in nl:
            return "BX-Win16G NVFP4+VTQ"
        if "fitq-16g-32k" in nl:
            return "FITQ 16G-32k"
        m = re.search(r"-(FITQ|VTQ)-(\d+(?:\.\d+)?bpw)$", name, re.I)
        if m:
            return f"{m.group(1).upper()} {m.group(2)}"
        if nl.endswith("-vtq"):
            return "VX-VTQ"
        return name

    if fam == "G4-MeroMero-31B":
        if "v2" in nl:
            m = re.search(r"(\d+(?:\.\d+)?bpw(?:-tp\d+)?)", name, re.I)
            return f"v2 FITQ {m.group(1)}" if m else name
        m = re.search(r"(\d+(?:\.\d+)?bpw)", name, re.I)
        return f"v1 FITQ {m.group(1)}" if m else name

    if fam == "Gemma-4-31B-it":
        if "win12g" in nl:
            return "BX-Win12G DFlash-VTQ"
        if "win16g" in nl:
            return "BX-Win16G DFlash-VTQ"
        if "nvfp4-vtq" in nl:
            return "BX-NVFP4+VTQ"
        if name.startswith("AX-"):
            return "AX-FITQ"
        if name.startswith("VX-"):
            return "VX-VTQ"
        return name

    if fam == "Gemma-4-12B-it":
        if "sm70-16g-32k" in nl:
            return "FITQ sm70-16G-32k"
        if "nvfp4" in nl:
            return "BX-NVFP4"
        if name.startswith("AX-"):
            return "AX-FITQ"
        if name.startswith("VX-"):
            return "VX-VTQ"
        return name

    if fam in ("Llama-3.3-70B-Instruct", "Qwen3-32B"):
        if "nvfp4-vtq" in nl:
            return "BX-NVFP4+VTQ"
        if name.startswith("AX-"):
            return "AX-FITQ"
        if name.startswith("VX-"):
            return "VX-VTQ"
        return name

    return name


def _format_count_badge(total: int, live: int, inflight: int, lang: str) -> str:
    t = I18N[lang]
    if inflight > 0:
        return f"**{total}** (`{live}` {t['live_word']} · `{inflight}` {t['uploading_word']})"
    return f"**{total}** (`{live}` {t['live_word']})"


def _lang_nav_bar(active_lang: str, file_map: Dict[str, str], prefix: str = "") -> str:
    parts = []
    for lg in LANGS:
        lbl = LANG_LABEL[lg]
        if lg == active_lang:
            parts.append(f"<strong>{lbl}</strong>")
        else:
            parts.append(f'<a href="{prefix}{file_map[lg]}">{lbl}</a>')
    return '<p align="center">\n  ' + " &nbsp;|&nbsp; ".join(parts) + "\n</p>"


def _doc_links_inline(active_lang: str, prefix: str = "docs/") -> str:
    order = [active_lang] + [lg for lg in LANGS if lg != active_lang]
    parts = []
    for idx, lg in enumerate(order):
        fn = MODELS_DOC_BY_LANG[lg]
        lbl = f"docs/{fn}" if idx == 0 else LANG_LABEL[lg]
        parts.append(f"**[{lbl}]({prefix}{fn})**")
    return " · ".join(parts)


# ---------------------------------------------------------------------------
# Generator 1: 4-Language docs/MODELS.{md,ko.md,zh-CN.md,ja.md}
# ---------------------------------------------------------------------------


def _render_repo_table(repos: Sequence[Dict[str, Any]], lang: str) -> List[str]:
    t = I18N[lang]
    lines = [
        f"| {t['col_repo']} | {t['col_variant']} | {t['col_format']} | {t['col_size']} | {t['col_engines']} |",
        "| :--- | :--- | :--- | ---: | :--- |",
    ]
    for r in sort_repos(repos):
        ref = format_repo_ref(r, lang)
        var = format_variant(r["variant"], lang)
        fmt = f"`{r['quant_format']}`"
        sz = format_size(r, lang)
        eng = format_engines_cell(r, lang)
        lines.append(f"| {ref} | {var} | {fmt} | {sz} | {eng} |")
    return lines


def render_models_doc(catalog: Dict[str, Any], lang: str) -> str:
    t = I18N[lang]
    repos = catalog["repos"]
    total = len(repos)
    live = sum(1 for r in repos if r["status"] == "live")
    inflight = total - live

    by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in repos:
        by_family[r["model_family"]].append(r)

    known_families = set()
    for g in CATALOG_GROUPS:
        known_families.update(g["families"])
    extra_repos = [r for r in repos if r["model_family"] not in known_families]

    out: List[str] = []
    out.append(f"# {t['models_doc_title']}")
    out.append("")
    out.append(_lang_nav_bar(lang, MODELS_DOC_BY_LANG))
    out.append("")
    out.append(t["models_doc_intro"].format(total=total, live=live, inflight=inflight))
    out.append("")
    if inflight > 0:
        out.append(t["inflight_note"].format(inflight=inflight))
        out.append("")
    out.append(t["v11_note"])
    out.append("")
    out.append("---")
    out.append("")

    # Overview table
    out.append(f"## {t['overview_h2']}")
    out.append("")
    out.append(f"| # | {t['col_family']} | {t['col_scope']} | {t['col_count']} | {t['col_formats']} |")
    out.append("| ---: | :--- | :--- | :--- | :--- |")
    for idx, g in enumerate(CATALOG_GROUPS, 1):
        grp_repos = [r for fam in g["families"] for r in by_family.get(fam, [])]
        g_live = sum(1 for r in grp_repos if r["status"] == "live")
        g_inf = len(grp_repos) - g_live
        scope_lbl = t["scope_moe"] if g["scope"] == "moe" else t["scope_dense"]
        out.append(
            f"| {idx} | [**{g['title'][lang]}**](#{g['anchor']}) | `{scope_lbl}` | "
            f"{_format_count_badge(len(grp_repos), g_live, g_inf, lang)} | {g['formats_short']} |"
        )
    if extra_repos:
        e_live = sum(1 for r in extra_repos if r["status"] == "live")
        e_inf = len(extra_repos) - e_live
        out.append(
            f"| {len(CATALOG_GROUPS) + 1} | **{t['extra_group_title']}** | `mixed` | "
            f"{_format_count_badge(len(extra_repos), e_live, e_inf, lang)} | `GGUF` / `FITQ` |"
        )
    out.append(
        f"| — | {t['total_row']} | `{t['scope_all']}` | "
        f"{_format_count_badge(total, live, inflight, lang)} | `VTQ 1.0`, `FITQ 1.0`, `FITQ-128`, `NVFP4`, `MXFP4`, `GGUF` |"
    )
    out.append("")
    out.append("---")
    out.append("")

    # Engine compatibility matrix
    out.append(f"## {t['compat_h2']}")
    out.append("")
    out.append(
        f"| {t['col_engine_repo']} | {t['col_target_gpu']} | {t['col_scope']} | "
        f"{t['col_compat_total']} | {t['col_primary_total']} |"
    )
    out.append("| :--- | :--- | :--- | :--- | ---: |")
    for eng_name, meta in ENGINE_META.items():
        compat_r = [r for r in repos if eng_name in r["all_engines"]]
        prim_r = [r for r in repos if eng_name in r["primary_engines"]]
        c_live = sum(1 for r in compat_r if r["status"] == "live")
        c_inf = len(compat_r) - c_live
        scope_lbl = t["scope_all"] if meta["scope"] == "all" else t["scope_dense"]
        out.append(
            f"| [**{eng_name}**]({meta['url']}) | {meta['arch']} (`{meta['sm']}`) | `{scope_lbl}` | "
            f"{_format_count_badge(len(compat_r), c_live, c_inf, lang)} | `{len(prim_r)}` |"
        )
    out.append("")
    q_links = " · ".join(
        f"[**{qm['name']}**]({qm['url']}) ({qm['role']})" for qm in QUANTIZER_META.values()
    )
    out.append(f"- **{t['quantizers_line']}**: {q_links}")
    out.append("")
    out.append("---")
    out.append("")

    # 8 Model Family Sections
    for idx, g in enumerate(CATALOG_GROUPS, 1):
        grp_repos = [r for fam in g["families"] for r in by_family.get(fam, [])]
        g_live = sum(1 for r in grp_repos if r["status"] == "live")
        g_inf = len(grp_repos) - g_live
        out.append(f'<a id="{g["anchor"]}"></a>')
        out.append(f"## {idx}. {g['title'][lang]}")
        out.append("")
        out.append(
            f"{g['subtitle'][lang]} — {_format_count_badge(len(grp_repos), g_live, g_inf, lang)}."
        )
        out.append("")

        if g["key"] == "universal_dense":
            for sub_title, sub_fams in DENSE_SUBSECTIONS:
                sub_repos = [r for sf in sub_fams for r in by_family.get(sf, [])]
                if not sub_repos:
                    continue
                out.append(f"### {sub_title} ({len(sub_repos)})")
                out.append("")
                out.extend(_render_repo_table(sub_repos, lang))
                out.append("")
        else:
            out.extend(_render_repo_table(grp_repos, lang))
            out.append("")

        out.append("---")
        out.append("")

    if extra_repos:
        out.append(f"## {len(CATALOG_GROUPS) + 1}. {t['extra_group_title']}")
        out.append("")
        out.append(t["extra_group_sub"])
        out.append("")
        out.extend(_render_repo_table(extra_repos, lang))
        out.append("")
        out.append("---")
        out.append("")

    # Maintenance section
    out.append(f"## {t['maint_h2']}")
    out.append("")
    out.append(t["maint_desc"])
    out.append("")
    out.append("```bash")
    out.append("# Refresh directly from Hugging Face API and update CUDAXceed + 10 forks")
    out.append("python scripts/sync_hf_catalog.py --fetch-live --sync-github --cudaxceed-root . --fanout-root ../fanout")
    out.append("")
    out.append("# Verify all 44 GitHub READMEs + 4-language docs/MODELS*.md + live Hugging Face model cards")
    out.append("python scripts/sync_hf_catalog.py --fetch-live --verify-github --cudaxceed-root . --fanout-root ../fanout")
    out.append("python scripts/sync_hf_catalog.py --verify-hf")
    out.append("```")
    out.append("")

    return "\n".join(out)


# ---------------------------------------------------------------------------
# Generator 2: CUDAXceed/README*.md Companion Model Hub Block
# ---------------------------------------------------------------------------


def _pick_hub_flagships(grp_key: str, grp_repos: Sequence[Dict[str, Any]], lang: str) -> str:
    """Build concise, accurate flagship links (Standard + Uncensored + Uploading) for CUDAXceed README."""
    t = I18N[lang]
    by_name = {r["name"]: r for r in grp_repos}

    def _link_names(names: Sequence[str], bold_first: bool = False) -> List[str]:
        res = []
        for i, nm in enumerate(names):
            if nm in by_name:
                res.append(format_repo_ref(by_name[nm], lang, short_label_for_repo(by_name[nm]), bold=(bold_first and i == 0)))
        return res

    if grp_key == "nemochonk_422b":
        std = _link_names(
            ["VX-NemoChonk-Flash-422B-VTQ-mixed-160g", "AX-NemoChonk-Flash-422B-Pruned-FITQ", "BX-NemoChonk-Flash-422B-Pruned-MXFP4"],
            bold_first=True,
        )
        unc = _link_names(
            [
                "VX-NemoChonk-Flash-422B-Uncensored-VTQ-mixed-160g",
                "AX-NemoChonk-Flash-422B-Uncensored-Pruned-FITQ",
                "BX-NemoChonk-Flash-422B-Uncensored-Pruned-MXFP4",
            ]
        )
        return f"**{t['lbl_standard']}**: {' · '.join(std)}<br>**{t['lbl_uncensored']}**: {' · '.join(unc)}"

    if grp_key == "hy41_flash":
        std = _link_names(
            ["VX-Hy4.1-flash-Shared", "VX-Hy4.1-flash-VTQ-3.1bpw", "VX-Hy4.1-flash-VTQ-4.2bpw", "VX-Hy4.1-flash-VTQ-5.1bpw"],
            bold_first=False,
        )
        unc = _link_names(
            [
                "VX-Hy4.1-flash-Abliterated-Shared",
                "VX-Hy4.1-flash-Abliterated-VTQ-3.1bpw",
                "VX-Hy4.1-flash-Abliterated-VTQ-4.2bpw",
                "VX-Hy4.1-flash-Abliterated-VTQ-5.1bpw",
            ]
        )
        return f"**{t['lbl_standard']}**: {' · '.join(std)}<br>**{t['lbl_uncensored']}**: {' · '.join(unc)}"

    if grp_key == "deepseek_v41":
        side = _link_names(["VX-DeepSeek-V4.1-Flash-1214-Shared", "DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw"])
        std = _link_names(
            [
                "DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4",
                "DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4",
                "DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4",
            ]
        )
        unc = _link_names(["VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3"], bold_first=True)
        return (
            f"**{t['lbl_sidecar']}**: {' · '.join(side)}<br>"
            f"**{t['lbl_standard']}**: {' · '.join(std)} · **{t['lbl_uncensored']}**: {' · '.join(unc)}"
        )

    if grp_key == "nemochonk_95b":
        std = _link_names(
            [
                "NemoChonk-Nano-95B-A7B-Preview-FITQ-3.0bpw",
                "NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw",
                "VX-NemoChonk-Nano-95B-VTQ-3.4bpw",
                "VX-NemoChonk-Nano-95B-VTQ-4.2bpw",
            ]
        )
        unc = _link_names(
            [
                "NemoChonk-Nano-95B-A7B-Uncensored-FITQ-3.0bpw",
                "BX-NemoChonk-Nano-95B-Uncensored-MXFP4",
                "VX-NemoChonk-Nano-95B-Uncensored-VTQ-3.4bpw",
                "VX-NemoChonk-Nano-95B-Uncensored-VTQ-4.2bpw",
            ]
        )
        return f"**{t['lbl_standard']}**: {' · '.join(std)}<br>**{t['lbl_uncensored']}**: {' · '.join(unc)}"

    if grp_key == "qwen38_vxp6":
        std = _link_names(["Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2", "VX-P6-NL3-CNY256"])
        unc = _link_names(
            [
                "VX-P6-Uncensored-FITQ-3.4bpw",
                "VX-P6-Uncensored-FITQ-4.2bpw",
                "VX-P6-Uncensored-VTQ-3.4bpw",
                "VX-P6-Uncensored-Q8_0",
            ]
        )
        dr = _link_names(["vx-p6-ko-dflash2-gen3", "vx-p6-ko-dmtp-b16"])
        return (
            f"**{t['lbl_standard']}**: {' · '.join(std)} · **{t['lbl_drafter']}**: {' · '.join(dr)}<br>"
            f"**{t['lbl_uncensored']}**: {' · '.join(unc)}"
        )

    if grp_key == "qwen4_35b":
        std = _link_names(
            [
                "VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw",
                "VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw",
                "VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw",
                "VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw",
            ]
        )
        unc = _link_names(
            [
                "Qwen4-35B-A3B-Uncensored-FITQ-4.5bpw",
                "VX-Qwen4-35B-A3B-Uncensored-VTQ-4.2bpw",
            ]
        )
        dr = _link_names(["Qwen4-35B-A3B-KO-DFlash2-B16", "Qwen4-35B-A3B-KO-DMTP-B16"])
        return (
            f"**{t['lbl_standard']}**: {' · '.join(std)} · **{t['lbl_drafter']}**: {' · '.join(dr)}<br>"
            f"**{t['lbl_uncensored']}**: {' · '.join(unc)}"
        )

    if grp_key == "gemma4_26b":
        std = _link_names(["gemma-4-26B-A4B-FITQ-3.25bpw", "gemma-4-26B-A4B-it-FITQ-4.5bpw"])
        unc = _link_names(
            [
                "gemma-4-26B-A4B-it-uncensored-FITQ-3.25bpw",
                "gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw",
                "gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw",
            ]
        )
        return f"**{t['lbl_standard']}**: {' · '.join(std)}<br>**{t['lbl_uncensored']}**: {' · '.join(unc)}"

    # Universal Dense & VLM — model-clear names for the combined row
    dense_std_pairs = [
        ("AX-Muse-Glimmer-1.5-30B-NVFP4", "Muse-30B NVFP4"),
        ("Muse-Glimmer-1.5-30B-FITQ-4.5bpw", "Muse-30B FITQ"),
        ("VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw", "Muse-30B VTQ"),
        ("BX-Gemma-4-31B-it-NVFP4-VTQ", "Gemma-4-31B NVFP4+VTQ"),
        ("BX-Gemma-4-12B-it-NVFP4", "Gemma-4-12B NVFP4"),
        ("BX-Llama-3.3-70B-Instruct-NVFP4-VTQ", "Llama-3.3-70B"),
        ("AX-Qwen3-32B-FITQ", "Qwen3-32B"),
    ]
    dense_unc_pairs = [
        ("AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4", "Muse-30B Unc NVFP4"),
        ("Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw", "Muse-30B Unc FITQ"),
        ("VX-Gemma-4-31B-it-Uncensored-VTQ", "Gemma-4-31B Unc VTQ"),
        ("BX-Gemma-4-12B-it-Uncensored-NVFP4", "Gemma-4-12B Unc NVFP4"),
        ("VX-Llama-3.3-70B-Instruct-Uncensored-VTQ", "Llama-3.3-70B Unc"),
        ("VX-Qwen3-32B-Uncensored-VTQ", "Qwen3-32B Unc"),
        ("G4-MeroMero-v2-31B-FITQ-3.25bpw", "G4-MeroMero-v2-31B"),
    ]
    s_links = [
        format_repo_ref(by_name[nm], lang, lbl) for nm, lbl in dense_std_pairs if nm in by_name
    ]
    u_links = [
        format_repo_ref(by_name[nm], lang, lbl) for nm, lbl in dense_unc_pairs if nm in by_name
    ]
    return f"**{t['lbl_standard']}**: {' · '.join(s_links)}<br>**{t['lbl_uncensored']}**: {' · '.join(u_links)}"


def render_cudaxceed_hub_block(catalog: Dict[str, Any], lang: str) -> str:
    t = I18N[lang]
    repos = catalog["repos"]
    total = len(repos)
    live = sum(1 for r in repos if r["status"] == "live")
    inflight = total - live

    by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in repos:
        by_family[r["model_family"]].append(r)

    doc_links = _doc_links_inline(lang, prefix="docs/")
    local_doc = f"docs/{MODELS_DOC_BY_LANG[lang]}"

    lines: List[str] = [GH_START]
    lines.append(t["hub_intro"].format(total=total, live=live, inflight=inflight, doc_links=doc_links))
    lines.append("")
    lines.append(f"| {t['col_family']} | {t['col_count']} | {t['col_formats']} | {t['col_flagship']} |")
    lines.append("| :--- | :--- | :--- | :--- |")
    for g in CATALOG_GROUPS:
        grp_repos = [r for fam in g["families"] for r in by_family.get(fam, [])]
        g_live = sum(1 for r in grp_repos if r["status"] == "live")
        g_inf = len(grp_repos) - g_live
        fam_link = f"[**{g['title'][lang]}**]({local_doc}#{g['anchor']})"
        flagships = _pick_hub_flagships(g["key"], grp_repos, lang)
        lines.append(
            f"| {fam_link} | {_format_count_badge(len(grp_repos), g_live, g_inf, lang)} | "
            f"{g['formats_short']} | {flagships} |"
        )
    lines.append("")
    lines.append(t["hub_footer"].format(total=total, doc_links=doc_links))
    lines.append(GH_END)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Generator 3: Tailored 10-Fork README*.md Blocks
# ---------------------------------------------------------------------------


def _format_dense_family_cell(
    engine_name: str, fam_repos: Sequence[Dict[str, Any]], lang: str
) -> str:
    """Compact inline links for ALL compatible checkpoints in a Dense family."""
    t = I18N[lang]
    std = sort_repos([r for r in fam_repos if r["variant"] in ("standard", "finetune")])
    unc = sort_repos([r for r in fam_repos if r["variant"] == "uncensored"])

    def _fmt_group(items: Sequence[Dict[str, Any]]) -> str:
        # Put primary checkpoints for this engine first
        ordered = sorted(
            items,
            key=lambda r: (
                0 if engine_name in r["primary_engines"] else 1,
                r["quant_format"].lower(),
                _bpw_sort_key(r["name"]),
            ),
        )
        parts = []
        for r in ordered:
            is_prim = engine_name in r["primary_engines"]
            lbl = short_label_for_repo(r)
            ref = format_repo_ref(r, lang, lbl, bold=is_prim)
            parts.append(("⭐ " + ref) if is_prim else ref)
        return " · ".join(parts)

    segs = []
    if std:
        label = t["lbl_finetune"] if all(r["variant"] == "finetune" for r in std) else t["lbl_standard"]
        segs.append(f"**{label}**: {_fmt_group(std)}")
    if unc:
        segs.append(f"**{t['lbl_uncensored']}**: {_fmt_group(unc)}")
    return "<br>".join(segs)


def _format_moe_fork_group_cell(
    engine_name: str, grp_key: str, grp_repos: Sequence[Dict[str, Any]], lang: str
) -> str:
    """Tailored, compact, scannable checkpoint highlights for a full MoE fork."""
    t = I18N[lang]

    if grp_key == "universal_dense":
        # Pick representative native/primary Dense checkpoints compatible with THIS fork
        by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in grp_repos:
            by_fam[r["model_family"]].append(r)

        def _pick_best(fam_name: str, want_unc: bool) -> Optional[Dict[str, Any]]:
            cands = [
                r
                for r in by_fam.get(fam_name, [])
                if (r["variant"] == "uncensored") == want_unc and r["status"] == "live"
            ]
            if not cands:
                return None
            # Prefer architecture-native prefix for this fork
            arch = _arch_prefix(engine_name)
            pref_order = {
                "Volta": ("VX-", "FITQ", "AX-"),
                "Turing": ("AX-", "VX-", "FITQ"),
                "Ampere": ("AX-", "FITQ", "VX-"),
                "Ada": ("AX-Muse-", "BX-", "AX-", "VX-"),
                "Blackwell": ("BX-", "AX-Muse-", "AX-", "VX-"),
            }.get(arch, ("VX-", "AX-"))

            def _score(r: Dict[str, Any]) -> Tuple[int, int, str]:
                nm = r["name"]
                p_idx = len(pref_order)
                for idx, pf in enumerate(pref_order):
                    if nm.startswith(pf) or (pf == "FITQ" and "FITQ" in nm and not nm.startswith("AX-")):
                        p_idx = idx
                        break
                # Prefer flagship bpw (~4.x) when multiple exist
                bpw_pref = 0 if any(x in nm for x in ("4.5bpw", "4.1bpw", "Win16G", "NVFP4")) else 1
                return (p_idx, bpw_pref, nm.lower())

            cands.sort(key=_score)
            return cands[0]

        std_links = []
        unc_links = []
        short_fam = {
            "Muse-Glimmer-1.5-30B": "Muse-30B",
            "Gemma-4-31B-it": "Gemma-4-31B",
            "G4-MeroMero-31B": "MeroMero-31B",
            "Gemma-4-12B-it": "Gemma-4-12B",
            "Llama-3.3-70B-Instruct": "Llama-3.3-70B",
            "Qwen3-32B": "Qwen3-32B",
        }
        for fm in DENSE_FAMILY_ORDER:
            r_std = _pick_best(fm, False)
            if r_std:
                std_links.append(format_repo_ref(r_std, lang, f"{short_fam[fm]} ({short_label_for_repo(r_std)})"))
            r_unc = _pick_best(fm, True)
            if r_unc:
                unc_links.append(format_repo_ref(r_unc, lang, f"{short_fam[fm]} ({short_label_for_repo(r_unc)})"))
        return f"**{t['lbl_standard']}**: {' · '.join(std_links)}<br>**{t['lbl_uncensored']}**: {' · '.join(unc_links)}"

    # For MoE groups, prioritize Primary checkpoints for this engine, then compatible; always show all in-flight explicitly
    def _rank_repo(r: Dict[str, Any]) -> Tuple[int, int, str, Tuple[int, float, str]]:
        is_prim = 0 if engine_name in r["primary_engines"] else 1
        is_live = 0 if r["status"] == "live" else 1
        return (is_prim, is_live, r["quant_format"].lower(), _bpw_sort_key(r["name"]))

    sidecars = sorted([r for r in grp_repos if r["variant"] == "shared_sidecar"], key=_rank_repo)
    drafters = sorted([r for r in grp_repos if r["variant"] == "drafter"], key=_rank_repo)
    std = sorted([r for r in grp_repos if r["variant"] == "standard"], key=_rank_repo)
    unc = sorted([r for r in grp_repos if r["variant"] == "uncensored"], key=_rank_repo)

    def _summarize_list(items: Sequence[Dict[str, Any]], max_live: int = 6) -> str:
        live_items = [r for r in items if r["status"] == "live"]
        inf_items = [r for r in items if r["status"] != "live"]

        picked: List[Dict[str, Any]] = []
        if len(live_items) <= max_live:
            picked = list(live_items)
        else:
            # Pick representative ladder across formats, prioritizing this engine's primary format
            by_fmt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for r in live_items:
                by_fmt[r["quant_format"]].append(r)
            fmt_order = sorted(
                by_fmt.keys(),
                key=lambda f: (0 if any(engine_name in r["primary_engines"] for r in by_fmt[f]) else 1, f.lower()),
            )
            for fmt in fmt_order:
                arr = sorted(by_fmt[fmt], key=lambda r: _bpw_sort_key(r["name"]))
                if len(arr) <= 2:
                    picked.extend(arr)
                else:
                    # Pick low, mid/flagship, high from the ladder
                    picked.append(arr[0])
                    picked.append(arr[len(arr) // 2])
                    picked.append(arr[-1])
                if len(picked) >= max_live:
                    break
            picked = picked[:max_live]

        parts = []
        for r in picked:
            is_prim = engine_name in r["primary_engines"]
            ref = format_repo_ref(r, lang, short_label_for_repo(r), bold=is_prim)
            parts.append(("⭐ " + ref) if is_prim else ref)
        rem = len(live_items) - len(picked)
        if rem > 0:
            parts.append(f"*({t['more_in_catalog'].format(n=rem)})*")
        for r in inf_items:
            parts.append(format_repo_ref(r, lang))
        return " · ".join(parts)

    segs: List[str] = []
    if sidecars:
        segs.append(f"**{t['lbl_sidecar']}**: {_summarize_list(sidecars, max_live=4)}")
    if std:
        segs.append(f"**{t['lbl_standard']}**: {_summarize_list(std, max_live=5)}")
    if unc:
        segs.append(f"**{t['lbl_uncensored']}**: {_summarize_list(unc, max_live=5)}")
    if drafters:
        segs.append(f"**{t['lbl_drafter']}**: {_summarize_list(drafters, max_live=4)}")
    return "<br>".join(segs)


def render_fork_readme_block(catalog: Dict[str, Any], engine_name: str, lang: str) -> str:
    t = I18N[lang]
    meta = ENGINE_META[engine_name]
    is_dense = meta["scope"] == "dense"
    sibling = meta["sibling"]
    sibling_url = ENGINE_META[sibling]["url"]
    arch = _arch_prefix(engine_name)

    all_repos = catalog["repos"]
    compat_repos = [r for r in all_repos if engine_name in r["all_engines"]]
    live_cnt = sum(1 for r in compat_repos if r["status"] == "live")
    inf_cnt = len(compat_repos) - live_cnt
    prim_cnt = sum(1 for r in compat_repos if engine_name in r["primary_engines"])

    by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in compat_repos:
        by_family[r["model_family"]].append(r)

    upstream_base = "https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/"
    upstream_doc_url = f"{upstream_base}{MODELS_DOC_BY_LANG[lang]}"

    lines: List[str] = [GH_START, f"## {t['fork_h2']}", ""]

    if is_dense:
        lines.append(
            t["fork_intro_dense"].format(
                repo=engine_name,
                total=len(compat_repos),
                live=live_cnt,
                sibling=sibling,
                sibling_url=sibling_url,
            )
        )
        lines.append("")
        lines.append(f"| {t['col_family']} | {t['col_count']} | {t['col_fork_models']} |")
        lines.append("| :--- | :--- | :--- |")
        for fam in DENSE_FAMILY_ORDER:
            fam_repos = by_family.get(fam, [])
            if not fam_repos:
                continue
            f_live = sum(1 for r in fam_repos if r["status"] == "live")
            f_inf = len(fam_repos) - f_live
            cell = _format_dense_family_cell(engine_name, fam_repos, lang)
            lines.append(f"| **{fam}** | {_format_count_badge(len(fam_repos), f_live, f_inf, lang)} | {cell} |")
        lines.append("")
        upstream_links = _doc_links_inline(lang, prefix=upstream_base)
        lines.append(
            t["fork_footer_dense"].format(
                upstream_links=upstream_links,
                sibling=sibling,
                sibling_url=sibling_url,
            )
        )
    else:
        lines.append(
            t["fork_intro_moe"].format(
                repo=engine_name,
                total=len(compat_repos),
                live=live_cnt,
                inflight=inf_cnt,
                primary=prim_cnt,
            )
        )
        lines.append("")
        lines.append(
            f"| {t['col_family']} | {t['col_count']} | {t['col_exec_tier']} | {t['col_fork_models']} |"
        )
        lines.append("| :--- | :--- | :--- | :--- |")
        local_doc = f"docs/{MODELS_DOC_BY_LANG[lang]}"
        for g in CATALOG_GROUPS:
            grp_repos = [r for fam in g["families"] for r in by_family.get(fam, [])]
            if not grp_repos:
                continue
            g_live = sum(1 for r in grp_repos if r["status"] == "live")
            g_inf = len(grp_repos) - g_live
            is_native = arch in NATIVE_ARCHS_BY_EXEC_FAMILY[g["exec_family"]]
            tier_lbl = t["tier_native"] if is_native else t["tier_portable"]
            fam_link = f"[**{g['title'][lang]}**]({local_doc}#{g['anchor']})"
            cell = _format_moe_fork_group_cell(engine_name, g["key"], grp_repos, lang)
            lines.append(
                f"| {fam_link} | {_format_count_badge(len(grp_repos), g_live, g_inf, lang)} | {tier_lbl} | {cell} |"
            )
        lines.append("")
        local_links = _doc_links_inline(lang, prefix="docs/")
        lines.append(
            t["fork_footer_moe"].format(
                all_total=len(all_repos),
                local_links=local_links,
                upstream_doc_url=upstream_doc_url,
            )
        )

    lines.append(GH_END)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Idempotent GitHub File Updaters
# ---------------------------------------------------------------------------


def update_cudaxceed_readme(path: Path, catalog: Dict[str, Any], lang: str) -> bool:
    orig = path.read_text(encoding="utf-8")
    t = I18N[lang]
    block = render_cudaxceed_hub_block(catalog, lang)

    marker_re = re.compile(re.escape(GH_START) + r".*?" + re.escape(GH_END), flags=re.S)
    if marker_re.search(orig):
        updated = marker_re.sub(lambda _: block, orig, count=1)
    else:
        # Replace body of ## Pre-Quantized Companion Model Hub (up to next ---)
        sec_pat = re.compile(
            r"(^" + re.escape(t["hub_section_h2"]) + r"\r?\n)(.*?)(\r?\n---\r?\n)",
            flags=re.M | re.S,
        )
        m = sec_pat.search(orig)
        if not m:
            raise RuntimeError(f"Could not locate section '{t['hub_section_h2']}' in {path}")
        updated = orig[: m.start()] + m.group(1) + "\n" + block + "\n" + m.group(3) + orig[m.end() :]

    # Ensure Documentation Map lists all 4 language editions of docs/MODELS*.md
    repos = catalog["repos"]
    total = len(repos)
    live = sum(1 for r in repos if r["status"] == "live")
    inflight = total - live
    doc_links = _doc_links_inline(lang, prefix="docs/")
    models_desc = t["docmap_models_desc"].format(total=total, live=live, inflight=inflight)
    models_row = f"| {doc_links} | {models_desc} |"

    # Replace existing dedicated MODELS row if present, else insert right before ARCHITECTURE.md row
    existing_models_row_re = re.compile(r"^\| \*\*\[docs/MODELS(?:\.[a-zA-Z-]+)?\.md\].*$", flags=re.M)
    if existing_models_row_re.search(updated):
        updated = existing_models_row_re.sub(lambda _: models_row, updated, count=1)
    else:
        # Remove duplicate ` · **[docs/MODELS.md](docs/MODELS.md)**` from combined ARCHITECTURE row
        updated = updated.replace(" · **[docs/MODELS.md](docs/MODELS.md)**", "")
        for redundant in ("model catalog, ", "모델 카탈로그, ", "模型目录、", "モデルカタログ、"):
            updated = updated.replace(redundant, "")
        arch_row_re = re.compile(r"(^\| \*\*\[docs/ARCHITECTURE\.md\]\(docs/ARCHITECTURE\.md\)\*\*.*$)", flags=re.M)
        if arch_row_re.search(updated):
            updated = arch_row_re.sub(lambda m: models_row + "\n" + m.group(1), updated, count=1)

    # Also clean any lingering redundant phrase in ARCHITECTURE row on re-runs
    for redundant in ("model catalog, ", "모델 카탈로그, ", "模型目录、", "モデルカタログ、"):
        updated = updated.replace(redundant, "")

    norm_orig = orig.replace("\r\n", "\n")
    norm_upd = updated.replace("\r\n", "\n")
    if norm_upd != norm_orig:
        write_text_lf(path, norm_upd)
        return True
    return False


def update_fork_readme(path: Path, catalog: Dict[str, Any], engine_name: str, lang: str) -> bool:
    orig = path.read_text(encoding="utf-8")
    t = I18N[lang]
    block = render_fork_readme_block(catalog, engine_name, lang)

    marker_re = re.compile(re.escape(GH_START) + r".*?" + re.escape(GH_END), flags=re.S)
    if marker_re.search(orig):
        updated = marker_re.sub(lambda _: block, orig, count=1)
        # Normalize divider spacing around the managed block
        updated = re.sub(r"\n{3,}---\n+" + re.escape(GH_START), "\n\n---\n\n" + GH_START, updated)
        updated = re.sub(re.escape(GH_END) + r"\n*---", GH_END + "\n\n---", updated)
    else:
        lic_re = re.compile(r"\r?\n+---\r?\n+(" + re.escape(t["license_h2"]) + r"\b)", flags=re.M)
        m = lic_re.search(orig)
        if not m:
            lic_re2 = re.compile(r"\r?\n+(" + re.escape(t["license_h2"]) + r"\b)", flags=re.M)
            m = lic_re2.search(orig)
            if not m:
                raise RuntimeError(f"Could not locate '{t['license_h2']}' in {path}")
        updated = orig[: m.start()].rstrip() + "\n\n---\n\n" + block + "\n\n---\n\n" + orig[m.start(1) :]

    # Also clean any lingering redundant phrase in ARCHITECTURE row on re-runs
    for redundant in ("model catalog, ", "모델 카탈로그, ", "模型目录、", "モデルカタログ、"):
        updated = updated.replace(redundant, "")

    norm_orig = orig.replace("\r\n", "\n")
    norm_upd = updated.replace("\r\n", "\n")
    if norm_upd != norm_orig:
        write_text_lf(path, norm_upd)
        return True
    return False


def sync_github(
    catalog: Dict[str, Any],
    cudaxceed_root: Path,
    fanout_root: Optional[Path] = None,
) -> Dict[str, int]:
    changed = 0
    written = 0

    # 1. Generate 4-language docs/MODELS*.md in CUDAXceed
    rendered_docs: Dict[str, str] = {}
    for lang in LANGS:
        txt = render_models_doc(catalog, lang)
        rendered_docs[lang] = txt
        dst = cudaxceed_root / "docs" / MODELS_DOC_BY_LANG[lang]
        old = dst.read_text(encoding="utf-8").replace("\r\n", "\n") if dst.is_file() else ""
        if old != txt:
            write_text_lf(dst, txt)
            changed += 1
        written += 1

    # 2. Update CUDAXceed 4-language READMEs
    for lang in LANGS:
        rp = cudaxceed_root / README_BY_LANG[lang]
        if update_cudaxceed_readme(rp, catalog, lang):
            changed += 1
        written += 1

    # 3. If fanout_root is specified, sync docs/MODELS*.md into 5 MoE forks + update all 40 fork READMEs
    if fanout_root is not None:
        for fork_name in ALL_FORKS:
            fork_dir = fanout_root / fork_name
            if not fork_dir.is_dir():
                raise FileNotFoundError(f"Missing fork checkout directory: {fork_dir}")
            if fork_name in MOE_FORKS:
                for lang in LANGS:
                    dst = fork_dir / "docs" / MODELS_DOC_BY_LANG[lang]
                    old = dst.read_text(encoding="utf-8").replace("\r\n", "\n") if dst.is_file() else ""
                    if old != rendered_docs[lang]:
                        write_text_lf(dst, rendered_docs[lang])
                        changed += 1
                    written += 1
            for lang in LANGS:
                rp = fork_dir / README_BY_LANG[lang]
                if update_fork_readme(rp, catalog, fork_name, lang):
                    changed += 1
                written += 1

    return {"checked": written, "changed": changed}


# ---------------------------------------------------------------------------
# Strict GitHub Verification Mode (--verify-github)
# ---------------------------------------------------------------------------


def _check_relative_links(md_path: Path, repo_root: Path) -> List[str]:
    """Verify every relative markdown link and HTML href inside `md_path` resolves to an existing file."""
    txt = md_path.read_text(encoding="utf-8")
    broken: List[str] = []
    # Strip fenced code blocks before link checks
    cleaned = re.sub(r"```.*?```", "", txt, flags=re.S)
    md_links = re.findall(r"\[[^\]]*\]\(([^)]+)\)", cleaned)
    html_links = re.findall(r'href="([^"]+)"', cleaned)
    for raw in md_links + html_links:
        target = raw.strip().split("#", 1)[0].strip()
        if not target or target.startswith(("http://", "https://", "mailto:")):
            continue
        resolved = (md_path.parent / target).resolve()
        if not resolved.exists():
            broken.append(f"{md_path.relative_to(repo_root).as_posix()} -> {raw}")
    return broken


def verify_github(
    catalog: Dict[str, Any],
    cudaxceed_root: Path,
    fanout_root: Optional[Path] = None,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    errors: List[str] = []
    repos = catalog["repos"]
    live_repos = [r for r in repos if r["status"] == "live"]
    inflight_repos = [r for r in repos if r["status"] != "live"]

    moe_leak_tokens = (
        "NemoChonk-Flash-422B",
        "NemoChonk-Nano-95B",
        "Hy4.1-flash",
        "DeepSeek-V4.1-Flash",
        "VX-P6-",
        "Qwen4-35B-A3B",
        "Gemma-4-26B-A4B",
        "gemma-4-26b-a4b",
    )

    stats: Dict[str, Any] = {
        "readmes_checked": 0,
        "models_docs_checked": 0,
        "live_repos": len(live_repos),
        "inflight_repos": len(inflight_repos),
    }

    def _verify_models_docs_dir(repo_root: Path, label: str) -> None:
        row_counts: Dict[str, int] = {}
        for lang in LANGS:
            dp = repo_root / "docs" / MODELS_DOC_BY_LANG[lang]
            if not dp.is_file():
                errors.append(f"{label}: missing docs/{MODELS_DOC_BY_LANG[lang]}")
                continue
            stats["models_docs_checked"] += 1
            txt = dp.read_text(encoding="utf-8")
            # Check mutual 4-language top links
            for other_lang in LANGS:
                if other_lang == lang:
                    if f"<strong>{LANG_LABEL[lang]}</strong>" not in txt:
                        errors.append(f"{label}/docs/{MODELS_DOC_BY_LANG[lang]}: missing active lang nav")
                else:
                    if f'href="{MODELS_DOC_BY_LANG[other_lang]}"' not in txt:
                        errors.append(f"{label}/docs/{MODELS_DOC_BY_LANG[lang]}: missing link to {other_lang}")
            # Check ALL live HF links exist
            missing_live = [r["repo_id"] for r in live_repos if r["url"] not in txt]
            if missing_live:
                errors.append(f"{label}/docs/{MODELS_DOC_BY_LANG[lang]}: missing {len(missing_live)} live URLs (e.g. {missing_live[:3]})")
            # Check ALL in-flight repos appear in backticks and NEVER as clickable URLs
            for r in inflight_repos:
                if f"`{r['repo_id']}`" not in txt:
                    errors.append(f"{label}/docs/{MODELS_DOC_BY_LANG[lang]}: missing in-flight backtick ID {r['repo_id']}")
                if r["url"] in txt:
                    errors.append(f"{label}/docs/{MODELS_DOC_BY_LANG[lang]}: clickable 404 URL found for in-flight {r['repo_id']}")
            row_counts[lang] = sum(1 for ln in txt.splitlines() if ln.startswith("| "))
            for b in _check_relative_links(dp, repo_root):
                errors.append(f"{label}: broken link {b}")
        if len(set(row_counts.values())) > 1:
            errors.append(f"{label}: docs/MODELS*.md table row parity mismatch across languages: {row_counts}")

    def _verify_readme_set(repo_root: Path, engine_name: str, is_dense: bool) -> None:
        block_row_counts: Dict[str, int] = {}
        for lang in LANGS:
            rp = repo_root / README_BY_LANG[lang]
            if not rp.is_file():
                errors.append(f"{engine_name}: missing {README_BY_LANG[lang]}")
                continue
            stats["readmes_checked"] += 1
            txt = rp.read_text(encoding="utf-8")
            if GH_START not in txt or GH_END not in txt:
                errors.append(f"{engine_name}/{README_BY_LANG[lang]}: missing XCEED_HF_MODELS markers")
                continue
            m = re.search(re.escape(GH_START) + r"(.*?)" + re.escape(GH_END), txt, flags=re.S)
            assert m is not None
            blk = m.group(1)
            block_row_counts[lang] = sum(1 for ln in blk.splitlines() if ln.startswith("| "))
            # Never clickable 404 links for in-flight repos
            for r in inflight_repos:
                if r["url"] in blk:
                    errors.append(f"{engine_name}/{README_BY_LANG[lang]}: clickable 404 URL for in-flight {r['repo_id']}")
            # Lean Dense forks MUST NEVER list MoE repos inside the HF models block
            if is_dense:
                for tok in moe_leak_tokens:
                    if tok in blk:
                        errors.append(f"{engine_name}/{README_BY_LANG[lang]}: MoE token '{tok}' leaked into Dense block")
                # Also confirm every compatible live Dense repo URL is linked in Dense fork README
                expected_dense = [r for r in live_repos if engine_name in r["all_engines"]]
                miss_d = [r["repo_id"] for r in expected_dense if r["url"] not in blk]
                if miss_d:
                    errors.append(f"{engine_name}/{README_BY_LANG[lang]}: missing {len(miss_d)} compatible Dense links (e.g. {miss_d[:3]})")
            for b in _check_relative_links(rp, repo_root):
                errors.append(f"{engine_name}: broken link {b}")
        if len(set(block_row_counts.values())) > 1:
            errors.append(f"{engine_name}: README XCEED_HF_MODELS table parity mismatch: {block_row_counts}")

    # Verify CUDAXceed
    _verify_models_docs_dir(cudaxceed_root, "CUDAXceed")
    _verify_readme_set(cudaxceed_root, "CUDAXceed", is_dense=False)
    for lang in LANGS:
        txt = (cudaxceed_root / README_BY_LANG[lang]).read_text(encoding="utf-8")
        for mdoc in MODELS_DOC_BY_LANG.values():
            if f"(docs/{mdoc})" not in txt:
                errors.append(f"CUDAXceed/{README_BY_LANG[lang]}: missing Documentation Map link to docs/{mdoc}")

    # Verify all 10 forks
    if fanout_root is not None:
        for fork_name in ALL_FORKS:
            fdir = fanout_root / fork_name
            if not fdir.is_dir():
                errors.append(f"Missing fork directory: {fdir}")
                continue
            if fork_name in MOE_FORKS:
                _verify_models_docs_dir(fdir, fork_name)
            _verify_readme_set(fdir, fork_name, is_dense=(fork_name in DENSE_FORKS))

    return (len(errors) == 0, errors, stats)


# ---------------------------------------------------------------------------
# Hugging Face Model Card Bidirectional Linker (--sync-hf / --verify-hf)
# ---------------------------------------------------------------------------


def render_ecosystem_block(entry: Dict[str, Any]) -> str:
    """Render the idempotent 4-language (EN/KO/ZH-CN/JA) compatible engine links table for HF cards."""
    rows: List[str] = []
    et = entry["engine_tiers"]
    all_eng = entry["all_engines"]
    scope = entry["scope"]
    qfmt = entry["quant_format"]

    rows.append(
        f"| **Unified Hub** *(통합 허브 · 统一主仓 · 統合ハブ)* "
        f"| [**CUDAXceed**]({ENGINE_META['CUDAXceed']['url']}) "
        f"| All NVIDIA GPUs (`sm_61..sm_121a`, MoE + Dense) "
        f"| {TIER_BADGES['primary_hub']} |"
    )

    non_hub = [e for e in all_eng if e != "CUDAXceed"]
    dense_forks = [e for e in non_hub if e.endswith("-Dense")]
    full_forks = [e for e in non_hub if not e.endswith("-Dense")]

    if scope == "dense" and len(dense_forks) == 5 and len(full_forks) == 5:
        for e in dense_forks:
            m = ENGINE_META[e]
            t = et[e]
            role = (
                "**Primary Fork** *(주력 포크 · 主力分支 · 主要フォーク)*"
                if t.startswith("primary")
                else "**Compatible Fork** *(호환 포크 · 兼容分支 · 互換フォーク)*"
            )
            rows.append(f"| {role} | [**{e}**]({m['url']}) | {m['arch']} (`{m['sm']}`, Dense/VLM) | {TIER_BADGES[t]} |")
        full_links = " · ".join(f"[**{e}**]({ENGINE_META[e]['url']})" for e in full_forks)
        rows.append(
            f"| **Full MoE + Dense Forks** *(통합 포크 · 全量分支 · フルフォーク)* "
            f"| {full_links} "
            f"| All 5 architectures (`sm_70..sm_121a`, full `vx` suite) "
            f"| {TIER_BADGES['compatible_native']} |"
        )
    else:
        for e in non_hub:
            m = ENGINE_META[e]
            t = et[e]
            role = (
                "**Primary Fork** *(주력 포크 · 主力分支 · 主要フォーク)*"
                if t.startswith("primary")
                else "**Compatible Fork** *(호환 포크 · 兼容分支 · 互換フォーク)*"
            )
            scope_lbl = "Dense/VLM" if m["scope"] == "dense" else "MoE + Dense"
            extra = ""
            if "NVFP4" in qfmt and e in ("AdaXceed-Dense", "AdaXceed") and not t.startswith("primary"):
                extra = "; `NVFP4 -> FP8` QMMA bridge"
            elif "MXFP4" in qfmt and not e.startswith("Blackwell"):
                extra = "; Q8-act / portable CUDA"
            rows.append(
                f"| {role} | [**{e}**]({m['url']}) | {m['arch']} (`{m['sm']}`, {scope_lbl}{extra}) | {TIER_BADGES[t]} |"
            )

    for q in entry["quantizers"]:
        qm = QUANTIZER_META[q]
        rows.append(
            f"| **Quantizer / Tool** *(양자화 도구 · 量化工具 · 量子化ツール)* "
            f"| [**{q}**]({qm['url']}) "
            f"| {qm['role']} "
            f"| 🔧 **Toolchain** *(변환 도구 · 转换工具 · 変換ツール)* |"
        )

    table = "\n".join(rows)
    return (
        f"{ECO_START}\n"
        "### Compatible Xceed Inference Engines · 호환 Xceed 추론 엔진 · 兼容 Xceed 推理引擎 · 対応 Xceed 推論エンジン\n\n"
        "| Role / 역할 / 角色 / 役割 | Repository | Target GPU & Scope | Support Tier / 지원 등급 / 支持级别 / サポート区分 |\n"
        "| :--- | :--- | :--- | :--- |\n"
        f"{table}\n\n"
        "- **English**: Run this model with the unified [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) hub "
        "or any compatible architecture fork above (`Primary` = primary target build; `Compatible` = supported via "
        "native or portable CUDA execution per `src/arch/execution_tier.h`).\n"
        "- **한국어**: 이 모델은 통합 허브 [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) 또는 위 표의 호환 "
        "아키텍처 포크 저장소에서 실행할 수 있습니다 (`Primary` = 기본 타깃 빌드, `Compatible` = "
        "`src/arch/execution_tier.h` 기준 네이티브 또는 포터블 CUDA 실행 지원).\n"
        "- **简体中文**: 本模型可通过统一主仓 [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) 或上表任意兼容架构"
        "分支仓库运行（`Primary` = 首选目标构建；`Compatible` = 依据 `src/arch/execution_tier.h` 支持原生或通用 CUDA "
        "兼容执行）。\n"
        "- **日本語**: 本モデルは統合ハブ [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) または上表の対応アーキ"
        "テクチャフォークから実行できます（`Primary` = 主要ターゲットビルド、`Compatible` = "
        "`src/arch/execution_tier.h` に基づくネイティブまたはポータブル CUDA 実行に対応）。\n"
        f"{ECO_END}"
    )


def _split_frontmatter(text: str) -> Tuple[str, str]:
    m = re.match(r"^(---\r?\n.*?\r?\n---\r?\n?)", text, flags=re.S)
    if m:
        return m.group(1), text[m.end() :]
    return "", text


def inject_ecosystem_block(readme_text: str, entry: Dict[str, Any], ensure_banner: bool = True) -> str:
    block = render_ecosystem_block(entry)
    fm, body = _split_frontmatter(readme_text)

    if ensure_banner and HUB_BANNER_MARKER not in body:
        body = f"\n{HUB_BANNER_BLOCK}\n\n" + body.lstrip("\r\n")

    pattern = re.compile(re.escape(ECO_START) + r".*?" + re.escape(ECO_END), flags=re.S)
    if pattern.search(body):
        return fm + pattern.sub(lambda _: block, body, count=1)

    lines = body.splitlines(keepends=True)
    insert_idx: Optional[int] = None
    in_fence = False
    seen_h1 = False
    for idx, ln in enumerate(lines):
        stripped = ln.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if stripped.startswith("# "):
            seen_h1 = True
            continue
        if not seen_h1:
            continue
        if stripped.startswith("## ") or stripped.lower().startswith('<a id="english"'):
            insert_idx = idx
            break

    if insert_idx is not None:
        probe = insert_idx - 1
        while probe >= 0 and lines[probe].strip() == "":
            probe -= 1
        cut = probe if (probe >= 0 and lines[probe].strip() == "---") else insert_idx
        before = "".join(lines[:cut]).rstrip()
        after = "".join(lines[cut:]).lstrip("\r\n")
        new_body = f"{before}\n\n{block}\n\n{after}"
    else:
        new_body = body.rstrip() + f"\n\n{block}\n"

    return fm + new_body


def load_hf_token(token_file: Optional[str]) -> Optional[str]:
    if token_file:
        p = Path(token_file)
        if p.is_file():
            return p.read_text(encoding="utf-8").strip()
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def verify_public_hf_repo(repo_id: str) -> Dict[str, Any]:
    entry = classify_repo(repo_id)
    url = f"https://huggingface.co/{repo_id}/raw/main/README.md"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CUDAXceed-Catalog-Verifier/1.0"})
            txt = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="replace")
            missing = []
            if ECO_START not in txt or ECO_END not in txt:
                missing.append("ECO_MARKERS")
            for eng in entry["all_engines"]:
                if ENGINE_META[eng]["url"] not in txt:
                    missing.append(eng)
            for q in entry["quantizers"]:
                if QUANTIZER_META[q]["url"] not in txt:
                    missing.append(q)
            for lang_tag in ("- **English**:", "- **한국어**:", "- **简体中文**:", "- **日本語**:"):
                if lang_tag not in txt:
                    missing.append(lang_tag)
            return {"repo_id": repo_id, "ok": len(missing) == 0, "missing": missing}
        except Exception as e:
            if attempt == 3:
                return {"repo_id": repo_id, "ok": False, "missing": [f"HTTP_ERR:{e}"]}
            time.sleep(2.0 * (attempt + 1))
    return {"repo_id": repo_id, "ok": False, "missing": ["EXHAUSTED"]}


def sync_single_hf_repo(api: Any, repo_id: str, dry_run: bool = False) -> Dict[str, Any]:
    from huggingface_hub import hf_hub_download

    entry = classify_repo(repo_id)
    for attempt in range(5):
        try:
            local_p = hf_hub_download(repo_id=repo_id, filename="README.md", token=api.token, force_download=True)
            orig = Path(local_p).read_text(encoding="utf-8")
            updated = inject_ecosystem_block(orig, entry, ensure_banner=True)
            if updated == orig:
                return {"repo_id": repo_id, "status": "skipped_up_to_date"}
            if dry_run:
                return {"repo_id": repo_id, "status": "would_update", "delta_chars": len(updated) - len(orig)}
            api.upload_file(
                path_or_fileobj=updated.encode("utf-8"),
                path_in_repo="README.md",
                repo_id=repo_id,
                repo_type="model",
                commit_message="docs: link compatible CUDAXceed and architecture fork repositories (EN/KO/ZH-CN/JA)",
            )
            return {"repo_id": repo_id, "status": "updated", "delta_chars": len(updated) - len(orig)}
        except Exception as e:
            msg = str(e)
            if attempt == 4:
                return {"repo_id": repo_id, "status": "error", "error": msg}
            wait = (2.5 ** attempt) * (2.0 if "429" in msg or "Too Many Requests" in msg else 1.0)
            time.sleep(min(wait, 45.0))
    return {"repo_id": repo_id, "status": "error", "error": "exhausted_retries"}


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Bidirectional Hugging Face <-> CUDAXceed & 10-Fork 4-Language Catalog Sync"
    )
    ap.add_argument("--catalog", default="", help="Path to canonical catalog JSON (e.g. hf_catalog_147.json)")
    ap.add_argument("--fetch-live", action="store_true", help="Fetch live repos from Hugging Face API")
    ap.add_argument("--with-sizes", action="store_true", help="Also query per-repo blob sizes when using --fetch-live")
    ap.add_argument("--author", default="karwin7664", help="Hugging Face author/namespace (default: karwin7664)")
    ap.add_argument(
        "--in-flight",
        action="append",
        default=[],
        help="Optional in-flight HF repo ID(s) not yet live (auto-promoted once published)",
    )
    ap.add_argument("--save-catalog", default="", help="Write loaded/fetched catalog JSON to this path")

    # GitHub actions
    ap.add_argument("--sync-github", action="store_true", help="Generate docs/MODELS*.md and update GitHub READMEs")
    ap.add_argument("--verify-github", action="store_true", help="Verify GitHub READMEs & docs/MODELS*.md")
    ap.add_argument(
        "--cudaxceed-root",
        default=str(Path(__file__).resolve().parent.parent),
        help="Path to CUDAXceed repository root",
    )
    ap.add_argument(
        "--fanout-root",
        default="",
        help="Optional path to parent directory containing all 10 fork checkouts",
    )

    # Hugging Face actions
    ap.add_argument("--sync-hf", action="store_true", help="Sync HF model card ecosystem links")
    ap.add_argument("--verify-hf", action="store_true", help="Verify public raw HF model card links")
    ap.add_argument("--repo", action="append", default=[], help="Specific HF repo_id(s) for --sync-hf/--verify-hf")
    ap.add_argument("--all", action="store_true", help="Operate on all public HF repos under --author")
    ap.add_argument("--token-file", default="/dev/shm/.hf_tok", help="HF token file (falls back to HF_TOKEN env)")
    ap.add_argument("--workers", type=int, default=2, help="Concurrent workers for HF operations (max 4)")
    ap.add_argument("--sleep", type=float, default=0.35, help="Per-repo throttle for --sync-hf")
    ap.add_argument("--dry-run", action="store_true", help="Dry run for --sync-hf")

    args = ap.parse_args(argv)
    if not any((args.sync_github, args.verify_github, args.sync_hf, args.verify_hf, args.save_catalog)):
        ap.error("Specify at least one action: --sync-github, --verify-github, --sync-hf, --verify-hf, or --save-catalog")

    tok = load_hf_token(args.token_file)
    catalog: Optional[Dict[str, Any]] = None
    if args.catalog or args.fetch_live:
        if args.fetch_live:
            catalog = fetch_live_catalog(
                author=args.author,
                in_flight_repos=args.in_flight,
                token=tok,
                with_sizes=args.with_sizes,
            )
        else:
            catalog = load_catalog(Path(args.catalog))
        if args.save_catalog:
            write_text_lf(Path(args.save_catalog), json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
            print(f"[CATALOG SAVED] {args.save_catalog} ({catalog['total_repos']} repos)")

    cx_root = Path(args.cudaxceed_root).resolve()
    fanout_root = Path(args.fanout_root).resolve() if args.fanout_root else None

    if args.sync_github:
        if catalog is None:
            ap.error("--sync-github requires --catalog <json> or --fetch-live")
        res = sync_github(catalog, cx_root, fanout_root)
        print(
            f"[SYNC GITHUB OK] checked={res['checked']} changed={res['changed']} "
            f"(repos={catalog['total_repos']}: live={catalog['live_count']}, in_flight={catalog['in_flight_count']})"
        )

    if args.verify_github:
        if catalog is None:
            ap.error("--verify-github requires --catalog <json> or --fetch-live")
        ok, errs, stats = verify_github(catalog, cx_root, fanout_root)
        print(
            f"[VERIFY GITHUB] ok={ok} readmes={stats['readmes_checked']} "
            f"models_docs={stats['models_docs_checked']} "
            f"live={stats['live_repos']} in_flight={stats['inflight_repos']} errors={len(errs)}"
        )
        if errs:
            for e in errs:
                print(f"  FAIL: {e}")
            return 1

    workers = max(1, min(args.workers, 4))

    if args.verify_hf:
        if args.repo:
            rids = list(args.repo)
        elif catalog is not None:
            rids = [r["repo_id"] for r in catalog["repos"] if r["status"] == "live"]
        else:
            q = urllib.parse.urlencode({"author": args.author, "limit": 500})
            raw = _http_get_json(f"https://huggingface.co/api/models?{q}")
            rids = sorted([str(m["id"]) for m in raw], key=str.lower)
        results = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(verify_public_hf_repo, rid) for rid in rids]):
                results.append(fut.result())
        results.sort(key=lambda x: x["repo_id"].lower())
        failed = [r for r in results if not r["ok"]]
        print(f"[VERIFY HF] total={len(results)} ok={len(results) - len(failed)} failed={len(failed)}")
        for f in failed:
            print(f"  FAIL {f['repo_id']}: {f['missing']}")
        if failed:
            return 1

    if args.sync_hf:
        from huggingface_hub import HfApi

        if not tok and not args.dry_run:
            print("ERROR: HF token required for --sync-hf (--token-file or HF_TOKEN).", file=sys.stderr)
            return 2
        api = HfApi(token=tok)
        if args.repo:
            target_rids = list(args.repo)
        elif args.all:
            target_rids = sorted([m.id for m in api.list_models(author=args.author, full=False)], key=str.lower)
        else:
            ap.error("--sync-hf requires --repo <id> or --all")

        def _run_one(rid: str) -> Dict[str, Any]:
            res = sync_single_hf_repo(api, rid, dry_run=args.dry_run)
            if args.sleep > 0:
                time.sleep(args.sleep)
            return res

        counts: Counter = Counter()
        errors: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(_run_one, rid) for rid in target_rids]):
                res = fut.result()
                counts[res["status"]] += 1
                if res["status"] == "error":
                    errors.append(res)
        print(f"[SYNC HF] total={len(target_rids)} counts={dict(counts)}")
        if errors:
            for e in errors:
                print(f"  ERROR {e['repo_id']}: {e['error']}")
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
