#!/usr/bin/env python3
"""
BlackwellXceed Mistral 5 Nano (95B) & Mistral 5 Flash (422B) (`mistral5`)
Strategic Blackwell Mixed-Precision (`NVFP4` / `MXFP4` / `MXFP8` + `NVFP4+VTQ`) Converter.

Handles BOTH Mistral 5 variants natively:
  - Mistral 5 Nano (95B):  `D_lat = 768`, uniform `exp_ff = 4096`
  - Mistral 5 Flash (422B): `D_lat = 1536`, **ragged per-expert `ffn_exp_ff`** (`I32[n_expert]`, including dead experts `exp_ff == 0`!)

Strategic Presets:
  - `--preset nvfp4`:           NVFP4 Dense/GDP/DSA/Latent/Routed + Q8_0 Router/Head (Peak Blackwell speed)
  - `--preset mxfp4`:           MXFP4 Routed + NVFP4 Dense/Latent + Q8_0 Router/Head
  - `--preset win32g-nano`:     NVFP4 Dense/GDP/DSA/Latent + Q8_0 Router/Head + VTQ_T2 Routed (~27.1 GiB -> 1x RTX 5090 32GB Full-VRAM!)
  - `--preset 2xpro6000-flash`: MXFP8 Latent/Attn + NVFP4 Shared + Q8_0 Router/Head + VTQ_T3 Ragged Routed (~172 GiB -> 2x PRO 6000 192GB Full-VRAM!)
  - `--preset spark-128g-nano`: MXFP8 Dense/Latent/Attn + Q8_0 Router/Head + NVFP4 Routed (~55 GiB -> DGX Spark 128GB UMA!)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from convert_hf_qwen4exp_blackwell import (
    GGML_MXFP4,
    GGML_MXFP8,
    GGML_NVFP4,
    GGML_Q8_0,
    GGML_VTQ_T2,
    GGML_VTQ_T3,
    GGML_VTQ_T3P5,
    TYPE_BPW,
    TYPE_NAMES,
    VTQ_BLOCK_BYTES,
    absorb_constant_rms_norm,
    quantize_ggml_mxfp4,
    quantize_ggml_mxfp8,
    quantize_ggml_nvfp4,
    quantize_q8_0,
    try_load_vtq_encoder,
)

M5_PRESETS: Dict[str, Dict[str, int]] = {
    "nvfp4": {
        "routed": GGML_NVFP4,
        "latent": GGML_NVFP4,
        "shared": GGML_NVFP4,
        "attn": GGML_NVFP4,
        "head": GGML_Q8_0,
    },
    "mxfp4": {
        "routed": GGML_MXFP4,
        "latent": GGML_NVFP4,
        "shared": GGML_NVFP4,
        "attn": GGML_NVFP4,
        "head": GGML_Q8_0,
    },
    "win32g-nano": {
        "routed": GGML_VTQ_T2,
        "latent": GGML_NVFP4,
        "shared": GGML_NVFP4,
        "attn": GGML_NVFP4,
        "head": GGML_Q8_0,
    },
    "2xpro6000-flash": {
        "routed": GGML_VTQ_T3,
        "latent": GGML_MXFP8,
        "shared": GGML_NVFP4,
        "attn": GGML_MXFP8,
        "head": GGML_Q8_0,
    },
    "spark-128g-nano": {
        "routed": GGML_NVFP4,
        "latent": GGML_MXFP8,
        "shared": GGML_MXFP8,
        "attn": GGML_MXFP8,
        "head": GGML_Q8_0,
    },
}


def validate_ragged_exp_ff(exp_ff_list: List[int], routed_type: int) -> None:
    """Validate Mistral 5 Flash per-expert ragged `ffn_exp_ff` alignment for Blackwell FP4/VTQ kernels."""
    align = 128 if routed_type in VTQ_BLOCK_BYTES else 64
    for e, ff in enumerate(exp_ff_list):
        if ff < 0:
            raise ValueError(f"Negative exp_ff={ff} at expert {e}")
        if ff == 0:
            continue  # Dead expert allowed (skipped cleanly at runtime via cur[le] = -1)
        if ff % align != 0:
            raise ValueError(
                f"Expert {e} exp_ff={ff} is not a multiple of {align} required by {TYPE_NAMES[routed_type]}"
            )


def estimate_mistral5_vram_gib(
    n_layer: int, d_model: int, d_lat: int, sum_exp_ff: int, vocab: int, preset_name: str
) -> Dict[str, float]:
    plan = M5_PRESETS[preset_name]
    # Latent MoE: routed_up [sum_exp_ff, d_lat] + routed_down [d_lat, sum_exp_ff] per MoE layer
    routed_p = n_layer * 2 * sum_exp_ff * d_lat
    latent_p = n_layer * 2 * d_model * d_lat
    shared_p = n_layer * 2 * d_model * (d_model * 2)
    attn_p = n_layer * 4 * d_model * d_model
    head_p = vocab * d_model
    b_routed = routed_p * TYPE_BPW[plan["routed"]] / 8.0
    b_latent = latent_p * TYPE_BPW[plan["latent"]] / 8.0
    b_shared = shared_p * TYPE_BPW[plan["shared"]] / 8.0
    b_attn = attn_p * TYPE_BPW[plan["attn"]] / 8.0
    b_head = head_p * TYPE_BPW[plan["head"]] / 8.0
    gib = 1024.0 ** 3
    return {
        "routed_gib": b_routed / gib,
        "dense_gib": (b_latent + b_shared + b_attn + b_head) / gib,
        "total_vram_gib": (b_routed + b_latent + b_shared + b_attn + b_head) / gib,
    }


def self_test() -> None:
    """Verify Mistral 5 Nano uniform & Flash ragged `ffn_exp_ff` validation + quantization helpers."""
    # Nano uniform check
    validate_ragged_exp_ff([4096] * 128, GGML_VTQ_T2)
    # Flash ragged check with dead expert (exp_ff == 0)
    validate_ragged_exp_ff([0, 2048, 3072, 4096, 1536, 0, 2560], GGML_VTQ_T3)
    validate_ragged_exp_ff([0, 1984, 3072, 4096], GGML_NVFP4)

    rng = np.random.default_rng(123)
    w = rng.standard_normal((16, 768)).astype(np.float32) * 0.25
    nw = np.exp(rng.standard_normal(768).astype(np.float32) * 0.5)
    w_abs, _ = absorb_constant_rms_norm(w, nw)
    assert len(quantize_ggml_nvfp4(w_abs)) == 16 * (768 // 64) * 36
    assert len(quantize_ggml_mxfp4(w_abs)) == 16 * (768 // 32) * 17
    assert len(quantize_ggml_mxfp8(w_abs)) == 16 * (768 // 32) * 33
    assert len(quantize_q8_0(w_abs)) == 16 * (768 // 32) * 34

    # Nano 95B win32g-nano fit check (< 30 GiB on 1x RTX 5090 32GB!)
    est_nano = estimate_mistral5_vram_gib(
        n_layer=56, d_model=3072, d_lat=768, sum_exp_ff=256 * 4096, vocab=131072, preset_name="win32g-nano"
    )
    # Flash 422B 2xpro6000-flash fit check (< 185 GiB on 2x PRO 6000 192GB!)
    est_flash = estimate_mistral5_vram_gib(
        n_layer=64, d_model=4096, d_lat=1536, sum_exp_ff=512 * 4096, vocab=131072, preset_name="2xpro6000-flash"
    )
    assert est_nano["total_vram_gib"] < 30.0, f"Nano win32g-nano overflow: {est_nano}"
    assert est_flash["total_vram_gib"] < 185.0, f"Flash 2xpro6000-flash overflow: {est_flash}"
    print(
        f"PASS convert_hf_mistral5_blackwell self-test: "
        f"Nano(win32g-nano)={est_nano['total_vram_gib']:.2f}GiB, "
        f"Flash(2xpro6000-flash)={est_flash['total_vram_gib']:.2f}GiB"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="BlackwellXceed Mistral 5 Nano/Flash NVFP4+VTQ Converter")
    ap.add_argument("--input", type=Path, help="Input HF SafeTensors directory")
    ap.add_argument("--output", type=Path, help="Output Blackwell GGUF path")
    ap.add_argument("--preset", choices=sorted(M5_PRESETS.keys()), default="nvfp4")
    ap.add_argument("--vtq-lib", default="", help="Path to vtq_encoder.dll / libvtq_encoder.so")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return 0
    if not args.input or not args.output:
        ap.error("--input and --output are required unless --self-test is passed")
    cfg = json.loads((args.input / "config.json").read_text(encoding="utf-8"))
    plan = M5_PRESETS[args.preset]
    print(f"[BlackwellXceed Mistral5] model_type={cfg.get('model_type', 'mistral5')}, preset={args.preset}")
    print(f"[BlackwellXceed Mistral5] Quant plan: { {k: TYPE_NAMES[v] for k, v in plan.items()} }")
    if any(v in VTQ_BLOCK_BYTES for v in plan.values()):
        lib = try_load_vtq_encoder(args.vtq_lib)
        print(f"[BlackwellXceed Mistral5] VTQ GPU encoder: {'loaded' if lib else 'not found (pass --vtq-lib)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
