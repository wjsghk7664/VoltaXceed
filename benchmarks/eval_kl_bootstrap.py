#!/usr/bin/env python3
"""Compute large-sample teacher-forced KL statistics and 95% bootstrap CIs from `vx run --kl-dump` TSV files.

Methodology matching docs/BENCHMARKS.md Section 4:
  1. Generate greedy reference continuations from the family's Q8_0 GGUF reference:
       Flash-Next (#120, N=12, +128t):
         ./build-volta/vx run <QFN_Q8_0.gguf> --stages 0,1,2,3,4 --parallel pp --kv f16 --mode default \\
           --prompts-list base12.list --batch --max-active 4 --gen 128 --tokens-out ext/p
       Qwen4-35B-A3B (bench12 + komix15, N=27, +96t):
         ./build-volta/vx run <QWEN4_KO_Q8_0.gguf> --stages 0,1,2,3 --parallel tp_ep --kv f16 --mode default \\
           --prompts-list base27.list --batch --max-active 8 --gen 96 --tokens-out ext/p

  2. Dump teacher-forced Q8_0 reference logits (`--gen 0 --logits-out ref/q8`):
       ./build-volta/vx run <Q8_0_REF.gguf> ... --prompts-list ext.list --batch --gen 0 \\
         --logits-out ref/q8 --kl-dump tsv/q8_ref.tsv

  3. Evaluate each quantized model against those exact reference logits (`--kl-ref` + `--kl-dump`):
       ./build-volta/vx run <QUANT.gguf> ... --prompts-list ext.list --batch --gen 0 \\
         --kl-ref ref/q8.0.f32,ref/q8.1.f32,... --kl-dump tsv/<name>.tsv

  4. Aggregate per-prompt and corpus-level KL with 10,000-resample prompt-cluster bootstrap
     (default seed 42) and matched paired prompt-cluster ratios:
       python3 benchmarks/eval_kl_bootstrap.py \\
         --seed 42 --resamples 10000 \\
         --input FITQ-3.4=tsv/fitq_3.4.tsv \\
         --input NL3-CNY256=tsv/nl3_cny256.tsv \\
         --pair NL3-CNY256:FITQ-3.4 \\
         --per-prompt
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Dict, List, Tuple

import numpy as np


def load_kl_tsv(path: pathlib.Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lines = [l for l in path.read_text(encoding="utf-8").splitlines()[1:] if l.strip()]
    if not lines:
        raise ValueError(f"Empty KL TSV file: {path}")
    rows = [l.split("\t") for l in lines]
    segs = np.array([int(r[0]) for r in rows], dtype=np.int64)
    nll = np.array([float(r[2]) for r in rows], dtype=np.float64)
    kls = np.array([float(r[4]) for r in rows], dtype=np.float64)
    agree = np.array([int(r[3]) == int(r[5]) for r in rows], dtype=np.bool_)
    ref_nll = np.array([float(r[6]) for r in rows], dtype=np.float64)
    return segs, nll, kls, agree, ref_nll


def parse_named_input(spec: str) -> Tuple[str, pathlib.Path]:
    if "=" in spec:
        name, raw_path = spec.split("=", 1)
        return name.strip(), pathlib.Path(raw_path.strip())
    p = pathlib.Path(spec)
    return p.stem, p


def main() -> int:
    ap = argparse.ArgumentParser(description="Prompt-cluster bootstrap KL & paired ratio evaluator for VoltaXceed.")
    ap.add_argument(
        "--input",
        action="append",
        required=True,
        help="Input KL TSV as NAME=PATH or PATH (repeatable).",
    )
    ap.add_argument(
        "--pair",
        action="append",
        default=[],
        help="Paired ratio comparison A:B (computes mean_KL(A) / mean_KL(B) with matched prompt-cluster draws).",
    )
    ap.add_argument("--seed", type=int, default=42, help="NumPy PCG64 seed (default: 42).")
    ap.add_argument("--resamples", type=int, default=10000, help="Bootstrap resamples (default: 10000).")
    ap.add_argument("--per-prompt", action="store_true", help="Print per-prompt KL means and token counts.")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    loaded: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    order: List[str] = []

    print(
        f"{'Model':14s} {'N_p':>3s} {'n_pos':>6s} {'KL_mean':>9s} {'Cluster95%_CI':>21s} "
        f"{'Tok95%_CI':>21s} {'KL_med':>9s} {'KL_p95':>9s} {'Argmax%':>9s} {'PPL_r':>8s}"
    )
    for spec in args.input:
        name, path = parse_named_input(spec)
        segs, nll, kls, agree, ref_nll = load_kl_tsv(path)
        loaded[name] = (segs, nll, kls, agree, ref_nll)
        order.append(name)

        n = len(kls)
        idx = rng.integers(0, n, size=(args.resamples, n))
        t_lo, t_hi = np.percentile(kls[idx].mean(axis=1), [2.5, 97.5])

        u = np.unique(segs)
        by_seg = [kls[segs == s] for s in u]
        c_means = np.empty(args.resamples, dtype=np.float64)
        for b in range(args.resamples):
            picks = rng.integers(0, len(u), size=len(u))
            c_means[b] = np.concatenate([by_seg[j] for j in picks]).mean()
        c_lo, c_hi = np.percentile(c_means, [2.5, 97.5])
        ppl_r = float(np.exp(nll.mean() - ref_nll.mean()))
        print(
            f"{name:14s} {len(u):3d} {n:6d} {kls.mean():9.5f} [{c_lo:8.5f}, {c_hi:8.5f}] "
            f"[{t_lo:8.5f}, {t_hi:8.5f}] {np.median(kls):9.5f} {np.percentile(kls, 95):9.5f} "
            f"{100.0 * agree.mean():8.2f}% {ppl_r:8.4f}"
        )

    if args.pair:
        print(f"\n=== PAIRED RATIO BOOTSTRAP 95% CI (seed={args.seed}, B={args.resamples}) ===")
        for ps in args.pair:
            if ":" not in ps:
                raise ValueError(f"Expected --pair A:B, got: {ps}")
            a, b = [x.strip() for x in ps.split(":", 1)]
            sa, _, ka, _, _ = loaded[a]
            sb, _, kb, _, _ = loaded[b]
            if not np.array_equal(sa, sb):
                raise ValueError(f"Segment alignment mismatch between {a} and {b}")
            n = len(ka)
            u = np.unique(sa)
            idx = rng.integers(0, n, size=(args.resamples, n))
            tr = ka[idx].mean(axis=1) / kb[idx].mean(axis=1)
            by_a = [ka[sa == s] for s in u]
            by_b = [kb[sb == s] for s in u]
            cr = np.empty(args.resamples, dtype=np.float64)
            for k in range(args.resamples):
                picks = rng.integers(0, len(u), size=len(u))
                cr[k] = np.concatenate([by_a[j] for j in picks]).mean() / np.concatenate([by_b[j] for j in picks]).mean()
            pt = ka.mean() / kb.mean()
            c_lo, c_hi = np.percentile(cr, [2.5, 97.5])
            t_lo, t_hi = np.percentile(tr, [2.5, 97.5])
            print(
                f"{a:12s} / {b:12s}: point={pt:6.3f}x  "
                f"cluster95=[{c_lo:6.3f}x, {c_hi:6.3f}x]  tok95=[{t_lo:6.3f}x, {t_hi:6.3f}x]"
            )

    if args.per_prompt:
        print("\n=== PER-PROMPT KL SUMMARY ===")
        for name in order:
            segs, _, kls, agree, _ = loaded[name]
            u = np.unique(segs)
            parts = [f"p{s:02d}:{kls[segs == s].mean():.5f}({int((segs == s).sum())}t)" for s in u]
            print(f"{name}: " + " ".join(parts))

    return 0


if __name__ == "__main__":
    sys.exit(main())
