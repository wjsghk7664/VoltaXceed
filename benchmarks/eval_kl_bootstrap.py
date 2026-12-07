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


EXPECTED_COLUMNS = ["seg", "pos", "nll", "argmax", "kl", "ref_argmax", "ref_nll"]


def load_kl_tsv(
    path: pathlib.Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw_lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(raw_lines) < 2:
        raise ValueError(f"Empty KL TSV file: {path}")
    header = raw_lines[0].split("\t")
    if header != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected KL TSV header in {path}: got {header!r}, expected {EXPECTED_COLUMNS!r} "
            "(ensure --kl-ref was passed when generating --kl-dump)"
        )
    rows = [l.split("\t") for l in raw_lines[1:]]
    for idx, r in enumerate(rows, start=2):
        if len(r) != len(EXPECTED_COLUMNS):
            raise ValueError(
                f"Malformed row {idx} in {path}: expected {len(EXPECTED_COLUMNS)} tab-separated columns, got {len(r)}"
            )
    segs = np.array([int(r[0]) for r in rows], dtype=np.int64)
    poss = np.array([int(r[1]) for r in rows], dtype=np.int64)
    nll = np.array([float(r[2]) for r in rows], dtype=np.float64)
    argmax = np.array([int(r[3]) for r in rows], dtype=np.int64)
    kls = np.array([float(r[4]) for r in rows], dtype=np.float64)
    ref_argmax = np.array([int(r[5]) for r in rows], dtype=np.int64)
    ref_nll = np.array([float(r[6]) for r in rows], dtype=np.float64)

    if np.any(segs < 0) or np.any(poss < 0):
        raise ValueError(f"Negative (seg, pos) index in KL TSV: {path}")
    if not (np.all(np.isfinite(nll)) and np.all(np.isfinite(kls)) and np.all(np.isfinite(ref_nll))):
        raise ValueError(f"Non-finite floating-point value in KL TSV: {path}")

    seen = set()
    for s, p in zip(segs.tolist(), poss.tolist()):
        key = (s, p)
        if key in seen:
            raise ValueError(f"Duplicate (seg, pos)={key} in KL TSV: {path}")
        seen.add(key)

    agree = argmax == ref_argmax
    return segs, poss, nll, kls, agree, ref_argmax, ref_nll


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

    if args.resamples <= 0:
        raise ValueError(f"--resamples must be positive, got {args.resamples}")

    rng = np.random.default_rng(args.seed)
    # Cap temporary resample index/gather arrays to ~4M elements (~32 MiB int64 + ~32 MiB float64)
    # so large token counts (e.g. 100k positions x 10k resamples) stay bounded in RAM.
    max_chunk_elems = 4_000_000

    def bootstrap_token_means(vals: np.ndarray, resamples: int) -> np.ndarray:
        n = len(vals)
        chunk_b = max(1, min(resamples, max_chunk_elems // max(1, n)))
        out = np.empty(resamples, dtype=np.float64)
        for start in range(0, resamples, chunk_b):
            cnt = min(chunk_b, resamples - start)
            idx = rng.integers(0, n, size=(cnt, n))
            out[start : start + cnt] = vals[idx].mean(axis=1)
        return out

    def bootstrap_paired_ratios(vals_a: np.ndarray, vals_b: np.ndarray, resamples: int, pair_label: str) -> np.ndarray:
        n = len(vals_a)
        chunk_b = max(1, min(resamples, max_chunk_elems // max(1, n)))
        out = np.empty(resamples, dtype=np.float64)
        for start in range(0, resamples, chunk_b):
            cnt = min(chunk_b, resamples - start)
            idx = rng.integers(0, n, size=(cnt, n))
            tb_means = vals_b[idx].mean(axis=1)
            if np.any(tb_means <= 0.0):
                raise ValueError(f"Non-positive denominator KL mean in pair {pair_label}")
            out[start : start + cnt] = vals_a[idx].mean(axis=1) / tb_means
        return out

    loaded: Dict[
        str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = {}
    order: List[str] = []

    print(
        f"{'Model':14s} {'N_p':>3s} {'n_pos':>6s} {'KL_mean':>9s} {'Cluster95%_CI':>21s} "
        f"{'Tok95%_CI':>21s} {'KL_med':>9s} {'KL_p95':>9s} {'Argmax%':>9s} {'PPL_r':>8s}"
    )
    for spec in args.input:
        name, path = parse_named_input(spec)
        if name in loaded:
            raise ValueError(f"Duplicate input name {name!r}; pass explicit NAME=PATH to disambiguate")
        segs, poss, nll, kls, agree, ref_argmax, ref_nll = load_kl_tsv(path)
        loaded[name] = (segs, poss, nll, kls, agree, ref_argmax, ref_nll)
        order.append(name)

        n = len(kls)
        t_means = bootstrap_token_means(kls, args.resamples)
        t_lo, t_hi = np.percentile(t_means, [2.5, 97.5])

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
            if a not in loaded or b not in loaded:
                raise ValueError(f"Unknown --pair model name(s) in {ps!r}; loaded={order}")
            sa, pa, _, ka, _, ra, rna = loaded[a]
            sb, pb, _, kb, _, rb, rnb = loaded[b]
            if not np.array_equal(sa, sb) or not np.array_equal(pa, pb):
                raise ValueError(f"(seg, pos) alignment mismatch between {a} and {b}")
            if not np.array_equal(ra, rb):
                raise ValueError(
                    f"Reference argmax mismatch between {a} and {b} (both TSVs must share the same --kl-ref)"
                )
            if not np.array_equal(rna, rnb):
                max_diff = float(np.max(np.abs(rna - rnb)))
                raise ValueError(
                    f"Reference NLL mismatch between {a} and {b} (max_abs={max_diff:.3e}; exact match required)"
                )
            n = len(ka)
            u = np.unique(sa)
            if kb.mean() <= 0.0:
                raise ValueError(f"Non-positive denominator KL mean for {b} in pair {a}:{b}")
            tr = bootstrap_paired_ratios(ka, kb, args.resamples, f"{a}:{b}")
            by_a = [ka[sa == s] for s in u]
            by_b = [kb[sb == s] for s in u]
            cr = np.empty(args.resamples, dtype=np.float64)
            for k in range(args.resamples):
                picks = rng.integers(0, len(u), size=len(u))
                denom = np.concatenate([by_b[j] for j in picks]).mean()
                if denom <= 0.0:
                    raise ValueError(f"Non-positive cluster-bootstrap denominator KL mean for {b} in pair {a}:{b}")
                cr[k] = np.concatenate([by_a[j] for j in picks]).mean() / denom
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
            segs, _, _, kls, _, _, _ = loaded[name]
            u = np.unique(segs)
            parts = [f"p{s:02d}:{kls[segs == s].mean():.5f}({int((segs == s).sum())}t)" for s in u]
            print(f"{name}: " + " ".join(parts))

    return 0


if __name__ == "__main__":
    sys.exit(main())
