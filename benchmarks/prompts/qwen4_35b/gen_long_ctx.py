#!/usr/bin/env python3
"""Deterministically materialize Qwen4 long-context .tok prompts (4K..128K)
from benchmarks/prompts/qwen4_35b/bench12/p00.tok..p11.tok.

Usage:
  python3 benchmarks/prompts/qwen4_35b/gen_long_ctx.py [--out-dir DIR]
"""

import argparse
import hashlib
import pathlib

TARGETS = [
    ("ctx_4k.tok", 4096),
    ("ctx_16k.tok", 16384),
    ("ctx_32k.tok", 32768),
    ("ctx_64k.tok", 65536),
    ("ctx_128k.tok", 131072),
]


def main() -> None:
    here = pathlib.Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=pathlib.Path, default=here,
                    help="Output directory for ctx_*k.tok files (default: script dir)")
    args = ap.parse_args()

    bench12_dir = here / "bench12"
    base_tokens: list[int] = []
    for idx in range(12):
        tok_path = bench12_dir / f"p{idx:02d}.tok"
        toks = [int(x) for x in tok_path.read_text(encoding="ascii").strip().split(",") if x.strip()]
        base_tokens.extend(toks)
    if not base_tokens:
        raise RuntimeError(f"no tokens loaded from {bench12_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for filename, n_tokens in TARGETS:
        rep = (base_tokens * ((n_tokens // len(base_tokens)) + 2))[:n_tokens]
        payload = (",".join(str(x) for x in rep) + "\n").encode("ascii")
        out_path = args.out_dir / filename
        out_path.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()[:12]
        print(f"wrote {out_path} ({n_tokens} tokens, {len(payload)} bytes, sha256={digest}...)")


if __name__ == "__main__":
    main()
