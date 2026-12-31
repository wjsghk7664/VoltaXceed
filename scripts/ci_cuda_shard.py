#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Deterministic CMake/Ninja CUDA .cu.o shard planner, packer, and merger for CI.

Allows a 7-arch all-in-one portable Linux CUDA build (`70..120a`) to distribute
`.cu.o` compilation across N parallel CI runners while linking one standard
multicall `vx` binary and running full CTest in a fast final link job.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

# Primary measured relative compile weights (seconds @ 7-arch, NVCC_THREADS=7)
# used only for LPT load balancing across shards; unknown TUs get weight 120.
_WEIGHT_HINTS: dict[str, int] = {
    "engine_pf_gemm.cu.o": 1686,
    "engine.cu.o": 1061,
    "engine_dense_gdn_input.cu.o": 802,
    "engine_dense_tc2.cu.o": 691,
    "axd_kcheck.cu.o": 622,
    "tp2_engine.cu.o": 609,
    "hybrid_engine.cu.o": 579,
    "dflash_drafter.cu.o": 562,
    "ds41_kernels_vtq.cu.o": 557,
    "engine_dense_gemv_combine.cu.o": 552,
    "engine_hc3_expert.cu.o": 480,
    "engine_kcheck.cu.o": 450,
    "engine_dense_expert.cu.o": 420,
    "engine_dense_gemv_inject.cu.o": 400,
    "engine_dense_gemv_inject_ss4.cu.o": 380,
    "engine_dense_gemv_inject_t16.cu.o": 380,
    "engine_dense_gemv_inject_t16_ss4.cu.o": 380,
    "engine_dense_gemv_store.cu.o": 350,
    "engine_s1_gemv.cu.o": 340,
    "gpu_fitq2.cu.o": 420,
    "hopper_kernels.cu.o": 950,
    "fitq1_engine_backend.cu.o": 320,
    "fitq1_tp2_backend.cu.o": 300,
    "pp_engine.cu.o": 280,
    "gpu_fitq1.cu.o": 280,
    "gpu_fitq2_moe.cu.o": 280,
    "mistral5_engine.cu.o": 260,
    "mistral5_fitq1.cu.o": 260,
    "mistral5_kernels.cu.o": 240,
    "gemma4_engine.cu.o": 240,
    "gemma4_kernels.cu.o": 240,
    "gemma4_dflash.cu.o": 220,
    "qwen4_fitq2_engine.cu.o": 220,
    "tpep_pf_ops.cu.o": 220,
    "dflash2_cuda.cu.o": 200,
    "bw_moe_kernels_sm120.cu.o": 200,
    "bw_tcgen05_sm100.cu.o": 200,
    "ds41_fitq2_engine.cu.o": 180,
    "pf_imma_sm75.cu.o": 180,
    "pf_imma_sm86.cu.o": 180,
}


def list_cu_object_targets(build_dir: Path) -> list[str]:
    proc = subprocess.run(
        ["ninja", "-C", str(build_dir), "-t", "targets", "all"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        check=True,
    )
    targets: list[str] = []
    for line in proc.stdout.splitlines():
        if ":" not in line:
            continue
        tgt = line.split(":", 1)[0].strip()
        if tgt.endswith(".cu.o"):
            targets.append(tgt)
    targets = sorted(set(targets))
    if not targets:
        raise RuntimeError(f"No .cu.o targets found in {build_dir}/build.ninja")
    return targets


def partition_targets(targets: list[str], total: int) -> list[list[str]]:
    if total < 1:
        raise ValueError(f"total shards must be >= 1, got {total}")
    weighted = sorted(
        targets,
        key=lambda t: (-_WEIGHT_HINTS.get(Path(t).name, 120), t),
    )
    buckets: list[list[str]] = [[] for _ in range(total)]
    loads = [0] * total
    for t in weighted:
        idx = min(range(total), key=lambda i: (loads[i], i))
        buckets[idx].append(t)
        loads[idx] += _WEIGHT_HINTS.get(Path(t).name, 120)
    return [sorted(b) for b in buckets]


def _check_safe_relpath(rel: str) -> None:
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Unsafe relative target path: {rel!r}")


def cmd_select(args: argparse.Namespace) -> int:
    build_dir = Path(args.build_dir)
    targets = list_cu_object_targets(build_dir)
    buckets = partition_targets(targets, args.total)
    if args.shard < 1 or args.shard > args.total:
        raise ValueError(f"shard must be in 1..{args.total}, got {args.shard}")
    selected = buckets[args.shard - 1]
    for t in selected:
        print(t)
    return 0


def cmd_pack(args: argparse.Namespace) -> int:
    build_dir = Path(args.build_dir)
    targets = list_cu_object_targets(build_dir)
    buckets = partition_targets(targets, args.total)
    if args.shard < 1 or args.shard > args.total:
        raise ValueError(f"shard must be in 1..{args.total}, got {args.shard}")
    selected = buckets[args.shard - 1]
    selected_set = set(selected)

    missing = [t for t in selected if not (build_dir / t).is_file()]
    if missing:
        raise RuntimeError(f"Missing built .cu.o files for shard {args.shard}: {missing[:5]}")

    ninja_log_path = build_dir / ".ninja_log"
    if not ninja_log_path.is_file():
        raise RuntimeError(f"Missing {ninja_log_path}")

    header = ""
    kept_entries: list[str] = []
    seen_targets: set[str] = set()
    for ln in ninja_log_path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("#"):
            if not header:
                header = ln
            continue
        parts = ln.split("\t")
        if len(parts) >= 5 and parts[3] in selected_set:
            kept_entries.append(ln)
            seen_targets.add(parts[3])

    missing_log = sorted(selected_set - seen_targets)
    if missing_log:
        raise RuntimeError(f"Targets missing from .ninja_log: {missing_log[:5]}")

    out_tar = Path(args.out)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    meta_dir = build_dir / f".ci_shard_meta_{args.shard}"
    meta_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = meta_dir / f"shard-{args.shard}.manifest.json"
    log_frag_path = meta_dir / f"shard-{args.shard}.ninja_log"
    manifest_path.write_text(
        json.dumps(
            {
                "shard": args.shard,
                "total": args.total,
                "targets": selected,
                "ninja_log_header": header or "# ninja log v5",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    log_frag_path.write_text("\n".join(kept_entries) + "\n", encoding="utf-8")

    with tarfile.open(out_tar, "w") as tf:
        for t in selected:
            _check_safe_relpath(t)
            tf.add(build_dir / t, arcname=t)
        tf.add(manifest_path, arcname=f".ci_shards/shard-{args.shard}.manifest.json")
        tf.add(log_frag_path, arcname=f".ci_shards/shard-{args.shard}.ninja_log")

    sz = out_tar.stat().st_size
    print(f"[ci_cuda_shard] Packed shard {args.shard}/{args.total}: {len(selected)} .cu.o files -> {out_tar} ({sz:,} bytes)")
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    build_dir = Path(args.build_dir)
    shards_dir = Path(args.shards_dir)
    expected_targets = set(list_cu_object_targets(build_dir))

    tar_files = sorted(shards_dir.rglob("cuda-shard-*.tar"))
    if len(tar_files) != args.expected_total:
        raise RuntimeError(
            f"Expected {args.expected_total} shard tarballs under {shards_dir}, found {len(tar_files)}: "
            f"{[str(p) for p in tar_files]}"
        )

    header = "# ninja log v5"
    merged_targets: set[str] = set()
    log_rows: list[list[str]] = []

    for tf_path in tar_files:
        with tarfile.open(tf_path, "r") as tf:
            members = tf.getmembers()
            for m in members:
                if not m.isfile():
                    continue
                _check_safe_relpath(m.name)
                dest = build_dir / m.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                if src is None:
                    raise RuntimeError(f"Cannot read {m.name} from {tf_path}")
                dest.write_bytes(src.read())

    ci_shards_dir = build_dir / ".ci_shards"
    for idx in range(1, args.expected_total + 1):
        mpath = ci_shards_dir / f"shard-{idx}.manifest.json"
        lpath = ci_shards_dir / f"shard-{idx}.ninja_log"
        if not mpath.is_file() or not lpath.is_file():
            raise RuntimeError(f"Missing shard {idx} metadata in {ci_shards_dir}")
        meta = json.loads(mpath.read_text(encoding="utf-8"))
        header = meta.get("ninja_log_header", header)
        for t in meta["targets"]:
            if t in merged_targets:
                raise RuntimeError(f"Duplicate target across shards: {t}")
            merged_targets.add(t)
        for ln in lpath.read_text(encoding="utf-8").splitlines():
            parts = ln.split("\t")
            if len(parts) >= 5:
                log_rows.append(parts)

    if merged_targets != expected_targets:
        missing = sorted(expected_targets - merged_targets)
        extra = sorted(merged_targets - expected_targets)
        raise RuntimeError(
            f"Shard target mismatch: missing={len(missing)} ({missing[:5]}), extra={len(extra)} ({extra[:5]})"
        )

    # Strip `depfile` / `deps` from CUDA_COMPILER__* rules in CMakeFiles/rules.ninja
    # so Ninja uses the merged .ninja_log command hashes + object mtimes without
    # flagging missing .ninja_deps entries on a clean link-only CI runner.
    rules_ninja = build_dir / "CMakeFiles" / "rules.ninja"
    if rules_ninja.is_file():
        in_cuda_rule = False
        patched_rules: list[str] = []
        for raw_ln in rules_ninja.read_text(encoding="utf-8").splitlines():
            if raw_ln.startswith("rule "):
                in_cuda_rule = raw_ln.startswith("rule CUDA_COMPILER__")
                patched_rules.append(raw_ln)
                continue
            if in_cuda_rule and (raw_ln.startswith("  depfile =") or raw_ln.startswith("  deps =")):
                continue
            patched_rules.append(raw_ln)
        rules_ninja.write_text("\n".join(patched_rules) + "\n", encoding="utf-8")

    # Set every prebuilt .cu.o mtime strictly newer than configure outputs & checkout files,
    # and write matching mtime_ns into .ninja_log so Ninja sees 100% up-to-date objects.
    now_ns = max(
        time.time_ns(),
        (build_dir / "build.ninja").stat().st_mtime_ns,
        rules_ninja.stat().st_mtime_ns if rules_ninja.is_file() else 0,
    ) + 2_000_000_000
    mtime_by_target: dict[str, int] = {}
    for t in sorted(merged_targets):
        obj = build_dir / t
        if not obj.is_file():
            raise RuntimeError(f"Extracted object missing: {obj}")
        os.utime(obj, ns=(now_ns, now_ns))
        mtime_by_target[t] = obj.stat().st_mtime_ns

    ninja_log_lines = [header]
    for parts in log_rows:
        tgt = parts[3]
        if tgt in mtime_by_target:
            parts[2] = str(mtime_by_target[tgt])
            ninja_log_lines.append("\t".join(parts))
    (build_dir / ".ninja_log").write_text("\n".join(ninja_log_lines) + "\n", encoding="utf-8")

    # Fail-closed dry-run assertion: ZERO .cu.o targets may be scheduled for rebuild.
    dry = subprocess.run(
        ["ninja", "-C", str(build_dir), "-n"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        check=True,
    )
    rebuilt_cu = [ln for ln in dry.stdout.splitlines() if ".cu.o" in ln and "Building CUDA object" in ln]
    if rebuilt_cu:
        raise RuntimeError(
            f"Merged shards failed up-to-date check; Ninja would rebuild {len(rebuilt_cu)} .cu.o targets:\n"
            + "\n".join(rebuilt_cu[:10])
        )

    print(
        f"[ci_cuda_shard] Merged {args.expected_total} shards: {len(merged_targets)} .cu.o targets verified 100% up-to-date (0 CUDA rebuilds)."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="CMake/Ninja CUDA .cu.o shard helper for CI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sel = sub.add_parser("select")
    p_sel.add_argument("--build-dir", required=True)
    p_sel.add_argument("--shard", type=int, required=True)
    p_sel.add_argument("--total", type=int, required=True)

    p_pack = sub.add_parser("pack")
    p_pack.add_argument("--build-dir", required=True)
    p_pack.add_argument("--shard", type=int, required=True)
    p_pack.add_argument("--total", type=int, required=True)
    p_pack.add_argument("--out", required=True)

    p_merge = sub.add_parser("merge")
    p_merge.add_argument("--build-dir", required=True)
    p_merge.add_argument("--shards-dir", required=True)
    p_merge.add_argument("--expected-total", type=int, required=True)

    args = ap.parse_args()
    if args.cmd == "select":
        return cmd_select(args)
    if args.cmd == "pack":
        return cmd_pack(args)
    return cmd_merge(args)


if __name__ == "__main__":
    sys.exit(main())
