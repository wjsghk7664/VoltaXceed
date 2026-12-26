#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Losslessly strip role=="vision" tensors from a FITQ 1.0 (.fitq) or FITQ 2.0 (fitq_manifest.json + .safetensors) checkpoint.

Saves ~1.56 GiB on NemoChonk-Nano-95B (and ~1.6 GiB on NemoChonk-Flash-422B) for
text-only deployments without re-quantizing or modifying any LLM weight byte.

Supports BOTH container versions automatically (pure Python 3.9+ stdlib, zero external dependencies):
  - **FITQ 1.0** (``.fitq`` binary container, ``FORMAT.md`` §3.1-§3.3, §4.2.1):
    - Sorted ``(tensor_name, part_name)`` payload order, strict 64-byte alignment (zero-filled gaps)
    - Exact recomputation of ``meta.tensor_sha256``, ``meta.weights_sha256``, and ``meta.signature``
    - Exclusive directory lockfile + transactional atomic swap with rollback
  - **FITQ 2.0** (``fitq_manifest.json`` + sharded ``.safetensors`` + ``model.safetensors.index.json``):
    - Drops whole dedicated ``vision`` shards with zero bytes copied
    - Zero-copy links or copies untouched non-vision shards via ``--link-mode copy|auto|symlink|hardlink``
    - Repacks mixed shards cleanly with strict ``256 B`` header/tensor alignment, zero-filled ``__fitq_pad_<i>``,
      and ``16 KiB`` shard padding (``__fitq_shard_pad``)
    - Renumbers remaining shards, re-indexes ``model.safetensors.index.json`` (``weight_map``, ``metadata.total_size``),
      recomputes canonical float-free layout-invariant ``meta.weights_sha256`` and ``meta.signature``,
      and self-verifies full container integrity after writing!

Usage:
  python scripts/fitq_strip_vision.py INPUT_MODEL.fitq OUTPUT_MODEL.fitq
  python scripts/fitq_strip_vision.py INPUT_DIR OUTPUT_DIR --copy-companions
  python scripts/fitq_strip_vision.py INPUT_V2_DIR OUTPUT_V2_DIR --copy-companions --link-mode auto
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import uuid
from pathlib import Path
from typing import Any

ALIGN = 64
COPY_CHUNK = 16 * 1024 * 1024  # 16 MiB streaming copy
_ZERO_1M = b"\x00" * (1 << 20)

# ---- FITQ 2.0 constants (FORMAT.md v2) ----
MANIFEST_NAME = "fitq_manifest.json"
SAFETENSORS_EXT = ".safetensors"
SAFETENSORS_SINGLE_NAME = "model.safetensors"
SAFETENSORS_INDEX_NAME = "model.safetensors.index.json"
TILE_ORDER_V2 = "input_major"
ALIGN_V2 = 256
SHARD_ALIGN_V2 = 16384
PAD_TENSOR_PREFIX = "__fitq_pad_"
SHARD_PAD_TENSOR = "__fitq_shard_pad"
QUANT_METHOD = "fitq"
VALID_SNAPSHOTS_V2 = frozenset({"2.0", "2.0-dev"})
ALIGNED_PART_SUFFIXES_V2 = (".streams", ".q", ".s_row", ".scales")
LEGACY_V1_CODES = frozenset({"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"})
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SHARD_STEM_RE = re.compile(r"^(.+?)-\d{5}-of-\d{5}\.safetensors$")

DTYPE_ITEMSIZE: dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "U16": 2, "I16": 2,
    "U32": 4, "I32": 4, "U64": 8, "I64": 8, "F16": 2,
    "BF16": 2, "F32": 4, "F64": 8, "F8_E4M3": 1, "F8_E5M2": 1,
}

# Inference-relevant companion files: tracked entries (meta.source_files) are updated atomically with the weights;
# untracked entries are copied when absent and rejected before modifying dst_dir if an existing file differs.
_RUNTIME_COMPANION_NAMES = frozenset({
    "config.json",
    "params.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "tekken.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "vocab.json",
    "merges.txt",
})

# Non-runtime documentation/license companions: if untracked in meta.source_files, copied only when absent.
_DOC_COMPANION_NAMES = frozenset({
    "LICENSE",
    "LICENSE.md",
    "LICENSE.txt",
    "README.md",
})


def _is_runtime_companion(name: str) -> bool:
    if name in _RUNTIME_COMPANION_NAMES:
        return True
    lo = name.lower()
    return lo.endswith(".gguf") and "mtp" in lo


def _is_doc_companion(name: str) -> bool:
    return name in _DOC_COMPANION_NAMES


def _safe_rel_path(rel_name: str) -> Path:
    rp = Path(rel_name)
    if rp.is_absolute() or ".." in rp.parts or not rp.parts:
        raise ValueError(f"unsafe relative path in meta.source_files: {rel_name!r}")
    return rp


def _is_int(x: Any) -> bool:
    return type(x) is int


def _is_all_zero(buf: bytes) -> bool:
    n = len(buf)
    pos = 0
    while pos < n:
        end = min(pos + len(_ZERO_1M), n)
        if buf[pos:end] != _ZERO_1M[: end - pos]:
            return False
        pos = end
    return True


def _canonical_json_ascii(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _reject_const(name: str) -> Any:
    raise ValueError(f"non-JSON constant disallowed: {name!r}")


@contextlib.contextmanager
def _output_dir_lock(dst_dir: Path, run_id: str):
    """Acquire an exclusive per-directory lockfile via atomic O_CREAT|O_EXCL to prevent concurrent mutations."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    lock_path = dst_dir / ".fitq_strip_vision.lock"
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(str(lock_path), flags, 0o600)
    except FileExistsError as exc:
        raise RuntimeError(
            f"concurrent fitq_strip_vision operation already active on {dst_dir} (lockfile: {lock_path})"
        ) from exc
    try:
        try:
            os.write(fd, f"pid={os.getpid()} run={run_id}\n".encode("ascii"))
        finally:
            os.close(fd)
    except Exception:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    try:
        yield
    finally:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError as exc:
            print(
                f"warning: failed to remove lockfile {lock_path} ({exc}); "
                f"remove it manually once no fitq_strip_vision process is running",
                file=sys.stderr,
            )


def align64(n: int) -> int:
    return (n + (ALIGN - 1)) & ~(ALIGN - 1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(COPY_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# Auto-detection (FITQ 1.0 vs FITQ 2.0)
# =============================================================================

def detect_fitq_version(src: Path) -> tuple[int, Path]:
    """Return ``(1, fitq_file)`` for FITQ 1.0 or ``(2, manifest_json)`` for FITQ 2.0."""
    if src.is_dir():
        man = src / MANIFEST_NAME
        fitqs = sorted(p for p in src.iterdir() if p.is_file() and p.name.endswith(".fitq"))
        if man.is_file() and fitqs:
            raise ValueError(
                f"{src}: ambiguous FITQ directory containing both {MANIFEST_NAME} (v2) and {[p.name for p in fitqs]} (v1)"
            )
        if man.is_file():
            return 2, man
        if len(fitqs) == 1:
            return 1, fitqs[0]
        raise ValueError(f"{src}: expected {MANIFEST_NAME} (v2) or exactly 1 .fitq file (v1), found {len(fitqs)}")
    if not src.is_file():
        raise ValueError(f"{src}: input path does not exist")
    if src.name == MANIFEST_NAME or src.suffix.lower() == ".json":
        return 2, src
    if src.suffix.lower() == SAFETENSORS_EXT:
        man = src.parent / MANIFEST_NAME
        if not man.is_file():
            raise ValueError(f"{src}: sibling {MANIFEST_NAME} not found")
        return 2, man
    if src.suffix.lower() == ".fitq":
        return 1, src
    with src.open("rb") as f:
        head = f.read(4)
    if head == b"FITQ":
        return 1, src
    if head.lstrip().startswith(b"{"):
        return 2, src
    raise ValueError(f"{src}: unrecognized FITQ checkpoint")


# =============================================================================
# FITQ 1.0 implementation (100% preserved)
# =============================================================================

def read_fitq_header(path: Path) -> tuple[dict, int, int]:
    file_size = path.stat().st_size
    if file_size < 16:
        raise ValueError(f"{path}: file shorter than 16 bytes")
    with path.open("rb") as f:
        prefix = f.read(16)
        if prefix[:4] != b"FITQ":
            raise ValueError(f"{path}: not a FITQ container (magic={prefix[:4]!r})")
        cver = struct.unpack_from("<I", prefix, 4)[0]
        if cver != 1:
            raise ValueError(f"{path}: unsupported container version {cver} != 1")
        hdr_len = struct.unpack_from("<Q", prefix, 8)[0]
        if hdr_len > file_size - 16 or ((16 + hdr_len) % ALIGN) != 0:
            raise ValueError(f"{path}: invalid header length {hdr_len}")
        hdr_raw = f.read(hdr_len)
    hdr_text = hdr_raw.rstrip(b" ").decode("utf-8")
    hdr = json.loads(hdr_text)
    return hdr, 16 + hdr_len, file_size


def verify_fitq_container(path: Path, *, verify_payload: bool = True) -> tuple[int, int]:
    """Verify FITQ 1.0 prefix, signature, weights_sha256, strict §3.3 part layout, and per-tensor payload SHA-256."""
    hdr, payload_off, file_size = read_fitq_header(path)
    with path.open("rb") as f:
        f.seek(16)
        hdr_bytes = f.read(payload_off - 16).rstrip(b" ")
    hdr_str = hdr_bytes.decode("utf-8")

    meta = hdr["meta"]
    tensors = hdr["tensors"]
    tsha = meta["tensor_sha256"]
    if set(tsha.keys()) != set(tensors.keys()):
        raise ValueError("meta.tensor_sha256 keys do not match tensors keys")

    tsha_json = json.dumps(tsha, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
    tensors_json = json.dumps(tensors, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
    want_w = hashlib.sha256(
        ('{"tensor_sha256":' + tsha_json + ',"tensors":' + tensors_json + "}").encode("utf-8")
    ).hexdigest()
    if meta["weights_sha256"] != want_w:
        raise ValueError(f"weights_sha256 mismatch: header={meta['weights_sha256']} computed={want_w}")

    sig = meta["signature"]
    sig_needle = f'"signature":"{sig}"'
    if hdr_str.count(sig_needle) != 1:
        raise ValueError("meta.signature span lookup failed")
    zeroed = hdr_str.replace(sig_needle, '"signature":"' + ("0" * 64) + '"', 1)
    want_sig = hashlib.sha256(zeroed.encode("utf-8")).hexdigest()
    if sig != want_sig:
        raise ValueError(f"signature mismatch: header={sig} computed={want_sig}")

    plen = file_size - payload_off
    end = 0
    first = True
    n_parts = 0
    with path.open("rb") as f:
        for tname in sorted(tensors.keys()):
            parts = tensors[tname]["parts"]
            th = hashlib.sha256() if verify_payload else None
            for pname in sorted(parts.keys()):
                off, nb = int(parts[pname][0]), int(parts[pname][1])
                want_off = 0 if first else align64(end)
                first = False
                if off != want_off:
                    raise ValueError(f"tensors[{tname!r}].parts[{pname!r}]: offset {off} != expected {want_off}")
                if verify_payload:
                    if off > end:
                        f.seek(payload_off + end)
                        gap = f.read(off - end)
                        if not _is_all_zero(gap):
                            raise ValueError(f"non-zero alignment gap before tensors[{tname!r}].parts[{pname!r}]")
                    f.seek(payload_off + off)
                    rem = nb
                    while rem > 0:
                        chunk = f.read(min(COPY_CHUNK, rem))
                        if not chunk:
                            raise ValueError(f"unexpected EOF verifying tensors[{tname!r}].parts[{pname!r}]")
                        assert th is not None
                        th.update(chunk)
                        rem -= len(chunk)
                end = off + nb
                n_parts += 1
            if verify_payload:
                assert th is not None
                got_tsha = th.hexdigest()
                if got_tsha != tsha[tname]:
                    raise ValueError(
                        f"tensor_sha256 mismatch for {tname!r}: header={tsha[tname]} actual={got_tsha}"
                    )
    if end != plen:
        raise ValueError(f"payload size {plen} != final part end {end}")
    return len(tensors), n_parts


def _validate_source_files_in_dir(root_dir: Path, source_files: dict, label: str) -> None:
    if not isinstance(source_files, dict):
        return
    for rel_name, meta_ent in source_files.items():
        if not isinstance(meta_ent, dict):
            continue
        rp = _safe_rel_path(rel_name)
        ent_path = root_dir / rp
        if not ent_path.is_file():
            raise ValueError(f"{label} companion missing for meta.source_files[{rel_name!r}]: {ent_path}")
        want_bytes = meta_ent.get("bytes")
        if want_bytes is not None and ent_path.stat().st_size != int(want_bytes):
            raise ValueError(
                f"{label} companion {ent_path} size mismatch vs meta.source_files "
                f"(expected={want_bytes}, got={ent_path.stat().st_size})"
            )
        want_sha = meta_ent.get("sha256")
        if want_sha:
            got_sha = sha256_file(ent_path)
            if got_sha != want_sha:
                raise ValueError(
                    f"{label} companion {ent_path} sha256 mismatch vs meta.source_files "
                    f"(expected={want_sha}, got={got_sha})"
                )


def _stage_companions(
    src_dir: Path,
    skip_src_names: set[str],
    dst_dir: Path,
    source_files: dict,
    run_id: str,
) -> list[tuple[Path, Path]]:
    _validate_source_files_in_dir(src_dir, source_files, "source")

    manifest_entries: dict[Path, dict] = {}
    if isinstance(source_files, dict):
        for rel_name, meta_ent in source_files.items():
            if isinstance(meta_ent, dict):
                manifest_entries[_safe_rel_path(rel_name)] = meta_ent

    plan: list[tuple[Path, Path, dict | None]] = []
    for rp in sorted(manifest_entries.keys()):
        plan.append((src_dir / rp, dst_dir / rp, manifest_entries[rp]))
    for ent in sorted(src_dir.iterdir()):
        if ent.name in skip_src_names or not ent.is_file():
            continue
        if ent.name.endswith(SAFETENSORS_EXT) or ent.name.endswith(SAFETENSORS_EXT + ".index.json"):
            continue
        rp = Path(ent.name)
        if rp in manifest_entries:
            continue
        target = dst_dir / rp
        if _is_runtime_companion(ent.name):
            if target.exists():
                if not target.is_file() or sha256_file(target) != sha256_file(ent):
                    raise ValueError(
                        f"existing untracked runtime companion {target} differs from source {ent}; "
                        f"remove stale companion files or write to an empty output directory"
                    )
            else:
                plan.append((ent, target, None))
        elif _is_doc_companion(ent.name) and not target.exists():
            plan.append((ent, target, None))

    if dst_dir.is_dir():
        for dst_ent in sorted(dst_dir.iterdir()):
            if not dst_ent.is_file() or dst_ent.name in skip_src_names:
                continue
            rp = Path(dst_ent.name)
            if rp in manifest_entries:
                continue
            if _is_runtime_companion(dst_ent.name) and not (src_dir / rp).is_file():
                raise ValueError(
                    f"stale runtime companion {dst_ent} exists in output directory {dst_dir} "
                    f"but is absent from source {src_dir}; remove stale companion files or use an empty output directory"
                )

    staged: list[tuple[Path, Path]] = []
    created_tmps: list[Path] = []
    try:
        for src_ent, target, meta_ent in plan:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file() and sha256_file(target) == sha256_file(src_ent):
                continue
            tmp_c = target.with_name(f"{target.name}.strip_tmp.{run_id}")
            created_tmps.append(tmp_c)
            shutil.copy2(src_ent, tmp_c)
            if meta_ent is not None:
                want_bytes = meta_ent.get("bytes")
                if want_bytes is not None and tmp_c.stat().st_size != int(want_bytes):
                    raise ValueError(f"staged companion {tmp_c} size mismatch vs meta.source_files")
                want_sha = meta_ent.get("sha256")
                if want_sha and sha256_file(tmp_c) != want_sha:
                    raise ValueError(f"staged companion {tmp_c} sha256 mismatch vs meta.source_files")
            staged.append((tmp_c, target))
    except Exception:
        for tmp_p in created_tmps:
            tmp_p.unlink(missing_ok=True)
        raise
    return staged


def _commit_staged_transaction(
    staged_pairs: list[tuple[Path, Path]],
    dst_dir: Path,
    source_files: dict | None,
    run_id: str,
) -> None:
    """Atomically swap staged files into place with backup-preserving rollback on failure."""
    if not staged_pairs:
        return

    if len(staged_pairs) == 1:
        tmp_p, target = staged_pairs[0]
        try:
            if source_files is not None:
                _validate_source_files_in_dir(dst_dir, source_files, "output")
            os.replace(tmp_p, target)
        except Exception:
            tmp_p.unlink(missing_ok=True)
            raise
        return

    swapped: list[tuple[Path, Path | None]] = []
    try:
        for tmp_p, target in staged_pairs:
            bak_p: Path | None = None
            if target.exists() or target.is_symlink():
                bak_p = target.with_name(f"{target.name}.strip_bak.{run_id}")
                os.replace(target, bak_p)
            swapped.append((target, bak_p))
            os.replace(tmp_p, target)
        if source_files is not None:
            _validate_source_files_in_dir(dst_dir, source_files, "output")
    except Exception as orig_exc:
        unrestored: list[str] = []
        for target, bak_p in reversed(swapped):
            if bak_p is not None and (bak_p.exists() or bak_p.is_symlink()):
                try:
                    os.replace(bak_p, target)
                except OSError as rb_err:
                    unrestored.append(f"{target} (backup preserved at {bak_p}: {rb_err})")
            else:
                try:
                    target.unlink(missing_ok=True)
                except OSError as rb_err:
                    unrestored.append(f"{target} (failed to remove newly created file during rollback: {rb_err})")
        for tmp_p, _ in staged_pairs:
            try:
                tmp_p.unlink(missing_ok=True)
            except OSError:
                pass
        if unrestored:
            raise RuntimeError(
                f"commit failed ({orig_exc}); rollback incomplete — backups preserved: {'; '.join(unrestored)}"
            ) from orig_exc
        raise
    for _, bak_p in swapped:
        if bak_p is not None:
            bak_p.unlink(missing_ok=True)


def _select_vision_drops(src_tensors: dict[str, dict[str, Any]], label: str) -> tuple[set[str], list[str]]:
    vision_names = {k for k, rec in src_tensors.items() if rec.get("role") == "vision"}
    if not vision_names:
        raise ValueError(f"{label}: no role=='vision' tensors found (already text-only)")

    kept_non_signs = {
        k for k, rec in src_tensors.items()
        if k not in vision_names and rec.get("kind") != "signs"
    }
    referenced_signs = set()
    for k in kept_non_signs:
        for sk in ("sign_in", "sign_out"):
            sv = src_tensors[k].get(sk)
            if isinstance(sv, str):
                referenced_signs.add(sv)
    vision_only_signs = {
        k for k, rec in src_tensors.items()
        if rec.get("kind") == "signs"
        and k not in referenced_signs
        and any(src_tensors[v].get(sk) == k for v in vision_names for sk in ("sign_in", "sign_out"))
    }
    drop_names = vision_names | vision_only_signs
    kept_names = sorted(k for k in src_tensors.keys() if k not in drop_names)
    return drop_names, kept_names


def strip_fitq_vision(
    src_path: Path,
    dst_path: Path,
    verify: bool = True,
    *,
    copy_companions_from: Path | None = None,
) -> dict:
    """Losslessly strip vision tensors from a FITQ 1.0 ``.fitq`` binary container."""
    if src_path.resolve() == dst_path.resolve():
        raise ValueError("input and output paths must differ (refusing unsafe in-place overwrite)")
    verify_fitq_container(src_path, verify_payload=False)
    hdr, src_payload_off, src_size = read_fitq_header(src_path)
    src_tensors: dict = hdr["tensors"]
    src_meta: dict = hdr["meta"]
    src_tsha: dict = src_meta["tensor_sha256"]
    src_source_files: dict = src_meta.get("source_files") or {}

    if copy_companions_from is not None:
        _validate_source_files_in_dir(copy_companions_from, src_source_files, "source")

    drop_names, kept_names = _select_vision_drops(src_tensors, str(src_path))

    new_tensors: dict = {}
    new_tsha: dict = {}
    copy_plan: list[tuple[str, list[tuple[int, int, int]]]] = []
    cur_end = 0
    first = True
    dropped_bytes = 0
    for k in drop_names:
        for _, nb in src_tensors[k]["parts"].values():
            dropped_bytes += int(nb)

    for tname in kept_names:
        rec = dict(src_tensors[tname])
        old_parts = rec["parts"]
        new_parts = {}
        t_spans: list[tuple[int, int, int]] = []
        for pname in sorted(old_parts.keys()):
            old_off, nb = int(old_parts[pname][0]), int(old_parts[pname][1])
            new_off = 0 if first else align64(cur_end)
            first = False
            new_parts[pname] = [new_off, nb]
            t_spans.append((src_payload_off + old_off, new_off, nb))
            cur_end = new_off + nb
        copy_plan.append((tname, t_spans))
        rec["parts"] = new_parts
        new_tensors[tname] = rec
        new_tsha[tname] = src_tsha[tname]

    new_meta = dict(src_meta)
    new_meta["tensor_sha256"] = new_tsha
    tsha_json = json.dumps(new_tsha, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
    tensors_json = json.dumps(new_tensors, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
    new_meta["weights_sha256"] = hashlib.sha256(
        ('{"tensor_sha256":' + tsha_json + ',"tensors":' + tensors_json + "}").encode("utf-8")
    ).hexdigest()
    new_meta["signature"] = "0" * 64

    new_hdr = {
        "format": "FITQ",
        "version": 1,
        "meta": new_meta,
        "tensors": new_tensors,
    }
    hdr_zero_bytes = json.dumps(new_hdr, separators=(",", ":"), ensure_ascii=False, sort_keys=True).encode("utf-8")
    sig = hashlib.sha256(hdr_zero_bytes).hexdigest()
    new_meta["signature"] = sig
    hdr_final_bytes = json.dumps(new_hdr, separators=(",", ":"), ensure_ascii=False, sort_keys=True).encode("utf-8")
    if len(hdr_final_bytes) != len(hdr_zero_bytes):
        raise RuntimeError("internal error: signature serialization changed header byte length")

    padded_hdr_len = align64(16 + len(hdr_final_bytes)) - 16
    hdr_pad = b" " * (padded_hdr_len - len(hdr_final_bytes))

    run_id = f"{os.getpid()}.{uuid.uuid4().hex[:12]}"
    with _output_dir_lock(dst_path.parent, run_id):
        tmp_path = dst_path.with_name(f"{dst_path.name}.strip_tmp.{run_id}")
        staged_pairs: list[tuple[Path, Path]] = []
        try:
            with src_path.open("rb") as fin, tmp_path.open("wb") as fout:
                fout.write(b"FITQ")
                fout.write(struct.pack("<IQ", 1, padded_hdr_len))
                fout.write(hdr_final_bytes)
                fout.write(hdr_pad)
                written_rel = 0
                for tname, t_spans in copy_plan:
                    th = hashlib.sha256()
                    for src_abs_off, dst_rel_off, nb in t_spans:
                        if dst_rel_off > written_rel:
                            fout.write(b"\x00" * (dst_rel_off - written_rel))
                            written_rel = dst_rel_off
                        fin.seek(src_abs_off)
                        rem = nb
                        while rem > 0:
                            chunk = fin.read(min(COPY_CHUNK, rem))
                            if not chunk:
                                raise IOError(f"unexpected EOF reading {src_path} at offset {src_abs_off}")
                            th.update(chunk)
                            fout.write(chunk)
                            rem -= len(chunk)
                        written_rel += nb
                    got_tsha = th.hexdigest()
                    if got_tsha != src_tsha[tname]:
                        raise ValueError(
                            f"source payload corrupted for {tname!r}: expected tensor_sha256={src_tsha[tname]}, got={got_tsha}"
                        )
            if verify:
                verify_fitq_container(tmp_path, verify_payload=True)
            staged_pairs.append((tmp_path, dst_path))
            if copy_companions_from is not None:
                staged_pairs.extend(
                    _stage_companions(copy_companions_from, {src_path.name}, dst_path.parent, src_source_files, run_id)
                )
        except Exception:
            tmp_path.unlink(missing_ok=True)
            for tp, _ in staged_pairs:
                tp.unlink(missing_ok=True)
            raise

        _commit_staged_transaction(
            staged_pairs,
            dst_path.parent,
            src_source_files if copy_companions_from is not None else None,
            run_id,
        )
        dst_size = dst_path.stat().st_size

    return {
        "version": 1,
        "src_bytes": src_size,
        "dst_bytes": dst_size,
        "saved_bytes": src_size - dst_size,
        "dropped_tensors": len(drop_names),
        "dropped_payload_bytes": dropped_bytes,
        "kept_tensors": len(kept_names),
        "weights_sha256": new_meta["weights_sha256"],
        "signature": sig,
        "source_files": src_source_files,
    }


# =============================================================================
# FITQ 2.0 implementation (FORMAT.md v2, pure stdlib)
# =============================================================================

def _is_pad_v2(st_name: str) -> bool:
    return st_name == SHARD_PAD_TENSOR or st_name.startswith(PAD_TENSOR_PREFIX)


def _needs_align_256(st_name: str, nbytes: int) -> bool:
    return nbytes >= ALIGN_V2 or st_name.endswith(ALIGNED_PART_SUFFIXES_V2)


def _index_name_v2(shards_meta: list[dict[str, Any]]) -> str:
    fn = str(shards_meta[0]["file"])
    m = _SHARD_STEM_RE.match(fn)
    if m:
        return f"{m.group(1)}{SAFETENSORS_EXT}.index.json"
    if fn.endswith(SAFETENSORS_EXT):
        return f"{fn[:-len(SAFETENSORS_EXT)]}{SAFETENSORS_EXT}.index.json"
    return SAFETENSORS_INDEX_NAME


def _skip_ws_b(t: bytes, i: int) -> int:
    while i < len(t) and t[i] in b" \t\n\r":
        i += 1
    return i


def _val_end_b(t: bytes, i: int) -> int:
    c = t[i : i + 1]
    if c == b'"':
        j = i + 1
        while j < len(t):
            ch = t[j : j + 1]
            if ch == b"\\":
                j += 2
            elif ch == b'"':
                return j + 1
            else:
                j += 1
        raise ValueError("unterminated JSON string")
    if c in (b"{", b"["):
        depth, j = 0, i
        while j < len(t):
            ch = t[j : j + 1]
            if ch == b'"':
                j = _val_end_b(t, j)
                continue
            if ch in (b"{", b"["):
                depth += 1
            elif ch in (b"}", b"]"):
                depth -= 1
                if depth == 0:
                    return j + 1
            j += 1
        raise ValueError("unterminated JSON container")
    j = i
    while j < len(t) and t[j : j + 1] not in b",}] \t\n\r":
        j += 1
    return j


def _obj_spans_b(t: bytes, i: int) -> dict[str, tuple[int, int]]:
    i = _skip_ws_b(t, i)
    if t[i : i + 1] != b"{":
        raise ValueError("expected JSON object")
    i = _skip_ws_b(t, i + 1)
    out: dict[str, tuple[int, int]] = {}
    if t[i : i + 1] == b"}":
        return out
    while True:
        i = _skip_ws_b(t, i)
        if t[i : i + 1] != b'"':
            raise ValueError("expected string key")
        ke = _val_end_b(t, i)
        key = json.loads(t[i:ke].decode("utf-8"))
        i = _skip_ws_b(t, ke)
        if t[i : i + 1] != b":":
            raise ValueError("expected ':'")
        vs = _skip_ws_b(t, i + 1)
        ve = _val_end_b(t, vs)
        out[key] = (vs, ve)
        i = _skip_ws_b(t, ve)
        if t[i : i + 1] == b",":
            i += 1
            continue
        if t[i : i + 1] == b"}":
            return out
        raise ValueError("expected ',' or '}'")


def logical_weights_sha256_v2(tensor_sha256: dict[str, str], tensors: dict[str, dict[str, Any]]) -> str:
    """FORMAT.md §1.2 float-free layout-invariant weights_sha256 for container version 2."""
    logical: dict[str, dict[str, Any]] = {}
    for name in sorted(tensors):
        rec = tensors[name]
        ent: dict[str, Any] = {}
        for k, v in rec.items():
            if k in ("parts", "shard"):
                continue
            if k == "unit" and type(v) in (int, float):
                fv = float(v)
                if not math.isfinite(fv):
                    raise ValueError(f"non-finite unit on {name!r}: {v!r}")
                ent[k] = struct.pack(">f", fv).hex()
            else:
                ent[k] = v
        logical[name] = ent
    preimage = _canonical_json_ascii({"tensor_sha256": tensor_sha256, "tensors": logical}).encode("ascii")
    return hashlib.sha256(preimage).hexdigest()


def _sign_manifest_v2(
    tensors_in: dict[str, dict[str, Any]],
    tensor_hashes: dict[str, str],
    shards_meta: list[dict[str, Any]],
    meta_in: dict[str, Any],
) -> tuple[bytes, dict[str, Any]]:
    tensors = {n: dict(tensors_in[n]) for n in sorted(tensors_in)}
    meta = dict(meta_in)
    for k in ("sizes", "stats", "weights_sha256", "signature"):
        meta.pop(k, None)
    meta["shards"] = list(shards_meta)
    meta["tensor_sha256"] = {n: tensor_hashes[n] for n in sorted(tensor_hashes)}
    meta["weights_sha256"] = logical_weights_sha256_v2(meta["tensor_sha256"], tensors)
    meta["signature"] = "0" * 64
    doc = {
        "format": "FITQ",
        "meta": meta,
        "tensors": tensors,
        "tile_order": TILE_ORDER_V2,
        "version": 2,
    }
    raw_zero = _canonical_json_ascii(doc).encode("ascii")
    top = _obj_spans_b(raw_zero, 0)
    msp = _obj_spans_b(raw_zero, top["meta"][0])
    a, b = msp["signature"]
    if raw_zero[a:b] != b'"' + (b"0" * 64) + b'"':
        raise RuntimeError("failed to locate meta.signature span")
    sig = hashlib.sha256(raw_zero).hexdigest()
    meta["signature"] = sig
    signed = raw_zero[: a + 1] + sig.encode("ascii") + raw_zero[b - 1 :]
    if _canonical_json_ascii(doc).encode("ascii") != signed:
        raise RuntimeError("signed FITQ 2.0 manifest is not canonical")
    return signed, doc


def _read_st_header_v2(path: Path) -> tuple[int, int, dict[str, Any], list[tuple[int, int, str]]]:
    if not path.is_file():
        raise ValueError(f"missing safetensors shard: {path}")
    sz = path.stat().st_size
    if sz < 8 or (sz % SHARD_ALIGN_V2) != 0:
        raise ValueError(f"{path}: shard size {sz} B is not a multiple of {SHARD_ALIGN_V2} B")
    with path.open("rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        if hlen == 0 or 8 + hlen > sz:
            raise ValueError(f"{path}: invalid safetensors header length {hlen}")
        doff = 8 + hlen
        if (doff % ALIGN_V2) != 0:
            raise ValueError(f"{path}: data_offset {doff} is not {ALIGN_V2}-byte aligned")
        raw = f.read(hlen)
    hdr = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_dup_keys, parse_constant=_reject_const)
    if type(hdr) is not dict:
        raise ValueError(f"{path}: safetensors header not an object")
    smeta = hdr.get("__metadata__")
    if type(smeta) is not dict or smeta.get("format") != QUANT_METHOD or smeta.get("tile_order") != TILE_ORDER_V2:
        raise ValueError(f"{path}: missing FITQ 2.0 __metadata__")
    data_len = sz - doff
    spans: list[tuple[int, int, str]] = []
    pad_spans: list[tuple[int, int, str]] = []
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        if type(v) is not dict:
            raise ValueError(f"{path}: entry {k!r} not an object")
        dt, sh, offs = v.get("dtype"), v.get("shape"), v.get("data_offsets")
        if dt not in DTYPE_ITEMSIZE or type(sh) is not list or type(offs) is not list or len(offs) != 2:
            raise ValueError(f"{path}: malformed entry {k!r}")
        if not (0 <= offs[0] <= offs[1] <= data_len):
            raise ValueError(f"{path}: out-of-bounds data_offsets on {k!r}")
        nb = offs[1] - offs[0]
        if nb != math.prod(sh) * DTYPE_ITEMSIZE[dt]:
            raise ValueError(f"{path}: byte span mismatch on {k!r}")
        if _is_pad_v2(k):
            if dt != "U8" or len(sh) != 1:
                raise ValueError(f"{path}: pad tensor {k!r} must be 1D U8")
            pad_spans.append((doff + offs[0], doff + offs[1], k))
        elif _needs_align_256(k, nb) and (offs[0] % ALIGN_V2) != 0:
            raise ValueError(f"{path}: tensor {k!r} offset {offs[0]} not {ALIGN_V2}-byte aligned")
        spans.append((offs[0], offs[1], k))
    spans.sort()
    pos = 0
    for s0, s1, k in spans:
        if s0 != pos:
            raise ValueError(f"{path}: tensor {k!r} offset {s0} != contiguous {pos}")
        pos = s1
    if pos != data_len:
        raise ValueError(f"{path}: tensors end at {pos} != data_len {data_len}")
    return sz, doff, hdr, pad_spans


def _encode_padded_st_header_v2(hdr_dict: dict[str, Any]) -> bytes:
    raw = _canonical_json_ascii(hdr_dict).encode("utf-8")
    pad = (ALIGN_V2 - ((8 + len(raw)) % ALIGN_V2)) % ALIGN_V2
    return raw + b" " * pad


def _build_st_shard_layout_v2(
    items: list[tuple[str, str, str, str, list[int], int]],
    *,
    snapshot: str,
) -> dict[str, Any]:
    """3-bucket deterministic 256 B / 16 KiB aligned FITQ 2.0 shard layout."""
    b1 = sorted((it for it in items if it[5] % ALIGN_V2 == 0), key=lambda it: it[2])
    b2 = sorted((it for it in items if it[5] % ALIGN_V2 != 0 and _needs_align_256(it[2], it[5])), key=lambda it: it[2])
    b3 = sorted((it for it in items if it[5] % ALIGN_V2 != 0 and not _needs_align_256(it[2], it[5])), key=lambda it: it[2])

    st_hdr_base: dict[str, Any] = {
        "__metadata__": {
            "format": QUANT_METHOD,
            "manifest": MANIFEST_NAME,
            "tile_order": TILE_ORDER_V2,
            "version": str(snapshot),
        }
    }
    ordered_parts: list[tuple[str, str, int, int]] = []
    rel_offsets: dict[tuple[str, str], int] = {}
    pos = 0
    pad_idx = 0
    payload_bytes = 0
    for bucket, req_align in ((b1, True), (b2, True), (b3, False)):
        for ln, pn, st_name, st_dt, st_sh, nb in bucket:
            if req_align and (pos % ALIGN_V2) != 0:
                pad_n = ALIGN_V2 - (pos % ALIGN_V2)
                pname = f"{PAD_TENSOR_PREFIX}{pad_idx}"
                pad_idx += 1
                st_hdr_base[pname] = {"dtype": "U8", "shape": [pad_n], "data_offsets": [pos, pos + pad_n]}
                pos += pad_n
            st_hdr_base[st_name] = {"dtype": st_dt, "shape": list(st_sh), "data_offsets": [pos, pos + nb]}
            rel_offsets[(ln, pn)] = pos
            ordered_parts.append((ln, pn, pos, nb))
            pos += nb
            payload_bytes += nb

    data_end = pos
    hdr0 = _encode_padded_st_header_v2(st_hdr_base)
    tot0 = 8 + len(hdr0) + data_end
    final_hdr_bytes: bytes | None = None
    spad_final = 0
    if tot0 % SHARD_ALIGN_V2 == 0:
        final_hdr_bytes = hdr0
    else:
        for extra_pages in (0, 1, 2):
            spad = ((SHARD_ALIGN_V2 - (tot0 % SHARD_ALIGN_V2)) % SHARD_ALIGN_V2) + extra_pages * SHARD_ALIGN_V2
            if spad == 0:
                spad = SHARD_ALIGN_V2
            for _ in range(8):
                cand = dict(st_hdr_base)
                cand[SHARD_PAD_TENSOR] = {"dtype": "U8", "shape": [spad], "data_offsets": [data_end, data_end + spad]}
                hb = _encode_padded_st_header_v2(cand)
                if (8 + len(hb) + data_end + spad) % SHARD_ALIGN_V2 == 0:
                    final_hdr_bytes = hb
                    spad_final = spad
                    break
                need = (SHARD_ALIGN_V2 - ((8 + len(hb) + data_end) % SHARD_ALIGN_V2)) % SHARD_ALIGN_V2
                spad_next = (need + extra_pages * SHARD_ALIGN_V2) or SHARD_ALIGN_V2
                if spad_next == spad:
                    break
                spad = spad_next
            if final_hdr_bytes is not None:
                break
    if final_hdr_bytes is None:
        raise RuntimeError(f"failed to converge 16 KiB shard alignment for data_end={data_end}")
    doff = 8 + len(final_hdr_bytes)
    total_bytes = doff + data_end + spad_final
    return {
        "header_prefix": struct.pack("<Q", len(final_hdr_bytes)) + final_hdr_bytes,
        "data_offset": doff,
        "total_bytes": total_bytes,
        "spad": spad_final,
        "ordered_parts": ordered_parts,
        "part_abs_offsets": {k: doff + v for k, v in rel_offsets.items()},
        "payload_bytes": payload_bytes,
    }


def _build_st_index_v2(weight_map: dict[str, str], total_size: int, snapshot: str) -> bytes:
    doc = {
        "metadata": {
            "format": QUANT_METHOD,
            "tile_order": TILE_ORDER_V2,
            "total_size": int(total_size),
            "version": str(snapshot),
        },
        "weight_map": {k: weight_map[k] for k in sorted(weight_map)},
    }
    return (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


def verify_fitq_v2_folder(manifest_path: Path, *, verify_payload: bool = True) -> dict[str, Any]:
    """Verify FITQ 2.0 manifest, signature, weights_sha256, 256B/16KiB shard layout, index, and payloads."""
    folder = manifest_path.parent
    raw = manifest_path.read_bytes()
    hdr = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_dup_keys, parse_constant=_reject_const)
    if type(hdr) is not dict or _canonical_json_ascii(hdr).encode("ascii") != raw:
        raise ValueError(f"{manifest_path}: manifest is not canonical ASCII JSON")
    if set(hdr) != {"format", "meta", "tensors", "tile_order", "version"}:
        raise ValueError(f"{manifest_path}: invalid top-level keys {sorted(hdr)}")
    if hdr["format"] != "FITQ" or hdr["version"] != 2 or hdr["tile_order"] != TILE_ORDER_V2:
        raise ValueError(f"{manifest_path}: invalid FITQ 2.0 format/version/tile_order")

    meta = hdr["meta"]
    tensors = hdr["tensors"]
    if meta.get("snapshot") not in VALID_SNAPSHOTS_V2:
        raise ValueError(f"{manifest_path}: unsupported snapshot {meta.get('snapshot')!r}")
    if "sizes" in meta or "stats" in meta:
        raise ValueError(f"{manifest_path}: forbidden meta.sizes/meta.stats key")
    tsha = meta["tensor_sha256"]
    if set(tsha) != set(tensors):
        raise ValueError(f"{manifest_path}: meta.tensor_sha256 keys != tensors keys")

    # Verify signature
    top = _obj_spans_b(raw, 0)
    msp = _obj_spans_b(raw, top["meta"][0])
    a, b = msp["signature"]
    stored_sig = raw[a + 1 : b - 1].decode("ascii")
    if not _HEX64_RE.fullmatch(stored_sig):
        raise ValueError(f"{manifest_path}: malformed meta.signature")
    want_sig = hashlib.sha256(raw[: a + 1] + b"0" * 64 + raw[b - 1 :]).hexdigest()
    if stored_sig != want_sig:
        raise ValueError(f"{manifest_path}: meta.signature mismatch ({stored_sig[:16]} != {want_sig[:16]})")

    # Verify float-free layout-invariant weights_sha256
    want_w = logical_weights_sha256_v2(tsha, tensors)
    if meta["weights_sha256"] != want_w:
        raise ValueError(f"{manifest_path}: meta.weights_sha256 mismatch")

    shards = meta["shards"]
    shard_headers: list[dict[str, Any]] = []
    shard_pad_spans: list[list[tuple[int, int, str]]] = []
    for si, sm in enumerate(shards):
        sp = folder / sm["file"]
        sz, doff, st_hdr, pad_spans = _read_st_header_v2(sp)
        if sz != sm["bytes"] or doff != sm["data_offset"]:
            raise ValueError(f"{sp}: shard bytes/data_offset mismatch vs meta.shards[{si}]")
        shard_headers.append(st_hdr)
        shard_pad_spans.append(pad_spans)

    per_shard_keys: list[set[str]] = [set() for _ in range(len(shards))]
    expected_wm: dict[str, str] = {}
    part_locs: dict[str, dict[str, tuple[int, int, int, str, list[int]]]] = {}
    total_payload = 0
    for tn in sorted(tensors):
        rec = tensors[tn]
        if rec.get("code") in LEGACY_V1_CODES:
            raise ValueError(f"{manifest_path}: illegal FITQ 1.0 code {rec['code']!r} in v2 manifest")
        si = int(rec["shard"])
        st_hdr = shard_headers[si]
        doff = int(shards[si]["data_offset"])
        fname = str(shards[si]["file"])
        locs: dict[str, tuple[int, int, int, str, list[int]]] = {}
        for pn, st_name in sorted(rec["parts"].items()):
            if st_name not in st_hdr or _is_pad_v2(st_name):
                raise ValueError(f"{manifest_path}: missing {st_name!r} in {fname!r}")
            ent = st_hdr[st_name]
            s0, s1 = ent["data_offsets"]
            nb = s1 - s0
            locs[pn] = (si, doff + s0, nb, ent["dtype"], list(ent["shape"]))
            per_shard_keys[si].add(st_name)
            expected_wm[st_name] = fname
            total_payload += nb
        part_locs[tn] = locs

    for si, (sm, st_hdr) in enumerate(zip(shards, shard_headers)):
        actual = {k for k in st_hdr if k != "__metadata__" and not _is_pad_v2(k)}
        if actual != per_shard_keys[si]:
            raise ValueError(f"{manifest_path}: shard {sm['file']!r} has unlisted keys {sorted(actual - per_shard_keys[si])[:3]}")

    idx_path = folder / _index_name_v2(shards)
    if not idx_path.is_file():
        raise ValueError(f"{folder}: missing {idx_path.name}")
    idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
    if idx_doc.get("weight_map") != expected_wm:
        raise ValueError(f"{idx_path}: weight_map mismatch vs {MANIFEST_NAME}")
    if "total_size" in (idx_doc.get("metadata") or {}) and int(idx_doc["metadata"]["total_size"]) != total_payload:
        raise ValueError(f"{idx_path}: metadata.total_size mismatch")

    if verify_payload:
        by_shard: list[list[str]] = [[] for _ in range(len(shards))]
        for tn in sorted(tensors):
            by_shard[int(tensors[tn]["shard"])].append(tn)
        for si, sm in enumerate(shards):
            sp = folder / sm["file"]
            sh = hashlib.sha256()
            pad_spans = sorted(shard_pad_spans[si])
            pidx = 0
            pos = 0
            with sp.open("rb") as f:
                while True:
                    buf = f.read(COPY_CHUNK)
                    if not buf:
                        break
                    sh.update(buf)
                    end = pos + len(buf)
                    while pidx < len(pad_spans) and pad_spans[pidx][1] <= pos:
                        pidx += 1
                    j = pidx
                    while j < len(pad_spans) and pad_spans[j][0] < end:
                        ps, pe, pn = pad_spans[j]
                        if not _is_all_zero(buf[max(ps, pos) - pos : min(pe, end) - pos]):
                            raise ValueError(f"{sp}: non-zero padding in {pn!r}")
                        j += 1
                    pos = end
                if sh.hexdigest() != sm["sha256"]:
                    raise ValueError(f"{sp}: shard SHA-256 mismatch")
                for tn in by_shard[si]:
                    th = hashlib.sha256()
                    for pn in sorted(part_locs[tn]):
                        _, abs_off, nb, _, _ = part_locs[tn][pn]
                        f.seek(abs_off)
                        rem = nb
                        while rem > 0:
                            ch = f.read(min(COPY_CHUNK, rem))
                            if not ch:
                                raise ValueError(f"{sp}: unexpected EOF verifying {tn}.{pn}")
                            th.update(ch)
                            rem -= len(ch)
                    if th.hexdigest() != tsha[tn]:
                        raise ValueError(f"{sp}: tensor {tn!r} SHA-256 mismatch")

    return {
        "folder": folder,
        "manifest": hdr,
        "meta": meta,
        "tensors": tensors,
        "shards": shards,
        "part_locs": part_locs,
        "total_payload": total_payload,
    }


def _stage_untouched_shard_v2(src: Path, tmp_dst: Path, link_mode: str, expected_sha256: str) -> str:
    if tmp_dst.exists() or tmp_dst.is_symlink():
        tmp_dst.unlink()
    if link_mode == "symlink":
        os.symlink(str(src.resolve()), str(tmp_dst))
        return "symlink"
    if link_mode == "hardlink":
        os.link(str(src.resolve()), str(tmp_dst))
        return "hardlink"
    if link_mode == "auto":
        attempts = ("hardlink", "symlink") if os.name == "nt" else ("symlink", "hardlink")
        for m in attempts:
            try:
                if m == "hardlink":
                    os.link(str(src.resolve()), str(tmp_dst))
                else:
                    os.symlink(str(src.resolve()), str(tmp_dst))
                return m
            except OSError:
                if tmp_dst.exists() or tmp_dst.is_symlink():
                    tmp_dst.unlink(missing_ok=True)
        link_mode = "copy"

    h = hashlib.sha256()
    with src.open("rb") as fin, tmp_dst.open("wb") as fout:
        while True:
            buf = fin.read(COPY_CHUNK)
            if not buf:
                break
            fout.write(buf)
            h.update(buf)
        fout.flush()
        os.fsync(fout.fileno())
    if h.hexdigest() != expected_sha256:
        raise ValueError(f"source shard corrupted while copying {src.name}")
    return "copy"


def _repack_shard_v2(
    src_shard: Path,
    tmp_dst: Path,
    kept_names: list[str],
    src_tensors: dict[str, dict[str, Any]],
    part_locs: dict[str, dict[str, tuple[int, int, int, str, list[int]]]],
    src_tsha: dict[str, str],
    *,
    snapshot: str,
    group: str | None,
) -> dict[str, Any]:
    items: list[tuple[str, str, str, str, list[int], int]] = []
    for tn in sorted(kept_names):
        rec = src_tensors[tn]
        for pn in sorted(rec["parts"]):
            st_name = rec["parts"][pn]
            _, _, nb, st_dt, st_sh = part_locs[tn][pn]
            items.append((tn, pn, st_name, st_dt, st_sh, nb))
    lay = _build_st_shard_layout_v2(items, snapshot=snapshot)
    sh = hashlib.sha256()
    with src_shard.open("rb") as fin, tmp_dst.open("wb") as fout:
        fout.write(lay["header_prefix"])
        sh.update(lay["header_prefix"])
        cur_rel = 0
        for ln, pn, rel_off, nb in lay["ordered_parts"]:
            if rel_off > cur_rel:
                rem_z = rel_off - cur_rel
                while rem_z > 0:
                    zb = _ZERO_1M[: min(rem_z, len(_ZERO_1M))]
                    fout.write(zb)
                    sh.update(zb)
                    rem_z -= len(zb)
                cur_rel = rel_off
            _, src_abs, src_nb, _, _ = part_locs[ln][pn]
            assert src_nb == nb
            fin.seek(src_abs)
            rem = nb
            while rem > 0:
                buf = fin.read(min(COPY_CHUNK, rem))
                if not buf:
                    raise IOError(f"unexpected EOF reading {ln}.{pn} from {src_shard}")
                fout.write(buf)
                sh.update(buf)
                rem -= len(buf)
            cur_rel += nb
        if lay["spad"] > 0:
            rem_z = lay["spad"]
            while rem_z > 0:
                zb = _ZERO_1M[: min(rem_z, len(_ZERO_1M))]
                fout.write(zb)
                sh.update(zb)
                rem_z -= len(zb)
        fout.flush()
        os.fsync(fout.fileno())

    # Verify per-tensor SHA-256 of repacked shard against source manifest
    with tmp_dst.open("rb") as fchk:
        for tn in sorted(kept_names):
            th = hashlib.sha256()
            for pn in sorted(src_tensors[tn]["parts"]):
                abs_off = lay["part_abs_offsets"][(tn, pn)]
                _, _, nb, _, _ = part_locs[tn][pn]
                fchk.seek(abs_off)
                rem = nb
                while rem > 0:
                    buf = fchk.read(min(COPY_CHUNK, rem))
                    if not buf:
                        raise IOError(f"unexpected EOF verifying repacked {tn}.{pn}")
                    th.update(buf)
                    rem -= len(buf)
            if th.hexdigest() != src_tsha[tn]:
                raise ValueError(f"source payload corrupted for {tn!r} during v2 repack")

    sm: dict[str, Any] = {
        "file": "",  # populated by caller with final renumbered shard filename
        "bytes": int(lay["total_bytes"]),
        "data_offset": int(lay["data_offset"]),
        "sha256": sh.hexdigest(),
    }
    if group is not None:
        sm["group"] = group
    return sm


def strip_fitq_v2_vision(
    src_manifest: Path,
    dst_dir: Path,
    verify: bool = True,
    *,
    copy_companions: bool = False,
    link_mode: str = "copy",
) -> dict:
    """Losslessly strip vision tensors from a FITQ 2.0 sharded safetensors checkpoint."""
    src_dir = src_manifest.parent.resolve()
    dst_dir = dst_dir.resolve()
    if src_dir == dst_dir:
        raise ValueError("input and output directories must differ (refusing unsafe in-place overwrite)")

    info = verify_fitq_v2_folder(src_manifest, verify_payload=False)
    src_meta = info["meta"]
    src_tensors = info["tensors"]
    src_tsha = src_meta["tensor_sha256"]
    src_shards = info["shards"]
    src_locs = info["part_locs"]
    src_source_files = src_meta.get("source_files") or {}
    snapshot = str(src_meta["snapshot"])

    if copy_companions:
        _validate_source_files_in_dir(src_dir, src_source_files, "source")

    drop_names, kept_names = _select_vision_drops(src_tensors, str(src_manifest))
    dropped_bytes = sum(src_locs[k][pn][2] for k in drop_names for pn in src_locs[k])
    src_total_bytes = sum(int(sm["bytes"]) for sm in src_shards)

    # Group tensors by source shard
    by_shard: list[list[str]] = [[] for _ in range(len(src_shards))]
    for tn in sorted(src_tensors):
        by_shard[int(src_tensors[tn]["shard"])].append(tn)

    shard_plan: list[dict[str, Any]] = []
    for si, sm in enumerate(src_shards):
        all_t = by_shard[si]
        kept_t = [tn for tn in all_t if tn not in drop_names]
        if not kept_t:
            continue
        shard_plan.append({
            "src_sm": sm,
            "src_path": src_dir / sm["file"],
            "kept_tensors": kept_t,
            "whole_shard": len(kept_t) == len(all_t),
        })
    if not shard_plan:
        raise ValueError(f"{src_manifest}: stripping vision would leave zero tensors")

    n_out = len(shard_plan)
    run_id = f"{os.getpid()}.{uuid.uuid4().hex[:12]}"
    with _output_dir_lock(dst_dir, run_id):
        # Record shard filenames owned by an existing FITQ manifest (if any) BEFORE overwriting it,
        # so stale cleanup never touches unrelated *.safetensors files (e.g. LoRA adapters) in dst_dir.
        prior_manifest_shards: set[str] = set()
        prior_man_path = dst_dir / MANIFEST_NAME
        if prior_man_path.is_file():
            try:
                prev_doc = json.loads(prior_man_path.read_text(encoding="utf-8"))
                prev_meta = prev_doc.get("meta") if isinstance(prev_doc, dict) else None
                prev_shards = prev_meta.get("shards") if isinstance(prev_meta, dict) else None
                if isinstance(prev_shards, list):
                    for psm in prev_shards:
                        if isinstance(psm, dict) and isinstance(psm.get("file"), str):
                            pf = psm["file"]
                            if pf and "/" not in pf and "\\" not in pf and pf not in (".", ".."):
                                prior_manifest_shards.add(pf)
            except Exception:
                prior_manifest_shards = set()

        staged_pairs: list[tuple[Path, Path]] = []
        created_tmps: list[Path] = []
        out_shards_meta: list[dict[str, Any]] = []
        new_tensors: dict[str, dict[str, Any]] = {}
        new_tsha: dict[str, str] = {}
        weight_map: dict[str, str] = {}
        total_payload = 0
        dropped_whole_shards = len(src_shards) - n_out

        try:
            for out_si, op in enumerate(shard_plan):
                out_fname = (
                    SAFETENSORS_SINGLE_NAME
                    if n_out == 1
                    else f"model-{out_si + 1:05d}-of-{n_out:05d}{SAFETENSORS_EXT}"
                )
                target_shard = dst_dir / out_fname
                tmp_shard = dst_dir / f"{out_fname}.strip_tmp.{run_id}"
                created_tmps.append(tmp_shard)
                src_sm = op["src_sm"]

                if op["whole_shard"]:
                    _stage_untouched_shard_v2(op["src_path"], tmp_shard, link_mode, str(src_sm["sha256"]))
                    sm_out: dict[str, Any] = {
                        "file": out_fname,
                        "bytes": int(src_sm["bytes"]),
                        "data_offset": int(src_sm["data_offset"]),
                        "sha256": str(src_sm["sha256"]),
                    }
                    if "group" in src_sm:
                        sm_out["group"] = src_sm["group"]
                else:
                    sm_out = _repack_shard_v2(
                        op["src_path"],
                        tmp_shard,
                        op["kept_tensors"],
                        src_tensors,
                        src_locs,
                        src_tsha,
                        snapshot=snapshot,
                        group=src_sm.get("group"),
                    )
                    sm_out["file"] = out_fname

                out_shards_meta.append(sm_out)
                staged_pairs.append((tmp_shard, target_shard))

                for tn in op["kept_tensors"]:
                    rec = dict(src_tensors[tn])
                    rec["parts"] = dict(rec["parts"])
                    rec["shard"] = out_si
                    new_tensors[tn] = rec
                    new_tsha[tn] = str(src_tsha[tn])
                    for pn, st_name in rec["parts"].items():
                        weight_map[st_name] = out_fname
                        total_payload += int(src_locs[tn][pn][2])

            idx_name = _index_name_v2(out_shards_meta)
            idx_bytes = _build_st_index_v2(weight_map, total_payload, snapshot)
            tmp_idx = dst_dir / f"{idx_name}.strip_tmp.{run_id}"
            created_tmps.append(tmp_idx)
            tmp_idx.write_bytes(idx_bytes)
            staged_pairs.append((tmp_idx, dst_dir / idx_name))

            new_wsha = logical_weights_sha256_v2(new_tsha, new_tensors)
            out_meta = dict(src_meta)
            out_source_files = dict(src_source_files)
            extra_skip_names: set[str] = set()

            if copy_companions and (src_dir / "config.json").is_file():
                cfg_raw = (src_dir / "config.json").read_text(encoding="utf-8")
                cfg_doc = json.loads(cfg_raw)
                if isinstance(cfg_doc, dict) and isinstance(cfg_doc.get("quantization_config"), dict):
                    qc = dict(cfg_doc["quantization_config"])
                    if qc.get("quant_method") == QUANT_METHOD or "weights_sha256" in qc:
                        qc["weights_sha256"] = new_wsha
                        cfg_doc["quantization_config"] = qc
                        cfg_bytes = (json.dumps(cfg_doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
                        tmp_cfg = dst_dir / f"config.json.strip_tmp.{run_id}"
                        created_tmps.append(tmp_cfg)
                        tmp_cfg.write_bytes(cfg_bytes)
                        staged_pairs.append((tmp_cfg, dst_dir / "config.json"))
                        extra_skip_names.add("config.json")
                        if "config.json" in out_source_files:
                            out_source_files["config.json"] = hashlib.sha256(cfg_bytes).hexdigest()
                            out_meta["source_files"] = out_source_files

            man_bytes, man_doc = _sign_manifest_v2(new_tensors, new_tsha, out_shards_meta, out_meta)
            tmp_man = dst_dir / f"{MANIFEST_NAME}.strip_tmp.{run_id}"
            created_tmps.append(tmp_man)
            tmp_man.write_bytes(man_bytes)
            staged_pairs.append((tmp_man, dst_dir / MANIFEST_NAME))

            if copy_companions:
                skip_names = ({MANIFEST_NAME, _index_name_v2(src_shards)} | {sm["file"] for sm in src_shards}) | extra_skip_names
                staged_pairs.extend(_stage_companions(src_dir, skip_names, dst_dir, out_source_files, run_id))
        except Exception:
            for tp in created_tmps:
                tp.unlink(missing_ok=True)
            for tp, _ in staged_pairs:
                tp.unlink(missing_ok=True)
            raise

        _commit_staged_transaction(
            staged_pairs,
            dst_dir,
            out_source_files if copy_companions else None,
            run_id,
        )

        if verify:
            verify_fitq_v2_folder(dst_dir / MANIFEST_NAME, verify_payload=True)

        # Clean ONLY stale shard files that belonged to the prior FITQ manifest (after verify succeeds).
        new_shard_names = {sm["file"] for sm in out_shards_meta}
        for stale_name in sorted(prior_manifest_shards - new_shard_names):
            stale = dst_dir / stale_name
            if stale.parent == dst_dir and stale.is_file() and not stale.is_symlink():
                stale.unlink(missing_ok=True)

        dst_total_bytes = sum(int(sm["bytes"]) for sm in out_shards_meta)

    return {
        "version": 2,
        "src_bytes": src_total_bytes,
        "dst_bytes": dst_total_bytes,
        "saved_bytes": src_total_bytes - dst_total_bytes,
        "dropped_tensors": len(drop_names),
        "dropped_payload_bytes": dropped_bytes,
        "dropped_whole_shards": dropped_whole_shards,
        "kept_tensors": len(kept_names),
        "kept_shards": n_out,
        "weights_sha256": man_doc["meta"]["weights_sha256"],
        "signature": man_doc["meta"]["signature"],
        "source_files": out_source_files,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Losslessly strip vision encoder tensors (role=='vision') from a FITQ 1.0 (.fitq) or FITQ 2.0 checkpoint."
    )
    ap.add_argument("input", type=Path, help="Input .fitq file, fitq_manifest.json, or FITQ 1.0/2.0 model directory")
    ap.add_argument("output", type=Path, help="Output .fitq file (v1) or output FITQ directory (v1/v2)")
    ap.add_argument(
        "--copy-companions",
        action="store_true",
        help="When input/output are directories, atomically sync model companion config/tokenizer/MTP files to output directory",
    )
    ap.add_argument(
        "--link-mode",
        choices=("copy", "auto", "symlink", "hardlink"),
        default="copy",
        help="FITQ 2.0 placement mode for untouched non-vision shards (default: copy; use auto/hardlink/symlink for zero-copy)",
    )
    ap.add_argument("--no-verify", action="store_true", help="Skip post-write FITQ integrity self-verification")
    args = ap.parse_args(argv)

    src = args.input
    dst = args.output
    try:
        ver, src_entry = detect_fitq_version(src)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if ver == 2:
        if dst.suffix.lower() in (".fitq", ".safetensors", ".json"):
            print(f"error: FITQ 2.0 output must be a directory path (got {dst})", file=sys.stderr)
            return 2
        if src_entry.parent.resolve() == dst.resolve():
            print("error: input and output directories must differ (refusing unsafe in-place overwrite)", file=sys.stderr)
            return 2
        res = strip_fitq_v2_vision(
            src_entry,
            dst,
            verify=not args.no_verify,
            copy_companions=bool(args.copy_companions),
            link_mode=str(args.link_mode),
        )
        print(
            f"OK [FITQ 2.0]: {src_entry.parent.name} -> {dst} | "
            f"dropped {res['dropped_tensors']} vision tensors "
            f"({res['saved_bytes'] / (1024**3):.3f} GiB saved: "
            f"{res['src_bytes'] / (1024**3):.3f} -> {res['dst_bytes'] / (1024**3):.3f} GiB, "
            f"shards={res['kept_shards']}) | kept {res['kept_tensors']} tensors | sig={res['signature'][:16]}..."
        )
        return 0

    # FITQ 1.0 path
    src_fitq = src_entry
    if src.is_dir():
        dst_fitq = dst / src_fitq.name
    else:
        dst_fitq = dst if dst.suffix == ".fitq" else (dst / src_fitq.name)

    if src_fitq.resolve() == dst_fitq.resolve():
        print("error: input and output paths must differ (refusing unsafe in-place overwrite)", file=sys.stderr)
        return 2

    res = strip_fitq_vision(
        src_fitq,
        dst_fitq,
        verify=not args.no_verify,
        copy_companions_from=(src if (args.copy_companions and src.is_dir()) else None),
    )
    print(
        f"OK [FITQ 1.0]: {src_fitq.name} -> {dst_fitq} | "
        f"dropped {res['dropped_tensors']} vision tensors "
        f"({res['saved_bytes'] / (1024**3):.3f} GiB saved: "
        f"{res['src_bytes'] / (1024**3):.3f} -> {res['dst_bytes'] / (1024**3):.3f} GiB) | "
        f"kept {res['kept_tensors']} tensors | sig={res['signature'][:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
