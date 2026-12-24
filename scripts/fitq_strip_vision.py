#!/usr/bin/env python3
"""Losslessly strip role=="vision" tensors from a FITQ 1.0 container (.fitq).

Saves ~1.56 GiB on NemoChonk-Nano-95B (and ~1.6 GiB on NemoChonk-Flash-422B) for
text-only deployments without re-quantizing or modifying any LLM weight byte.

Preserves strict FITQ 1.0 container invariants (FORMAT.md §3.1-§3.3, §4.2.1):
  - Sorted (tensor_name, part_name) payload order
  - 64-byte alignment between parts (zero-filled gaps), zero trailing bytes
  - Exact recomputation of meta.tensor_sha256, meta.weights_sha256, and meta.signature
  - Built-in self-verification of container integrity after writing

Usage:
  python scripts/fitq_strip_vision.py INPUT_MODEL.fitq OUTPUT_MODEL.fitq
  python scripts/fitq_strip_vision.py INPUT_DIR OUTPUT_DIR --copy-companions
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import struct
import sys
import uuid
from pathlib import Path

ALIGN = 64
COPY_CHUNK = 16 * 1024 * 1024  # 16 MiB streaming copy

# Inference-relevant companion files: tracked entries (meta.source_files) are updated atomically with the .fitq;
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(COPY_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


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

    # Verify weights_sha256 over canonical serialized JSON strings
    tsha_json = json.dumps(tsha, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
    tensors_json = json.dumps(tensors, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
    want_w = hashlib.sha256(
        ('{"tensor_sha256":' + tsha_json + ',"tensors":' + tensors_json + "}").encode("utf-8")
    ).hexdigest()
    if meta["weights_sha256"] != want_w:
        raise ValueError(f"weights_sha256 mismatch: header={meta['weights_sha256']} computed={want_w}")

    # Verify signature over header text with meta.signature replaced by 64 zeros
    sig = meta["signature"]
    sig_needle = f'"signature":"{sig}"'
    if hdr_str.count(sig_needle) != 1:
        raise ValueError("meta.signature span lookup failed")
    zeroed = hdr_str.replace(sig_needle, '"signature":"' + ("0" * 64) + '"', 1)
    want_sig = hashlib.sha256(zeroed.encode("utf-8")).hexdigest()
    if sig != want_sig:
        raise ValueError(f"signature mismatch: header={sig} computed={want_sig}")

    # Verify strict §3.3 sorted part layout, zero-filled alignment gaps, zero trailing bytes, and actual tensor SHA-256.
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
                        if any(gap):
                            raise ValueError(f"non-zero alignment gap before tensors[{tname!r}].parts[{pname!r}]")
                    f.seek(payload_off + off)
                    rem = nb
                    while rem > 0:
                        chunk = f.read(min(COPY_CHUNK, rem))
                        if not chunk:
                            raise ValueError(f"unexpected EOF verifying tensors[{tname!r}].parts[{pname!r}]")
                        th.update(chunk)
                        rem -= len(chunk)
                end = off + nb
                n_parts += 1
            if verify_payload:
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
    src_fitq_name: str,
    dst_dir: Path,
    source_files: dict,
    run_id: str,
) -> list[tuple[Path, Path]]:
    """Stage allowlisted model companions into per-run `.strip_tmp.<run_id>` files without touching existing targets.

    - Manifest-governed files (`meta.source_files`) are strictly verified and staged whenever missing or stale.
    - Untracked inference-relevant companions (`tokenizer.json`, `tekken.json`, `config.json`, `*mtp*.gguf`, etc.)
      are staged if absent, skipped if byte-identical, and rejected BEFORE modifying dst_dir if an existing file has
      a different SHA-256 (preventing silent version mixing without clobbering user files).
    - Untracked doc/license companions (`README.md`, `LICENSE*`) are copied only when absent.
    - Unrelated files (e.g. `notes.txt`) are never touched or overwritten.
    """
    _validate_source_files_in_dir(src_dir, source_files, "source")

    manifest_entries: dict[Path, dict] = {}
    if isinstance(source_files, dict):
        for rel_name, meta_ent in source_files.items():
            if isinstance(meta_ent, dict):
                manifest_entries[_safe_rel_path(rel_name)] = meta_ent

    plan: list[tuple[Path, Path, dict | None]] = []  # (src_ent, target, manifest_meta_or_None)
    for rp in sorted(manifest_entries.keys()):
        plan.append((src_dir / rp, dst_dir / rp, manifest_entries[rp]))
    for ent in sorted(src_dir.iterdir()):
        if ent.name == src_fitq_name or not ent.is_file():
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

    # Reverse check: reject stale inference-relevant companions present ONLY in dst_dir (e.g. old tekken.json
    # remaining beside a new tokenizer.json model) before touching any file, while preserving unrelated user files.
    if dst_dir.is_dir():
        for dst_ent in sorted(dst_dir.iterdir()):
            if not dst_ent.is_file() or dst_ent.name == src_fitq_name:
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

    # Single-file fast path: direct atomic os.replace() never moves or risks the existing target on failure.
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
            if target.exists():
                bak_p = target.with_name(f"{target.name}.strip_bak.{run_id}")
                os.replace(target, bak_p)
            swapped.append((target, bak_p))
            os.replace(tmp_p, target)
        if source_files is not None:
            _validate_source_files_in_dir(dst_dir, source_files, "output")
    except Exception as orig_exc:
        unrestored: list[str] = []
        for target, bak_p in reversed(swapped):
            if bak_p is not None and bak_p.exists():
                try:
                    os.replace(bak_p, target)
                except OSError as rb_err:
                    # CRITICAL: preserve un-restored backup file on disk so the user never loses the original model.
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


def strip_fitq_vision(
    src_path: Path,
    dst_path: Path,
    verify: bool = True,
    *,
    copy_companions_from: Path | None = None,
) -> dict:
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

    # Identify kept vs removed tensors (also drop any signs record referenced ONLY by removed vision tensors).
    vision_names = {k for k, rec in src_tensors.items() if rec.get("role") == "vision"}
    if not vision_names:
        raise ValueError(f"{src_path}: no role=='vision' tensors found (already text-only)")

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

    # Plan new 64-byte aligned offsets in strict sorted (tensor_name, part_name) order (§3.3).
    new_tensors: dict = {}
    new_tsha: dict = {}
    copy_plan: list[tuple[str, list[tuple[int, int, int]]]] = []  # (tname, [(src_abs_off, dst_rel_off, nbytes)])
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

    # Build updated header with exact §4.2.1 integrity hashes.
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

    # Serialize mutations to dst_path.parent with an exclusive lockfile + per-run unique temp/backup filenames.
    run_id = f"{os.getpid()}.{uuid.uuid4().hex[:12]}"
    with _output_dir_lock(dst_path.parent, run_id):
        # Phase 1: Stage stripped .fitq AND all allowlisted companions into `.strip_tmp.<run_id>` files and verify
        # EVERY artifact BEFORE touching ANY existing file in dst_path.parent!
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
                    _stage_companions(copy_companions_from, src_path.name, dst_path.parent, src_source_files, run_id)
                )
        except Exception:
            tmp_path.unlink(missing_ok=True)
            for tp, _ in staged_pairs:
                tp.unlink(missing_ok=True)
            raise

        # Phase 2: Transactional atomic commit with backup-preserving rollback on any mid-swap error.
        _commit_staged_transaction(
            staged_pairs,
            dst_path.parent,
            src_source_files if copy_companions_from is not None else None,
            run_id,
        )

        dst_size = dst_path.stat().st_size

    return {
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


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Losslessly strip vision encoder tensors (role=='vision') from a FITQ 1.0 .fitq file."
    )
    ap.add_argument("input", type=Path, help="Input .fitq file or FITQ model directory")
    ap.add_argument("output", type=Path, help="Output .fitq file or output FITQ directory")
    ap.add_argument(
        "--copy-companions",
        action="store_true",
        help="When input/output are directories, atomically sync model companion config/tokenizer/MTP files to output directory",
    )
    ap.add_argument("--no-verify", action="store_true", help="Skip post-write FITQ 1.0 integrity self-verification")
    args = ap.parse_args()

    src = args.input
    dst = args.output
    if src.is_dir():
        fitqs = sorted(src.glob("*.fitq"))
        if len(fitqs) != 1:
            print(f"error: expected exactly 1 .fitq file in {src}, found {len(fitqs)}", file=sys.stderr)
            return 2
        src_fitq = fitqs[0]
        dst_dir = dst
        dst_fitq = dst_dir / src_fitq.name
    else:
        src_fitq = src
        dst_dir = dst.parent if dst.suffix == ".fitq" else dst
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
        f"OK: {src_fitq.name} -> {dst_fitq} | "
        f"dropped {res['dropped_tensors']} vision tensors "
        f"({res['saved_bytes'] / (1024**3):.3f} GiB saved: "
        f"{res['src_bytes'] / (1024**3):.3f} -> {res['dst_bytes'] / (1024**3):.3f} GiB) | "
        f"kept {res['kept_tensors']} tensors | sig={res['signature'][:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
