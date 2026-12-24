#!/usr/bin/env python3
"""PTX/SASS Zero-Spill & Register Ceiling Audit Gate for VoltaXceed / CUDAXceed.

Parses `nvcc -Xptxas=-v` compiler build logs, demangles CUDA kernel symbols
(via `c++filt` when available), and enforces zero local-memory spill
(`lmem == 0`, `stack_frame == 0`, `spill_stores == 0`, `spill_loads == 0`) and
register ceiling (`regs <= 128` by default) unless explicitly allowlisted with
a bounded baseline entry in `scripts/ptxas_spill_allowlist.json`.

Usage:
  python3 scripts/audit_ptxas_spills.py build.log --allowlist scripts/ptxas_spill_allowlist.json --summary
  python3 scripts/audit_ptxas_spills.py build.log --dump-allowlist scripts/ptxas_spill_allowlist.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


RE_COMPILING = re.compile(
    r"ptxas\s+info\s*:\s*Compiling\s+entry\s+function\s+'([^']+)'\s+for\s+'([^']+)'"
)
RE_FUNC_PROPS = re.compile(
    r"ptxas\s+info\s*:\s*Function\s+properties\s+for\s+(\S+)"
)
RE_SPILL_LINE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads"
)
RE_USED_REGS = re.compile(
    r"ptxas\s+info\s*:\s*Used\s+(\d+)\s+registers(.*)$"
)
RE_LMEM = re.compile(r"(\d+)\s+bytes\s+lmem")
RE_SMEM = re.compile(r"(\d+)\s+bytes\s+smem")
RE_BARRIERS = re.compile(r"used\s+(\d+)\s+barriers?")
RE_ANON_NS_PREFIX = re.compile(r"(\d+)(?=_GLOBAL__N__)")
RE_ANON_NS_BODY = re.compile(r"^_GLOBAL__N__[0-9a-fA-F]+_(\d+_[A-Za-z0-9_]+)_[0-9a-fA-F]+$")


def normalize_mangled(mangled: str) -> str:
    """Strip build-path-dependent nvcc anonymous-namespace hex hashes from mangled symbols.

    Example:
      _ZN2vx3gpu47_GLOBAL__N__9fda9eeb_14_tpep_pf_ops_cu_5640029421fooEv
        -> _ZN2vx3gpu_GLOBAL__N__14_tpep_pf_ops_cu21fooEv
    """
    out: List[str] = []
    pos = 0
    n = len(mangled)
    while pos < n:
        m = RE_ANON_NS_PREFIX.search(mangled, pos)
        if not m:
            out.append(mangled[pos:])
            break
        digits = m.group(1)
        body_start = m.end(1)
        matched = False
        # Try 2..4 trailing digits of the matched run so enclosing namespaces ending
        # in digits (e.g. `8mistral552_GLOBAL__N__...`) keep their trailing digit.
        for k in (2, 3, 4):
            if k > len(digits):
                break
            seg_len = int(digits[-k:])
            body_end = body_start + seg_len
            if body_end <= n:
                body = mangled[body_start:body_end]
                mb = RE_ANON_NS_BODY.match(body)
                if mb:
                    num_start = body_start - k
                    out.append(mangled[pos:num_start])
                    out.append(f"_GLOBAL__N__{mb.group(1)}")
                    pos = body_end
                    matched = True
                    break
        if not matched:
            out.append(mangled[pos : body_start + 1])
            pos = body_start + 1
    return "".join(out)


@dataclass
class KernelRecord:
    mangled: str
    arch: str
    is_entry: bool = True
    demangled: str = ""
    regs: int = 0
    lmem: int = 0
    stack_frame: int = 0
    spill_stores: int = 0
    spill_loads: int = 0
    smem: int = 0
    barriers: int = 0
    has_regs_metric: bool = False
    has_spill_metric: bool = False
    unmeasured_occurrences: int = 0

    @property
    def is_measured(self) -> bool:
        if self.is_entry:
            return self.has_regs_metric and self.has_spill_metric and self.unmeasured_occurrences == 0
        return self.has_spill_metric and self.unmeasured_occurrences == 0

    def missing_metrics_label(self) -> str:
        missing: List[str] = []
        if self.is_entry and not self.has_regs_metric:
            missing.append("missing_regs")
        if not self.has_spill_metric:
            missing.append("missing_spills")
        if not missing and self.unmeasured_occurrences > 0:
            missing.append(f"unmeasured_occurrences={self.unmeasured_occurrences}")
        return ",".join(missing) or "unmeasured"

    @property
    def total_spill_bytes(self) -> int:
        return self.lmem + self.stack_frame + self.spill_stores + self.spill_loads

    @property
    def allowlist_key(self) -> str:
        return f"{self.arch}::{normalize_mangled(self.mangled)}"


def parse_ptxas_log_raw(lines: Iterable[str]) -> List[KernelRecord]:
    """Parse ptxas -v diagnostic lines into raw per-occurrence KernelRecords (before deduplication)."""
    records: List[KernelRecord] = []
    cur_entry: Optional[KernelRecord] = None
    cur_props_target: Optional[KernelRecord] = None
    last_arch: str = "sm_unknown"

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        m = RE_COMPILING.search(line)
        if m:
            sym, arch = m.group(1), m.group(2)
            last_arch = arch
            rec = KernelRecord(mangled=sym, arch=arch, is_entry=True)
            records.append(rec)
            cur_entry = rec
            cur_props_target = rec
            continue

        m = RE_FUNC_PROPS.search(line)
        if m:
            sym = m.group(1).strip("'\"")
            if cur_entry is not None and cur_entry.mangled == sym:
                cur_props_target = cur_entry
            else:
                rec = KernelRecord(mangled=sym, arch=last_arch, is_entry=False)
                records.append(rec)
                cur_props_target = rec
            continue

        m = RE_SPILL_LINE.search(line)
        if m and cur_props_target is not None:
            cur_props_target.has_spill_metric = True
            cur_props_target.stack_frame = max(cur_props_target.stack_frame, int(m.group(1)))
            cur_props_target.spill_stores = max(cur_props_target.spill_stores, int(m.group(2)))
            cur_props_target.spill_loads = max(cur_props_target.spill_loads, int(m.group(3)))
            continue

        m = RE_USED_REGS.search(line)
        if m and cur_entry is not None:
            cur_entry.has_regs_metric = True
            cur_entry.regs = max(cur_entry.regs, int(m.group(1)))
            tail = m.group(2)
            ml = RE_LMEM.search(tail)
            if ml:
                cur_entry.lmem = max(cur_entry.lmem, int(ml.group(1)))
            ms = RE_SMEM.search(tail)
            if ms:
                cur_entry.smem = max(cur_entry.smem, int(ms.group(1)))
            mb = RE_BARRIERS.search(tail)
            if mb:
                cur_entry.barriers = max(cur_entry.barriers, int(mb.group(1)))
            continue

    return records


def merge_ptxas_records(raw_records: Sequence[KernelRecord]) -> List[KernelRecord]:
    """Deduplicate raw records by (arch, normalized_symbol) keeping worst-case metrics and unmeasured counts."""
    merged: Dict[Tuple[str, str], KernelRecord] = {}
    for rec in raw_records:
        key = (rec.arch, normalize_mangled(rec.mangled))
        unmeas_inc = 0 if rec.is_measured else 1
        prev = merged.get(key)
        if prev is None:
            merged[key] = KernelRecord(
                mangled=rec.mangled,
                arch=rec.arch,
                is_entry=rec.is_entry,
                demangled=rec.demangled,
                regs=rec.regs,
                lmem=rec.lmem,
                stack_frame=rec.stack_frame,
                spill_stores=rec.spill_stores,
                spill_loads=rec.spill_loads,
                smem=rec.smem,
                barriers=rec.barriers,
                has_regs_metric=rec.has_regs_metric,
                has_spill_metric=rec.has_spill_metric,
                unmeasured_occurrences=unmeas_inc,
            )
        else:
            prev.is_entry = prev.is_entry or rec.is_entry
            prev.regs = max(prev.regs, rec.regs)
            prev.lmem = max(prev.lmem, rec.lmem)
            prev.stack_frame = max(prev.stack_frame, rec.stack_frame)
            prev.spill_stores = max(prev.spill_stores, rec.spill_stores)
            prev.spill_loads = max(prev.spill_loads, rec.spill_loads)
            prev.smem = max(prev.smem, rec.smem)
            prev.barriers = max(prev.barriers, rec.barriers)
            prev.has_regs_metric = prev.has_regs_metric or rec.has_regs_metric
            prev.has_spill_metric = prev.has_spill_metric or rec.has_spill_metric
            prev.unmeasured_occurrences += unmeas_inc

    return list(merged.values())


def parse_ptxas_log(lines: Iterable[str]) -> List[KernelRecord]:
    """Parse ptxas -v diagnostic lines into deduplicated per-(arch, symbol) KernelRecords."""
    return merge_ptxas_records(parse_ptxas_log_raw(lines))


def demangle_symbols(symbols: Sequence[str]) -> Dict[str, str]:
    """Batch-demangle C++/CUDA Itanium symbols via c++filt when available."""
    unique = sorted(set(symbols))
    if not unique:
        return {}
    cppfilt = shutil.which("c++filt")
    if not cppfilt:
        return {s: s for s in unique}
    try:
        proc = subprocess.run(
            [cppfilt],
            input="\n".join(unique) + "\n",
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        if proc.returncode == 0:
            out_lines = proc.stdout.splitlines()
            if len(out_lines) == len(unique):
                return {s: d.strip() or s for s, d in zip(unique, out_lines)}
    except (OSError, subprocess.SubprocessError):
        pass
    return {s: s for s in unique}


def populate_demangled(records: Sequence[KernelRecord]) -> None:
    dmap = demangle_symbols([r.mangled for r in records])
    for r in records:
        r.demangled = dmap.get(r.mangled, r.mangled)


@dataclass
class AuditThresholds:
    max_regs: int = 128
    max_lmem: int = 0
    max_stack_frame: int = 0
    max_spill_stores: int = 0
    max_spill_loads: int = 0


def load_allowlist(path: Optional[Path]) -> Dict[str, dict]:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and isinstance(data.get("allowlist"), dict):
        return data["allowlist"]
    return {}


def find_allowlist_entry(rec: KernelRecord, allowlist: Dict[str, dict]) -> Optional[dict]:
    if rec.allowlist_key in allowlist:
        return allowlist[rec.allowlist_key]
    raw_key = f"{rec.arch}::{rec.mangled}"
    if raw_key in allowlist:
        return allowlist[raw_key]
    if rec.mangled in allowlist:
        return allowlist[rec.mangled]
    if rec.demangled:
        dem_key = f"{rec.arch}::{rec.demangled}"
        if dem_key in allowlist:
            return allowlist[dem_key]
        if rec.demangled in allowlist:
            return allowlist[rec.demangled]
    return None


def check_record(
    rec: KernelRecord,
    defaults: AuditThresholds,
    allowlist: Dict[str, dict],
) -> Tuple[List[str], bool]:
    """Return (reasons, was_allowlisted). Empty reasons => PASS."""
    entry = find_allowlist_entry(rec, allowlist)
    if entry is not None:
        thr = AuditThresholds(
            max_regs=max(defaults.max_regs, int(entry.get("max_regs", defaults.max_regs))),
            max_lmem=max(defaults.max_lmem, int(entry.get("max_lmem", defaults.max_lmem))),
            max_stack_frame=max(
                defaults.max_stack_frame,
                int(entry.get("max_stack_frame", defaults.max_stack_frame)),
            ),
            max_spill_stores=max(
                defaults.max_spill_stores,
                int(entry.get("max_spill_stores", defaults.max_spill_stores)),
            ),
            max_spill_loads=max(
                defaults.max_spill_loads,
                int(entry.get("max_spill_loads", defaults.max_spill_loads)),
            ),
        )
    else:
        thr = defaults

    reasons: List[str] = []
    if rec.lmem > thr.max_lmem:
        reasons.append(f"lmem={rec.lmem}B>{thr.max_lmem}B")
    if rec.stack_frame > thr.max_stack_frame:
        reasons.append(f"stack={rec.stack_frame}B>{thr.max_stack_frame}B")
    if rec.spill_stores > thr.max_spill_stores:
        reasons.append(f"spill_st={rec.spill_stores}B>{thr.max_spill_stores}B")
    if rec.spill_loads > thr.max_spill_loads:
        reasons.append(f"spill_ld={rec.spill_loads}B>{thr.max_spill_loads}B")
    if rec.regs > thr.max_regs:
        reasons.append(f"regs={rec.regs}>{thr.max_regs}")
    return reasons, (entry is not None)


def build_allowlist_payload(
    records: Sequence[KernelRecord],
    defaults: AuditThresholds,
    reason: str = "Pre-existing baseline (Wave 1B optimization target)",
) -> dict:
    entries: Dict[str, dict] = {}
    for rec in sorted(records, key=lambda r: (r.arch, normalize_mangled(r.mangled))):
        reasons, _ = check_record(rec, defaults, {})
        if reasons:
            entries[rec.allowlist_key] = {
                "arch": rec.arch,
                "demangled": rec.demangled or rec.mangled,
                "is_entry": rec.is_entry,
                "max_regs": max(defaults.max_regs, rec.regs),
                "max_lmem": max(defaults.max_lmem, rec.lmem),
                "max_stack_frame": max(defaults.max_stack_frame, rec.stack_frame),
                "max_spill_stores": max(defaults.max_spill_stores, rec.spill_stores),
                "max_spill_loads": max(defaults.max_spill_loads, rec.spill_loads),
                "reason": reason,
            }
    return {
        "schema_version": 1,
        "defaults": asdict(defaults),
        "allowlist": entries,
    }


def format_summary(
    records: Sequence[KernelRecord],
    defaults: AuditThresholds,
    allowlist: Dict[str, dict],
    top_n: int = 20,
) -> str:
    entries = [r for r in records if r.is_entry]
    unmeasured = [r for r in entries if not r.is_measured]
    spillers = [r for r in records if r.total_spill_bytes > 0]
    over_reg = [r for r in records if r.regs > defaults.max_regs]

    unmeas_suffix = f" unmeasured_entries={len(unmeasured)}" if unmeasured else ""
    lines = [
        f"ptxas audit summary: total_symbols={len(records)} entry_kernels={len(entries)} "
        f"spilling={len(spillers)} regs>{defaults.max_regs}={len(over_reg)} "
        f"allowlist_entries={len(allowlist)}{unmeas_suffix}"
    ]

    if spillers:
        lines.append(f"Top spilling symbols (by spill_stores + spill_loads + lmem + stack, top {top_n}):")
        for r in sorted(
            spillers,
            key=lambda x: (x.spill_stores + x.spill_loads, x.lmem + x.stack_frame, x.regs),
            reverse=True,
        )[:top_n]:
            tag = "ALLOW" if find_allowlist_entry(r, allowlist) is not None else "NEW"
            name = r.demangled or r.mangled
            if len(name) > 120:
                name = name[:117] + "..."
            lines.append(
                f"  [{tag}] {r.arch} regs={r.regs:3d} lmem={r.lmem:5d}B stack={r.stack_frame:5d}B "
                f"st={r.spill_stores:5d}B ld={r.spill_loads:5d}B | {name}"
            )

    if over_reg:
        lines.append(f"Top register-heavy symbols (regs > {defaults.max_regs}, top {top_n}):")
        for r in sorted(over_reg, key=lambda x: (x.regs, x.total_spill_bytes), reverse=True)[:top_n]:
            tag = "ALLOW" if find_allowlist_entry(r, allowlist) is not None else "NEW"
            name = r.demangled or r.mangled
            if len(name) > 120:
                name = name[:117] + "..."
            lines.append(
                f"  [{tag}] {r.arch} regs={r.regs:3d} lmem={r.lmem:5d}B st={r.spill_stores:5d}B "
                f"ld={r.spill_loads:5d}B | {name}"
            )

    return "\n".join(lines)


def read_log_text(path: Path) -> str:
    """Read a build log file, auto-detecting UTF-16LE/BE (PowerShell `>`) and UTF-8 BOMs."""
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="replace")
    return raw.decode("utf-8", errors="replace")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Audit nvcc -Xptxas=-v logs for spills and register ceilings.")
    ap.add_argument("log_files", nargs="+", type=Path, help="Build log file(s) containing ptxas -v output (or '-' for stdin).")
    ap.add_argument("--allowlist", type=Path, default=None, help="JSON allowlist file of bounded pre-existing baselines.")
    ap.add_argument("--dump-allowlist", type=Path, default=None, help="Write deterministic JSON allowlist for current violations and exit 0.")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON dump of all parsed kernel metrics.")
    ap.add_argument("--max-regs", type=int, default=128, help="Maximum allowed registers per kernel (default: 128).")
    ap.add_argument("--max-lmem", type=int, default=0, help="Maximum allowed lmem bytes (default: 0).")
    ap.add_argument("--max-stack", type=int, default=0, help="Maximum allowed stack frame bytes (default: 0).")
    ap.add_argument("--max-spill-stores", type=int, default=0, help="Maximum allowed spill store bytes (default: 0).")
    ap.add_argument("--max-spill-loads", type=int, default=0, help="Maximum allowed spill load bytes (default: 0).")
    ap.add_argument("--require-kernels", action="store_true", help="Fail if zero ptxas entry functions were parsed.")
    ap.add_argument("--summary", action="store_true", help="Print summary table of spilling and high-register kernels.")
    ap.add_argument("--top", type=int, default=20, help="Rows to show per summary section (default: 20).")
    args = ap.parse_args(argv)

    all_lines: List[str] = []
    for lf in args.log_files:
        if str(lf) == "-":
            all_lines.extend(sys.stdin.read().splitlines())
        else:
            all_lines.extend(read_log_text(lf).splitlines())

    raw_records = parse_ptxas_log_raw(all_lines)
    records = merge_ptxas_records(raw_records)
    populate_demangled(records)

    defaults = AuditThresholds(
        max_regs=args.max_regs,
        max_lmem=args.max_lmem,
        max_stack_frame=args.max_stack,
        max_spill_stores=args.max_spill_stores,
        max_spill_loads=args.max_spill_loads,
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps([asdict(r) for r in sorted(records, key=lambda x: (x.arch, x.mangled))], indent=2) + "\n",
            encoding="utf-8",
        )

    if args.dump_allowlist is not None:
        payload = build_allowlist_payload(records, defaults)
        args.dump_allowlist.parent.mkdir(parents=True, exist_ok=True)
        args.dump_allowlist.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            f"Wrote allowlist with {len(payload['allowlist'])} bounded entries to {args.dump_allowlist}"
        )
        if args.summary:
            print(format_summary(records, defaults, payload["allowlist"], top_n=args.top))
        return 0

    if args.require_kernels:
        measured_raw_entries = [r for r in raw_records if r.is_entry and r.is_measured]
        if not measured_raw_entries:
            print(
                "ERROR: ptxas audit parsed 0 fully-measured entry kernels (missing -DVX_PTXAS_AUDIT=ON / -Xptxas=-v or truncated log?)",
                file=sys.stderr,
            )
            return 2
        unmeasured_raw = [r for r in raw_records if not r.is_measured]
        if unmeasured_raw:
            populate_demangled(unmeasured_raw)
            print(
                f"ERROR: ptxas audit found {len(unmeasured_raw)} unmeasured ptxas record(s) missing register/spill metrics:",
                file=sys.stderr,
            )
            for rec in sorted(unmeasured_raw, key=lambda r: (r.arch, normalize_mangled(r.mangled)))[:20]:
                print(
                    f"  [UNMEASURED] {rec.arch} ({rec.missing_metrics_label()}) {rec.demangled or rec.mangled}",
                    file=sys.stderr,
                )
            return 2

    allowlist = load_allowlist(args.allowlist)
    violations: List[Tuple[KernelRecord, List[str], bool]] = []
    for rec in sorted(records, key=lambda r: (r.arch, normalize_mangled(r.mangled))):
        reasons, was_allow = check_record(rec, defaults, allowlist)
        if reasons:
            violations.append((rec, reasons, was_allow))

    if args.summary or violations:
        print(format_summary(records, defaults, allowlist, top_n=args.top))

    if violations:
        print(f"\nFAIL: {len(violations)} PTX/SASS spill or register ceiling violation(s):", file=sys.stderr)
        for rec, reasons, was_allow in violations:
            kind = "REGRESSION" if was_allow else "NEW"
            print(
                f"  [{kind}] {rec.arch} {rec.demangled or rec.mangled}\n"
                f"         mangled={rec.mangled}\n"
                f"         {', '.join(reasons)}",
                file=sys.stderr,
            )
        return 1

    print(
        f"PASS: PTX/SASS audit clean ({len(records)} symbols checked, "
        f"{sum(1 for r in records if find_allowlist_entry(r, allowlist) is not None)} bounded allowlisted, 0 new violations)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
