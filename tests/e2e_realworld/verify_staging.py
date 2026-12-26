#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Standalone stdlib verifier for the CUDAXceed v1.0.0 E2E staging suite.

Checks:
  1. `py_compile` on every `.py` file (0 syntax errors).
  2. LF (`\\n`) line-ending sanity on `.sh` runner scripts.
  3. AST inventory of every `test_*.py` module, verifying all `@pytest.mark.*` names
     are registered in `pytest.ini` and reporting exact test counts per module.
  4. Executes `test_00_harness_selfcheck.py` end-to-end against its built-in fake HTTP server.
  5. If `pytest` is installed, runs `pytest --collect-only` and `pytest -m selfcheck`.
"""

from __future__ import annotations

import ast
import configparser
import importlib.util
import inspect
import os
import py_compile
import subprocess
import sys
import types
from pathlib import Path
from typing import Dict, List, Set

STAGING_DIR = Path(__file__).resolve().parent


def load_registered_markers(ini_path: Path) -> Set[str]:
    cp = configparser.ConfigParser()
    cp.read(ini_path, encoding="utf-8")
    raw = cp.get("pytest", "markers", fallback="")
    markers: Set[str] = {"parametrize", "skip", "skipif", "xfail", "usefixtures", "filterwarnings"}
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        markers.add(s.split(":", 1)[0].strip())
    return markers


def check_py_compile(py_files: List[Path]) -> None:
    for p in py_files:
        py_compile.compile(str(p), doraise=True)
    print(f"[PASS] py_compile: {len(py_files)} Python files compiled with 0 errors.")


def check_sh_lf() -> None:
    sh_files = sorted(STAGING_DIR.glob("*.sh"))
    for p in sh_files:
        data = p.read_bytes()
        if b"\r\n" in data:
            raise AssertionError(f"CRLF detected in POSIX shell script: {p.name}")
    print(f"[PASS] shell LF check: {len(sh_files)} .sh scripts use clean LF line endings.")


def audit_test_modules(registered_markers: Set[str]) -> Dict[str, List[str]]:
    sys.path.insert(0, str(STAGING_DIR))
    injected_shim = False
    if "pytest" not in sys.modules and importlib.util.find_spec("pytest") is None:
        injected_shim = True
        m = types.ModuleType("pytest")

        class _Mark:
            def __getattr__(self, _name: str):
                def deco(*a, **kw):
                    if len(a) == 1 and callable(a[0]) and not kw:
                        return a[0]
                    return lambda fn: fn

                return deco

        m.mark = _Mark()  # type: ignore[attr-defined]
        m.fixture = lambda *a, **kw: (a[0] if (len(a) == 1 and callable(a[0]) and not kw) else (lambda fn: fn))  # type: ignore[attr-defined]
        m.Parser = object  # type: ignore[attr-defined]
        m.Config = object  # type: ignore[attr-defined]
        m.Metafunc = object  # type: ignore[attr-defined]
        m.Item = object  # type: ignore[attr-defined]
        m.FixtureRequest = object  # type: ignore[attr-defined]
        sys.modules["pytest"] = m

    try:
        __import__("helpers")
        __import__("conftest")

        conftest_tree = ast.parse((STAGING_DIR / "conftest.py").read_text(encoding="utf-8"))
        defined_fixtures: Set[str] = {"server_mode", "request", "tmp_path"}
        for node in conftest_tree.body:
            if isinstance(node, ast.FunctionDef):
                for dec in node.decorator_list:
                    t = dec.func if isinstance(dec, ast.Call) else dec
                    if isinstance(t, ast.Attribute) and t.attr == "fixture":
                        defined_fixtures.add(node.name)

        counts: Dict[str, List[str]] = {}
        expanded_totals: Dict[str, int] = {}
        for p in sorted(STAGING_DIR.glob("test_*.py")):
            mod = __import__(p.stem)
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            tests: List[str] = []
            expanded = 0
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                    tests.append(node.name)
                    param_names: Set[str] = set()
                    mult = 1
                    for dec in node.decorator_list:
                        target = dec.func if isinstance(dec, ast.Call) else dec
                        if (
                            isinstance(target, ast.Attribute)
                            and isinstance(target.value, ast.Attribute)
                            and target.value.attr == "mark"
                        ):
                            mname = target.attr
                            if mname not in registered_markers:
                                raise AssertionError(
                                    f"Unregistered marker @pytest.mark.{mname} on {p.name}::{node.name}"
                                )
                            if mname == "parametrize" and isinstance(dec, ast.Call) and len(dec.args) >= 2:
                                arg0 = ast.literal_eval(dec.args[0])
                                if isinstance(arg0, str):
                                    for pname in arg0.split(","):
                                        param_names.add(pname.strip())
                                if isinstance(dec.args[1], (ast.List, ast.Tuple)):
                                    mult *= len(dec.args[1].elts)
                    expanded += mult
                    fn_obj = getattr(mod, node.name)
                    for pname in inspect.signature(fn_obj).parameters:
                        if pname not in defined_fixtures and pname not in param_names:
                            raise AssertionError(
                                f"Unknown fixture parameter {pname!r} in {p.name}::{node.name}"
                            )
            counts[p.name] = tests
            expanded_totals[p.name] = expanded

        total_fns = sum(len(v) for v in counts.values())
        total_exp = sum(expanded_totals.values())
        print(
            f"[PASS] AST + import + fixture audit: {len(counts)} test modules, "
            f"{total_fns} test functions ({total_exp} parametrized cases), all markers & fixtures valid:"
        )
        for fname, tnames in counts.items():
            print(f"       - {fname}: {len(tnames)} functions ({expanded_totals[fname]} cases)")
        return counts
    finally:
        if injected_shim:
            sys.modules.pop("pytest", None)


def run_builtin_selfcheck() -> None:
    sys.path.insert(0, str(STAGING_DIR))
    import test_00_harness_selfcheck as sc

    sc.test_selfcheck_programmatic_fixtures_and_validators()
    sc.test_selfcheck_fake_server_lifecycle_sse_and_abort()
    print("[PASS] Built-in fake-server harness self-check passed (fixtures, SSE, Anthropic, abort, shutdown).")


def run_pytest_if_available() -> None:
    if importlib.util.find_spec("pytest") is None:
        print("[INFO] pytest not installed in active Python; skipping `pytest --collect-only` (stdlib checks passed).")
        return
    cache_dir = STAGING_DIR / ".tmp" / "verify_pytest_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TMP"] = str(cache_dir.parent)
    env["TEMP"] = str(cache_dir.parent)

    r_col = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(STAGING_DIR / "pytest.ini"),
            "-o",
            f"cache_dir={cache_dir}",
            "--collect-only",
            "-q",
            str(STAGING_DIR),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if r_col.returncode != 0:
        raise AssertionError(f"pytest --collect-only failed:\n{r_col.stdout}\n{r_col.stderr}")
    print(f"[PASS] pytest --collect-only succeeded:\n{r_col.stdout.strip()}")

    r_sc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(STAGING_DIR / "pytest.ini"),
            "-o",
            f"cache_dir={cache_dir}",
            "-m",
            "selfcheck",
            str(STAGING_DIR / "test_00_harness_selfcheck.py"),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if r_sc.returncode != 0:
        raise AssertionError(f"pytest -m selfcheck failed:\n{r_sc.stdout}\n{r_sc.stderr}")
    print(f"[PASS] pytest -m selfcheck passed.")


def main() -> int:
    py_files = sorted(STAGING_DIR.glob("*.py"))
    registered = load_registered_markers(STAGING_DIR / "pytest.ini")
    check_py_compile(py_files)
    check_sh_lf()
    audit_test_modules(registered)
    run_builtin_selfcheck()
    run_pytest_if_available()
    print("[ALL CHECKS PASSED]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
