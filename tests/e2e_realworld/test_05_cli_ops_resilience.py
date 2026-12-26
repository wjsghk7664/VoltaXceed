# SPDX-License-Identifier: MIT
"""Category 5: CLI, File Paths, Router Mode, Security, Signals & REPL Resilience Tests.

Covers:
  - `vx --help`, `--version`, `arch-matrix --json -`, `env --json -`, `vx dense --help`
  - Corrupt / LFS pointer / truncated / zero-byte GGUF & FITQ fail-closed diagnostics (no segfault)
  - Spaces + Korean + CJK model/tokenizer paths (Windows `D:\\` and Linux `/tmp`)
  - `/health` readiness (`503 -> 200`), CORS preflight & SSE proxy headers (`charset=utf-8`, `X-Accel-Buffering: no`)
  - `Authorization: Bearer` AND `x-api-key` authentication enforcement
  - Router Mode hot-swap across ALL 7 endpoints (P0-2 gate) + unknown model 404 preserving live model
  - `SIGINT` (POSIX) / `CTRL_BREAK_EVENT` (`SetConsoleCtrlHandler` on Windows) graceful exit + zero orphan/VRAM leak
  - `vx chat` & `vx dense chat` piped Korean UTF-8 + malformed slash commands (`/temp abc`, `/max-tokens -1`, P1-7 gate)
  - Windows WDDM & `CUDA_VISIBLE_DEVICES` / `D:` drive isolation checks
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest

import helpers
from conftest import E2EConfig

ANTHROPIC_HEADERS = {"anthropic-version": "2023-06-01"}


def _run_cli(
    cmd: List[str],
    *,
    stdin_text: Optional[str] = None,
    timeout_s: float = 30.0,
    env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess[bytes]:
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    return subprocess.run(
        cmd,
        input=stdin_text.encode("utf-8") if stdin_text is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_s,
        env=run_env,
        check=False,
    )


@pytest.mark.mock
def test_cli_help_version_arch_matrix_and_env(vx_bin: str) -> None:
    # 1) --help & --version & dense --help
    for args in (["--help"], ["--version"], ["dense", "--help"]):
        r = _run_cli([vx_bin, *args], timeout_s=20.0)
        out = (r.stdout + r.stderr).decode("utf-8", errors="replace")
        assert r.returncode == 0, f"`vx {' '.join(args)}` failed rc={r.returncode}:\n{out}"
        assert out.strip(), f"`vx {' '.join(args)}` produced empty output"

    # 2) JSON metadata commands: `vx arch-matrix --json -` & `vx env --json -`
    for sub in (["arch-matrix", "--json", "-"], ["env", "--json", "-"]):
        r = _run_cli([vx_bin, *sub], timeout_s=20.0)
        stdout = r.stdout.decode("utf-8", errors="replace")
        stderr = r.stderr.decode("utf-8", errors="replace")
        assert r.returncode == 0, f"`vx {' '.join(sub)}` failed rc={r.returncode}:\n{stderr}"
        parsed = json.loads(stdout)
        assert isinstance(parsed, (dict, list)) and len(parsed) > 0, (
            f"`vx {' '.join(sub)}` returned empty JSON: {parsed!r}"
        )


@pytest.mark.mock
def test_corrupt_lfs_truncated_gguf_and_fitq_fail_closed(vx_bin: str, tmp_work_dir: Path) -> None:
    fixtures = helpers.write_corrupt_fixtures(tmp_work_dir / "corrupt_models")
    targets: List[Tuple[str, Path]] = list(fixtures.items()) + [
        ("missing_model.gguf", tmp_work_dir / "does_not_exist_model.gguf"),
    ]

    for label, path in targets:
        # Both `vx inspect` and `vx serve` must fail-closed cleanly with zero segfault
        for subcmd in (
            [vx_bin, "inspect", str(path)],
            [vx_bin, "serve", str(path), "--port", str(helpers.pick_free_port())],
        ):
            r = _run_cli(subcmd, timeout_s=25.0)
            combined = (r.stdout + r.stderr).decode("utf-8", errors="replace")
            assert r.returncode != 0, (
                f"Expected non-zero fail-closed exit for {label} via {subcmd}, got rc=0!\n{combined}"
            )
            assert not helpers.is_crash_returncode(r.returncode), (
                f"Segfault/crash detected for {label} via {subcmd}: rc={r.returncode}\n{combined}"
            )
            assert combined.strip(), f"Empty diagnostic output for corrupt fixture {label} via {subcmd}"


@pytest.mark.mock
def test_unicode_and_spaces_model_paths(vx_bin: str, tmp_work_dir: Path) -> None:
    unicode_dir = tmp_work_dir / "vx e2e 테스트 目录" / "my model"
    helpers.write_mock_tok_dir(unicode_dir, model_name="unicode-path-mock")

    spec = helpers.build_vx_serve_spec(
        vx_bin,
        backend="mock",
        tok_dir=str(unicode_dir),
        ctx=1024,
        slots=4,
        cors_allow_origin="*",
        startup_timeout_s=45.0,
    )
    with helpers.ServerProcess(spec) as proc:
        client = proc.client()
        r_h = client.get("/health")
        assert r_h.status == 200
        model_id = helpers.get_primary_model_id(client)
        r_c = client.post_json(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "한글 경로 테스트 성공 확인 🚀"}],
                "max_tokens": 16,
                "temperature": 0.0,
                "stream": False,
            },
        )
        assert r_c.status == 200, f"Unicode path serve chat failed ({r_c.status}): {r_c.text}"


@pytest.mark.mock
def test_health_startup_cors_sse_headers_and_auth(vx_bin: str, mock_tok_dir: Path) -> None:
    secret = "e2e-secret-token-987654"
    origin = "https://ui.example.local"

    spec = helpers.build_vx_serve_spec(
        vx_bin,
        backend="mock",
        tok_dir=str(mock_tok_dir),
        ctx=1024,
        slots=4,
        api_key=secret,
        cors_allow_origin=origin,
        startup_timeout_s=45.0,
    )
    with helpers.ServerProcess(spec) as proc:
        # Startup poll succeeded (any transient 503 during init transitioned cleanly to 200)
        assert 200 in proc.observed_health_statuses
        for st in proc.observed_health_statuses:
            assert st in (200, 503), f"Unexpected /health status during startup: {proc.observed_health_statuses}"

        unauth = helpers.SimpleHttpClient(proc.base_url, api_key=None)
        # /health must remain publicly reachable without API key
        assert unauth.get("/health", include_auth=False).status == 200

        # Protected endpoints must reject missing or wrong credentials with HTTP 401
        assert unauth.get("/v1/models", include_auth=False).status == 401
        assert unauth.get(
            "/v1/models", include_auth=False, headers={"Authorization": "Bearer wrong-key"}
        ).status == 401
        assert unauth.get(
            "/v1/models", include_auth=False, headers={"x-api-key": "wrong-key"}
        ).status == 401

        # Both `Authorization: Bearer` AND `x-api-key` must succeed
        r_bearer = unauth.get(
            "/v1/models", include_auth=False, headers={"Authorization": f"Bearer {secret}"}
        )
        assert r_bearer.status == 200, f"Bearer auth failed ({r_bearer.status}): {r_bearer.text}"
        model_id = r_bearer.json()["data"][0]["id"]

        r_xapi = unauth.get(
            "/v1/models", include_auth=False, headers={"x-api-key": secret}
        )
        assert r_xapi.status == 200, f"x-api-key auth failed ({r_xapi.status}): {r_xapi.text}"

        # CORS preflight `OPTIONS /v1/chat/completions`
        r_opt = unauth.options(
            "/v1/chat/completions",
            include_auth=False,
            headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
        )
        assert r_opt.status in (200, 204), f"CORS preflight returned {r_opt.status}: {r_opt.headers!r}"
        assert r_opt.header("access-control-allow-origin") == origin, (
            f"CORS Allow-Origin mismatch: got {r_opt.header('access-control-allow-origin')!r}, expected {origin!r}"
        )
        assert "POST" in r_opt.header("access-control-allow-methods").upper()
        assert "authorization" in r_opt.header("access-control-allow-headers").lower()

        # SSE proxy headers (`charset=utf-8` + `X-Accel-Buffering: no`, P1-6)
        authed = proc.client()
        sse = authed.stream_sse(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Header check."}],
                "max_tokens": 12,
                "temperature": 0.0,
                "stream": True,
            },
        )
        assert sse.status == 200
        ctype = sse.header("content-type").lower()
        assert "text/event-stream" in ctype and "charset=utf-8" in ctype, f"SSE Content-Type={ctype!r}"
        assert sse.header("x-accel-buffering").lower() == "no", f"SSE headers={sse.headers!r}"


@pytest.mark.mock
@pytest.mark.router_mode
def test_router_mode_hot_swap_all_7_endpoints(
    vx_bin: str, e2e_cfg: E2EConfig, tmp_work_dir: Path
) -> None:
    """P0-2 gate: Router Mode on-demand auto-swap must work across ALL 7 endpoints & preserve live model on 404."""
    if e2e_cfg.router_models_dir:
        models_dir = Path(e2e_cfg.router_models_dir)
        assert models_dir.is_dir(), f"E2E_ROUTER_MODELS_DIR not found: {models_dir}"
        backend = "gpu" if e2e_cfg.lane != "mock" else "mock"
    else:
        models_dir = helpers.write_mock_router_models_dir(
            tmp_work_dir / "router_models", names=("model-a", "model-b")
        )
        backend = "mock"

    spec = helpers.build_vx_serve_spec(
        vx_bin,
        backend=backend,
        models_dir=str(models_dir),
        ctx=1024,
        slots=4,
        cors_allow_origin="*",
        startup_timeout_s=90.0,
    )
    with helpers.ServerProcess(spec) as proc:
        client = proc.client()
        r_models = client.get("/v1/models")
        assert r_models.status == 200, f"Router /v1/models failed: {r_models.text}"
        catalog_ids = [m["id"] for m in r_models.json().get("data", []) if isinstance(m, dict) and m.get("id")]
        assert len(catalog_ids) >= 2, (
            f"Router mode requires >= 2 catalog models in {models_dir}, got {catalog_ids!r}\n{proc.dump_diagnostics()}"
        )
        model_a, model_b = catalog_ids[0], catalog_ids[1]

        # 1) POST /v1/chat/completions -> load model_a, then swap to model_b
        r1 = client.post_json(
            "/v1/chat/completions",
            {"model": model_a, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "stream": False},
        )
        assert r1.status == 200, f"Router /v1/chat/completions ({model_a}) -> {r1.status}: {r1.text}"

        r2 = client.post_json(
            "/v1/chat/completions",
            {"model": model_b, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "stream": False},
        )
        assert r2.status == 200, f"Router swap /v1/chat/completions ({model_b}) -> {r2.status}: {r2.text}"

        # 2) POST /v1/completions -> swap to model_a
        r3 = client.post_json(
            "/v1/completions",
            {"model": model_a, "prompt": "Hello", "max_tokens": 8, "stream": False},
        )
        assert r3.status == 200, f"Router swap /v1/completions ({model_a}) -> {r3.status}: {r3.text}"

        # 3) POST /v1/messages -> swap to model_b
        r4 = client.post_json(
            "/v1/messages",
            {"model": model_b, "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}], "stream": False},
            headers=ANTHROPIC_HEADERS,
        )
        assert r4.status == 200, f"Router swap /v1/messages ({model_b}) -> {r4.status}: {r4.text}"

        # 4) POST /v1/responses -> swap to model_a
        r5 = client.post_json(
            "/v1/responses",
            {"model": model_a, "input": "Hello", "max_output_tokens": 8, "stream": False},
        )
        assert r5.status == 200, f"Router swap /v1/responses ({model_a}) -> {r5.status}: {r5.text}"

        # 5) POST /api/chat (Ollama) -> swap to model_b
        r6 = client.post_json(
            "/api/chat",
            {"model": model_b, "messages": [{"role": "user", "content": "hi"}], "stream": False},
        )
        assert r6.status == 200, f"Router swap /api/chat ({model_b}) -> {r6.status}: {r6.text}"

        # 6) POST /api/generate (Ollama) -> swap to model_a
        r7 = client.post_json(
            "/api/generate",
            {"model": model_a, "prompt": "Hello", "stream": False},
        )
        assert r7.status == 200, f"Router swap /api/generate ({model_a}) -> {r7.status}: {r7.text}"

        # 7) POST /v1/embeddings -> swap to model_b (must NOT return 503 'no model loaded';
        #    accepts 200 or 400/501 only if mock backend explicitly disables embeddings)
        r8 = client.post_json(
            "/v1/embeddings",
            {"model": model_b, "input": "hello world"},
        )
        assert r8.status != 503, f"P0-2 regression: /v1/embeddings returned 503 instead of swapping: {r8.text}"
        assert r8.status in (200, 400, 501), f"Unexpected /v1/embeddings status {r8.status}: {r8.text}"

        # Unknown model MUST return 404 WITHOUT unloading the currently live model
        r_404 = client.post_json(
            "/v1/chat/completions",
            {"model": "nonexistent-router-model-404", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
        )
        assert r_404.status == 404, f"Unknown router model returned {r_404.status}, expected 404: {r_404.text}"

        r_still_live = client.post_json(
            "/v1/chat/completions",
            {"model": model_a, "messages": [{"role": "user", "content": "still alive?"}], "max_tokens": 8, "stream": False},
        )
        assert r_still_live.status == 200, f"404 request broke active router model: {r_still_live.text}"


@pytest.mark.mock
def test_sigint_graceful_shutdown_zero_orphan_and_vram_clean(
    vx_bin: str, e2e_cfg: E2EConfig, mock_tok_dir: Path
) -> None:
    """SIGINT (POSIX) / CTRL_BREAK_EVENT (Windows) must exit cleanly <= 5s, free port, and leak 0 VRAM."""
    check_gpu = None if e2e_cfg.lane == "mock" else e2e_cfg.gpu_device_index
    if e2e_cfg.lane == "mock":
        spec = helpers.build_vx_serve_spec(
            vx_bin, backend="mock", tok_dir=str(mock_tok_dir), ctx=1024, slots=4, stop_timeout_s=5.0
        )
    elif e2e_cfg.dense_model:
        spec = helpers.build_vx_dense_serve_spec(
            vx_bin, vxd_bin=e2e_cfg.vxd_bin, model_path=e2e_cfg.dense_model, ctx=e2e_cfg.ctx, max_slots=4, stop_timeout_s=8.0
        )
    else:
        assert e2e_cfg.moe_model
        spec = helpers.build_vx_serve_spec(
            vx_bin, backend="gpu", model_path=e2e_cfg.moe_model, ctx=e2e_cfg.ctx, slots=4, stop_timeout_s=8.0
        )

    proc = helpers.ServerProcess(spec)
    proc.start(check_vram_device=check_gpu)
    port = proc.port
    try:
        client = proc.client()
        model_id = helpers.get_primary_model_id(client)
        r = client.post_json(
            "/v1/chat/completions",
            {"model": model_id, "messages": [{"role": "user", "content": "Warmup"}], "max_tokens": 8, "stream": False},
        )
        assert r.status == 200

        t0 = time.monotonic()
        proc.send_graceful_interrupt()
        assert proc.proc is not None
        rc = proc.proc.wait(timeout=5.5)
        elapsed = time.monotonic() - t0
        assert elapsed <= 5.5, f"Graceful shutdown took too long: {elapsed:.2f}s"
        assert not helpers.is_crash_returncode(rc), (
            f"Server crashed during graceful shutdown (rc={rc}):\n{proc.dump_diagnostics()}"
        )
    finally:
        proc.stop(check_vram_device=check_gpu)

    # Port must be immediately re-bindable (zero orphan process)
    deadline = time.monotonic() + 3.0
    while not helpers.is_port_free(proc.host, port) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert helpers.is_port_free(proc.host, port), f"Port {port} remained bound after shutdown (orphan process?)"

    # On live GPU lanes, verify VRAM returned to baseline (<= 32 MiB noise tolerance)
    if proc.vram_before_mib is not None and proc.vram_after_stop_mib is not None:
        delta = proc.vram_after_stop_mib - proc.vram_before_mib
        assert delta <= 32, (
            f"GPU VRAM leak after server shutdown: before={proc.vram_before_mib} MiB, "
            f"after={proc.vram_after_stop_mib} MiB (delta=+{delta} MiB)"
        )


@pytest.mark.mock
def test_vx_chat_piped_utf8_and_malformed_slash_commands(vx_bin: str, mock_tok_dir: Path) -> None:
    """P1-7 gate: piped Korean UTF-8 + malformed slash commands must never crash `vx chat`."""
    script_input = (
        "/temp abc\n"
        "/max-tokens -1\n"
        "/max-tokens xyz\n"
        "안녕하세요 한글 콘솔 입력 검증 🚀\n"
        "/exit\n"
    )
    r = _run_cli(
        [vx_bin, "chat", "--backend", "mock", "--tok-dir", str(mock_tok_dir), "--max-tokens", "16"],
        stdin_text=script_input,
        timeout_s=30.0,
    )
    out = r.stdout.decode("utf-8", errors="strict")
    err = r.stderr.decode("utf-8", errors="replace")
    assert r.returncode == 0, f"`vx chat` failed rc={r.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
    assert not helpers.is_crash_returncode(r.returncode)
    helpers.assert_zero_replacement_char(out, context="vx_chat_stdout")


@pytest.mark.live_gpu
def test_vx_dense_chat_piped_utf8_and_malformed_slash_commands(vx_bin: str, e2e_cfg: E2EConfig) -> None:
    """P1-7 gate for `vx dense chat`: `/temp abc` & `/max-tokens -1` must NOT throw uncaught std::stof/std::stoi."""
    if not e2e_cfg.dense_model:
        pytest.skip("Requires E2E_DENSE_MODEL")
    script_input = (
        "/temp abc\n"
        "/max-tokens -1\n"
        "/max-tokens notanumber\n"
        "한글 테스트입니다. 짧게 답해주세요.\n"
        "/exit\n"
    )
    cmd = (
        [e2e_cfg.vxd_bin, "chat", "--model", e2e_cfg.dense_model, "--ctx", "2048", "--max-tokens", "16"]
        if e2e_cfg.vxd_bin
        else [vx_bin, "dense", "chat", "--model", e2e_cfg.dense_model, "--ctx", "2048", "--max-tokens", "16"]
    )
    r = _run_cli(cmd, stdin_text=script_input, timeout_s=120.0)
    out = r.stdout.decode("utf-8", errors="replace")
    err = r.stderr.decode("utf-8", errors="replace")
    assert r.returncode == 0, f"P1-7 regression in `vx dense chat` (rc={r.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}"
    assert not helpers.is_crash_returncode(r.returncode)
    helpers.assert_zero_replacement_char(out, context="vx_dense_chat_stdout")


@pytest.mark.windows
@pytest.mark.live_gpu
def test_windows_wddm_and_d_drive_isolation(vx_bin: str, e2e_cfg: E2EConfig, tmp_work_dir: Path) -> None:
    """Lane C Windows gate: `D:` isolation, `CUDA_VISIBLE_DEVICES=0`, WDDM auto-budget, clean CTRL_BREAK VRAM release."""
    assert str(tmp_work_dir).upper().startswith("D:\\"), (
        f"Windows E2E temp dir must live on D:\\ (avoid OS C: SSD), got {tmp_work_dir}"
    )
    model_path = e2e_cfg.dense_model or e2e_cfg.moe_model
    if not model_path:
        pytest.skip("No live GPU model configured for Windows WDDM check")

    env = {"CUDA_VISIBLE_DEVICES": "0", "TMP": str(tmp_work_dir), "TEMP": str(tmp_work_dir)}
    if e2e_cfg.dense_model:
        spec = helpers.build_vx_dense_serve_spec(
            vx_bin, vxd_bin=e2e_cfg.vxd_bin, model_path=e2e_cfg.dense_model, ctx=2048, max_slots=2, env=env
        )
    else:
        spec = helpers.build_vx_serve_spec(
            vx_bin, backend="gpu", model_path=model_path, ctx=2048, slots=2, env=env
        )

    proc = helpers.ServerProcess(spec)
    proc.start(check_vram_device=0)
    try:
        client = proc.client()
        model_id = helpers.get_primary_model_id(client)
        r = client.post_json(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "윈도우 RTX 3060 WDDM 테스트"}],
                "max_tokens": 24,
                "temperature": 0.0,
                "stream": False,
            },
        )
        assert r.status == 200, f"Windows WDDM inference failed ({r.status}): {r.text}"
        helpers.assert_zero_replacement_char(
            r.json()["choices"][0]["message"].get("content") or "", context="windows_wddm_ko"
        )
    finally:
        proc.stop(check_vram_device=0)

    if proc.vram_before_mib is not None and proc.vram_after_stop_mib is not None:
        delta = proc.vram_after_stop_mib - proc.vram_before_mib
        assert delta <= 64, (
            f"Windows WDDM VRAM leak: before={proc.vram_before_mib} MiB, after={proc.vram_after_stop_mib} MiB"
        )
