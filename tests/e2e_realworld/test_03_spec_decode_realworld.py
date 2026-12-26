# SPDX-License-Identifier: MIT
"""Category 3: Speculative Decoding (`DFlash2` / `Native MTP` / `DFly2.1`) Real-World E2E Tests.

Executes on live GPU lanes (Lane B Linux V100, Lane C Windows RTX 3060) whenever speculative
checkpoints are supplied via `E2E_DFLASH_PATH`, `E2E_MTP_PATH`, or `E2E_HY4_MODEL`.
Directly gates:
  - VoltaXceed-Dense#9: `tools[] + tool_choice="auto"` must keep DFlash2 active (`E[tau] > 2.0`).
  - VoltaXceed-Dense#10: >2.2K multi-turn KV reuse must survive historical reasoning_content strip.
  - P0-1: `vx serve <dense>` vs `vx dense serve` parity (drafter + KV prefix reuse + greedy parity).
  - Grammar-guided lossless parity (`--no-drafter` vs drafter at `T=0.0`), `T=0.7` + penalties,
    and mid-stream cancel KV/drafter integrity.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

import helpers
from conftest import E2EConfig, select_drafter_for_model

FIVE_AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read file contents by path.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write contents to a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_grep",
            "description": "Search code matching a regex pattern.",
            "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run unit test target.",
            "parameters": {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "description": "Show current working tree git diff.",
            "parameters": {"type": "object", "properties": {"staged": {"type": "boolean"}}},
        },
    },
]

FALLBACK_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "language": {"type": "string"},
        "algorithm": {"type": "string"},
        "time_complexity": {"type": "string"},
        "stable": {"type": "boolean"},
    },
    "required": ["language", "algorithm", "time_complexity", "stable"],
    "additionalProperties": False,
}


def _env_with_cuda(cfg: E2EConfig) -> Dict[str, str]:
    env: Dict[str, str] = {}
    if cfg.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = cfg.cuda_visible_devices
    if helpers.IS_WINDOWS:
        tmp = str(helpers.get_safe_temp_root())
        env.setdefault("TMP", tmp)
        env.setdefault("TEMP", tmp)
    return env


def _choose_spec_target(cfg: E2EConfig) -> Tuple[str, str, Optional[str]]:
    """Select `(server_kind, model_path, drafter_path)` with compatible model/drafter pairing."""
    if cfg.dense_model:
        dr = select_drafter_for_model(cfg, mode="dense", model_path=cfg.dense_model)
        if dr:
            return ("dense", cfg.dense_model, dr)
    if cfg.moe_model:
        dr = select_drafter_for_model(cfg, mode="unified", model_path=cfg.moe_model)
        if dr:
            return ("unified", cfg.moe_model, dr)
    if cfg.hy4_model:
        dr = select_drafter_for_model(cfg, mode="unified", model_path=cfg.hy4_model)
        return ("unified", cfg.hy4_model, dr)
    if cfg.ds41_model and cfg.mtp_path:
        return ("unified", cfg.ds41_model, cfg.mtp_path)
    pytest.skip("No compatible speculative model + drafter pair configured via E2E_* env vars")


def _launch_spec_server(
    vx_bin: str,
    cfg: E2EConfig,
    *,
    kind: str,
    model_path: str,
    drafter_path: Optional[str],
    disable_drafter: bool = False,
    ctx: int = 4096,
    mode: Optional[str] = None,
) -> helpers.ServerProcess:
    env = _env_with_cuda(cfg)
    if kind == "dense":
        spec = helpers.build_vx_dense_serve_spec(
            vx_bin,
            vxd_bin=cfg.vxd_bin,
            model_path=model_path,
            drafter="none" if disable_drafter else drafter_path,
            ctx=ctx,
            max_slots=min(cfg.slots, 4),
            cors_allow_origin="*",
            env=env,
        )
    else:
        spec = helpers.build_vx_serve_spec(
            vx_bin,
            backend="gpu",
            model_path=model_path,
            drafter=None if disable_drafter else drafter_path,
            no_drafter=disable_drafter,
            ctx=ctx,
            slots=min(cfg.slots, 4),
            cors_allow_origin="*",
            mode=mode,
            env=env,
        )
    proc = helpers.ServerProcess(spec)
    proc.start(check_vram_device=cfg.gpu_device_index)
    return proc


def _load_sparkdash_json_guided_prompt(cfg: E2EConfig) -> Tuple[str, Dict[str, Any]]:
    candidates: List[Path] = []
    if cfg.sparkdash_dir:
        candidates.append(Path(cfg.sparkdash_dir) / "json_guided_c1.json")
    env_p = os.environ.get("E2E_SPARKDASH_JSON_GUIDED")
    if env_p:
        candidates.append(Path(env_p))
    for p in candidates:
        if p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            prompt = raw.get("prompt") or raw.get("messages", [{}])[-1].get("content", "")
            schema = raw.get("schema") or (
                (raw.get("response_format") or {}).get("json_schema") or {}
            ).get("schema")
            if isinstance(prompt, str) and prompt and isinstance(schema, dict):
                return prompt, schema
    return (
        "Describe merge sort in Python as a JSON object with language, algorithm, time_complexity, and stable.",
        FALLBACK_JSON_SCHEMA,
    )


@pytest.mark.live_gpu
@pytest.mark.spec_decode
def test_spec_tools_auto_keeps_drafter_active(vx_bin: str, e2e_cfg: E2EConfig) -> None:
    """VoltaXceed-Dense#9 regression gate: 5 `tools[]` + `tool_choice='auto'` must keep E[tau] > 2.0."""
    kind, model_path, drafter_path = _choose_spec_target(e2e_cfg)
    min_etau = float(os.environ.get("E2E_MIN_SPEC_ETAU_TOOLS", "2.0"))

    proc = _launch_spec_server(
        vx_bin, e2e_cfg, kind=kind, model_path=model_path, drafter_path=drafter_path, ctx=max(e2e_cfg.ctx, 4096)
    )
    try:
        client = proc.client()
        model_id = helpers.get_primary_model_id(client)

        sse = client.stream_sse(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a coding assistant. Answer directly in prose unless a tool call is needed.",
                    },
                    {
                        "role": "user",
                        "content": (
                            "Without calling any tool, write a clean Python binary_search function "
                            "with docstring and complexity analysis."
                        ),
                    },
                ],
                "tools": FIVE_AGENT_TOOLS,
                "tool_choice": "auto",
                "max_tokens": 160,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert sse.status == 200, f"Spec tools=auto request failed ({sse.status}): {sse.raw_body!r}"
        summary = helpers.collect_openai_chat_stream(sse)
        assert summary.done_received

        metrics_r = client.get("/metrics")
        metrics_txt = metrics_r.text if metrics_r.status == 200 else None
        etau = helpers.extract_spec_accept_length(metrics_txt, summary.usage)
        assert etau is not None, (
            f"Could not read E[tau] from /metrics or usage.vx.\nusage={summary.usage!r}\nmetrics={metrics_txt}"
        )
        assert etau > min_etau, (
            f"VoltaXceed-Dense#9 regression: E[tau]={etau:.2f} <= {min_etau:.2f} with tools[] + tool_choice='auto'!"
        )
    finally:
        proc.stop(check_vram_device=e2e_cfg.gpu_device_index)


@pytest.mark.live_gpu
@pytest.mark.spec_decode
def test_spec_grammar_guided_lossless_parity(vx_bin: str, e2e_cfg: E2EConfig) -> None:
    """Lossless T=0.0 parity: `--no-drafter` vs `DFlash2`/`MTP`/`DFly2.1` on strict JSON schema + stop."""
    kind, model_path, drafter_path = _choose_spec_target(e2e_cfg)
    prompt, schema = _load_sparkdash_json_guided_prompt(e2e_cfg)

    def _run_once(disable_drafter: bool) -> str:
        proc = _launch_spec_server(
            vx_bin,
            e2e_cfg,
            kind=kind,
            model_path=model_path,
            drafter_path=drafter_path,
            disable_drafter=disable_drafter,
            ctx=max(e2e_cfg.ctx, 4096),
            mode="lossless" if kind == "unified" else None,
        )
        try:
            client = proc.client()
            model_id = helpers.get_primary_model_id(client)
            r = client.post_json(
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "sparkdash_guided", "strict": True, "schema": schema},
                    },
                    "stop": ["\n\nEND_STOP"],
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "seed": 0,
                    "stream": False,
                },
            )
            assert r.status == 200, f"disable_drafter={disable_drafter} failed ({r.status}): {r.text}"
            text = (r.json()["choices"][0]["message"].get("content") or "").strip()
            parsed = json.loads(text)
            helpers.validate_json_schema(parsed, schema)
            return text
        finally:
            proc.stop(check_vram_device=e2e_cfg.gpu_device_index)

    baseline_text = _run_once(disable_drafter=True)
    spec_text = _run_once(disable_drafter=False)
    assert spec_text == baseline_text, (
        f"Grammar-guided speculative decode diverged from exact baseline!\n"
        f"baseline={baseline_text!r}\nspec={spec_text!r}"
    )


@pytest.mark.live_gpu
@pytest.mark.spec_decode
def test_spec_t07_sampling_with_penalties(vx_bin: str, e2e_cfg: E2EConfig) -> None:
    """T=0.7 + min_p + repetition/presence/frequency penalties under speculation + SSE + <think>."""
    kind, model_path, drafter_path = _choose_spec_target(e2e_cfg)
    proc = _launch_spec_server(
        vx_bin, e2e_cfg, kind=kind, model_path=model_path, drafter_path=drafter_path, ctx=max(e2e_cfg.ctx, 4096)
    )
    try:
        client = proc.client()
        model_id = helpers.get_primary_model_id(client)
        sse = client.stream_sse(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain how a hash map resolves collisions in 3 concise paragraphs.",
                    }
                ],
                "max_tokens": 180,
                "temperature": 0.7,
                "top_p": 0.9,
                "min_p": 0.05,
                "repetition_penalty": 1.08,
                "presence_penalty": 0.1,
                "frequency_penalty": 0.1,
                "seed": 2026,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert sse.status == 200, f"T=0.7 spec request failed ({sse.status}): {sse.raw_body!r}"
        summary = helpers.collect_openai_chat_stream(sse)
        assert summary.done_received
        assert (summary.content + summary.reasoning).strip()
        for tag in helpers.LEAKED_THINK_MARKERS:
            assert tag not in summary.content

        metrics_r = client.get("/metrics")
        etau = helpers.extract_spec_accept_length(
            metrics_r.text if metrics_r.status == 200 else None, summary.usage
        )
        assert etau is not None and etau > 1.2, f"Expected steady E[tau] > 1.2 at T=0.7+penalties, got {etau!r}"

        # P1-5 sanity check: /v1/responses accepts presence/frequency penalties cleanly too
        r_resp = client.post_json(
            "/v1/responses",
            {
                "model": model_id,
                "input": "Give two tips on GPU memory coalescing.",
                "max_output_tokens": 48,
                "temperature": 0.7,
                "presence_penalty": 0.2,
                "frequency_penalty": 0.2,
                "stream": False,
            },
        )
        assert r_resp.status == 200, f"/v1/responses with penalties failed ({r_resp.status}): {r_resp.text}"
    finally:
        proc.stop(check_vram_device=e2e_cfg.gpu_device_index)


@pytest.mark.live_gpu
@pytest.mark.spec_decode
def test_spec_multiturn_kv_reuse_after_reasoning_strip(vx_bin: str, e2e_cfg: E2EConfig) -> None:
    """VoltaXceed-Dense#10 regression gate: >2,200-token multi-turn KV survives reasoning strip under DFlash2."""
    kind, model_path, drafter_path = _choose_spec_target(e2e_cfg)
    proc = _launch_spec_server(
        vx_bin, e2e_cfg, kind=kind, model_path=model_path, drafter_path=drafter_path, ctx=max(e2e_cfg.ctx, 8192)
    )
    try:
        client = proc.client()
        model_id = helpers.get_primary_model_id(client)

        # Build >2,200-token prefix across 3 turns so DFlash2's 2048-token SWA ring is exceeded
        code_block = "\n".join(
            f"int compute_tile_{i}(const float* a, const float* b, int n) {{ return a[{i}%n] + b[{i}%n]; }}"
            for i in range(110)
        )
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": "You are a senior CUDA performance engineer."},
            {"role": "user", "content": f"Turn 1 context module:\n```cpp\n{code_block}\n```\nAcknowledge."},
        ]

        turn1_asst_idx = -1
        prompt_tokens_seen = 0
        for turn_no in range(1, 4):
            if turn_no > 1:
                messages.append(
                    {
                        "role": "user",
                        "content": f"Turn {turn_no}: Briefly note optimization idea #{turn_no} for tile_{turn_no}.",
                    }
                )
            r = client.post_json(
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": messages,
                    "max_tokens": 48,
                    "enable_thinking": False,
                    "temperature": 0.0,
                    "stream": False,
                },
            )
            assert r.status == 200, f"Multi-turn spec turn {turn_no} failed ({r.status}): {r.text}"
            body = r.json()
            prompt_tokens_seen = int(body["usage"]["prompt_tokens"])
            msg = body["choices"][0]["message"]
            asst: Dict[str, Any] = {"role": "assistant", "content": msg.get("content") or "Noted."}
            if msg.get("reasoning_content"):
                asst["reasoning_content"] = msg["reasoning_content"]
            elif turn_no == 1:
                asst["reasoning_content"] = "Detailed step-by-step analysis of tile memory access patterns. " * 6
            if turn_no == 1:
                turn1_asst_idx = len(messages)
            messages.append(asst)

        assert prompt_tokens_seen >= 2200, (
            f"Test precondition failed: expected >2,200 prompt tokens to cross 2048 SWA ring, got {prompt_tokens_seen}"
        )

        # Turn 4: Strip Turn 1's reasoning_content (simulating real agent/UI history compaction)
        stripped = [dict(m) for m in messages]
        stripped[turn1_asst_idx].pop("reasoning_content", None)
        stripped.append({"role": "user", "content": "Turn 4: Summarize the main memory bottleneck."})

        r4 = client.post_json(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": stripped,
                "max_tokens": 32,
                "temperature": 0.0,
                "stream": False,
            },
        )
        assert r4.status == 200, f"Turn 4 after reasoning strip failed ({r4.status}): {r4.text}"
        cached_4 = int((r4.json()["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        assert cached_4 > 0, (
            f"VoltaXceed-Dense#10 regression: Turn 4 (>2.2K ctx) collapsed cached_tokens to {cached_4} after reasoning strip!"
        )
    finally:
        proc.stop(check_vram_device=e2e_cfg.gpu_device_index)


@pytest.mark.live_gpu
@pytest.mark.spec_decode
def test_spec_midstream_cancel_kv_integrity(vx_bin: str, e2e_cfg: E2EConfig) -> None:
    """Cancelling a speculative stream mid-window must leave zero KV/drafter corruption on the next turn."""
    kind, model_path, drafter_path = _choose_spec_target(e2e_cfg)
    proc = _launch_spec_server(
        vx_bin, e2e_cfg, kind=kind, model_path=model_path, drafter_path=drafter_path, ctx=max(e2e_cfg.ctx, 4096)
    )
    try:
        client = proc.client()
        model_id = helpers.get_primary_model_id(client)

        ref_req = {
            "model": model_id,
            "messages": [{"role": "user", "content": "Compute the first 8 Fibonacci numbers separated by commas."}],
            "max_tokens": 48,
            "temperature": 0.0,
            "seed": 0,
            "stream": False,
        }
        r_ref = client.post_json("/v1/chat/completions", ref_req)
        assert r_ref.status == 200
        expected_text = r_ref.json()["choices"][0]["message"].get("content") or ""

        # Start long speculative stream and forcefully abort TCP mid-window
        status, _, _ = helpers.raw_http_sse_and_abort(
            proc.host,
            proc.port,
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Write 300 lines of Python comments about CUDA warps."}],
                "max_tokens": 512,
                "temperature": 0.0,
                "stream": True,
            },
            min_data_lines=4,
            hard_rst=True,
        )
        assert status == 200
        assert helpers.wait_for_zero_active_slots(client, timeout_s=5.0) == 0

        # Immediately replay deterministic reference request on the recovered slot
        r_after = client.post_json("/v1/chat/completions", ref_req)
        assert r_after.status == 200
        actual_text = r_after.json()["choices"][0]["message"].get("content") or ""
        assert actual_text == expected_text, (
            f"KV/DFlash state corrupted after mid-stream cancel!\n"
            f"expected={expected_text!r}\nactual={actual_text!r}"
        )
    finally:
        proc.stop(check_vram_device=e2e_cfg.gpu_device_index)


@pytest.mark.live_gpu
@pytest.mark.spec_decode
def test_unified_vx_serve_dense_vs_vx_dense_serve_parity(vx_bin: str, e2e_cfg: E2EConfig) -> None:
    """P0-1 gate: `vx serve <dense_model>` must match `vx dense serve` on DFlash2, KV reuse, and greedy output."""
    if not e2e_cfg.dense_model or not e2e_cfg.dflash_path:
        pytest.skip("Requires both E2E_DENSE_MODEL and E2E_DFLASH_PATH to compare `vx serve` vs `vx dense serve`")

    def _probe(kind: str) -> Tuple[str, int, Optional[float]]:
        proc = _launch_spec_server(
            vx_bin,
            e2e_cfg,
            kind=kind,
            model_path=e2e_cfg.dense_model,  # type: ignore[arg-type]
            drafter_path=e2e_cfg.dflash_path,
            ctx=max(e2e_cfg.ctx, 4096),
        )
        try:
            client = proc.client()
            model_id = helpers.get_primary_model_id(client)
            sys_prompt = "You are a precise code generator. " * 24
            r1 = client.post_json(
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "Write a 1-line Python lambda that squares x."},
                    ],
                    "max_tokens": 64,
                    "enable_thinking": False,
                    "temperature": 0.0,
                    "seed": 0,
                    "stream": False,
                },
            )
            assert r1.status == 200, f"{kind} turn 1 failed ({r1.status}): {r1.text}"
            b1 = r1.json()
            out1 = b1["choices"][0]["message"].get("content") or ""

            r2 = client.post_json(
                "/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "Write a 1-line Python lambda that squares x."},
                        {"role": "assistant", "content": out1 or "lambda x: x * x"},
                        {"role": "user", "content": "Now cube x."},
                    ],
                    "max_tokens": 48,
                    "enable_thinking": False,
                    "temperature": 0.0,
                    "seed": 0,
                    "stream": False,
                },
            )
            assert r2.status == 200
            cached_2 = int((r2.json()["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            metrics_r = client.get("/metrics")
            etau = helpers.extract_spec_accept_length(
                metrics_r.text if metrics_r.status == 200 else None, r2.json().get("usage")
            )
            return out1, cached_2, etau
        finally:
            proc.stop(check_vram_device=e2e_cfg.gpu_device_index)

    dense_out, dense_cached, dense_etau = _probe("dense")
    unified_out, unified_cached, unified_etau = _probe("unified")

    assert unified_out == dense_out, (
        f"P0-1 split-brain: `vx serve <dense>` output differed from `vx dense serve`!\n"
        f"dense={dense_out!r}\nunified={unified_out!r}"
    )
    assert unified_cached > 0 and dense_cached > 0, (
        f"P0-1 split-brain: missing KV prefix reuse (unified={unified_cached}, dense={dense_cached})"
    )
    assert unified_etau is not None and unified_etau > 1.5, (
        f"P0-1 split-brain: `vx serve <dense>` lost DFlash2 acceleration! unified E[tau]={unified_etau!r} vs dense={dense_etau!r}"
    )
