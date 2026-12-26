# SPDX-License-Identifier: MIT
"""Category 1: OpenAI Wire Contract E2E Tests (`/v1/models`, `/v1/chat/completions`, `/v1/responses`).

Runs parametrized across BOTH unified `vx serve` and dense `vx dense serve` (depending on lane).
All tests tagged `@pytest.mark.mock` execute cleanly on Lane A (CPU mock CI) as well as live GPU lanes.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

import pytest

import helpers
from conftest import ActiveServer, E2EConfig

USER_PROFILE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "active": {"type": "boolean"},
    },
    "required": ["name", "age", "active"],
    "additionalProperties": False,
}

WEATHER_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}

TIME_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_local_time",
        "description": "Get the local time for an IANA timezone.",
        "parameters": {
            "type": "object",
            "properties": {
                "timezone": {"type": "string"},
            },
            "required": ["timezone"],
            "additionalProperties": False,
        },
    },
}


@pytest.mark.mock
def test_models_list_and_get(server: ActiveServer) -> None:
    client = server.client()

    r_list = client.get("/v1/models")
    assert r_list.status == 200, f"GET /v1/models -> {r_list.status}: {r_list.text}\n{server.dump_diagnostics()}"
    body = r_list.json()
    assert body.get("object") == "list", f"Unexpected /v1/models object: {body!r}"
    data = body.get("data")
    assert isinstance(data, list) and len(data) >= 1, f"Empty model list: {body!r}"
    model_id = data[0]["id"]
    assert isinstance(model_id, str) and model_id

    r_get = client.get(f"/v1/models/{model_id}")
    assert r_get.status == 200, f"GET /v1/models/{model_id} -> {r_get.status}: {r_get.text}"
    item = r_get.json()
    assert item.get("id") == model_id
    assert item.get("object") == "model"

    r_404 = client.get("/v1/models/nonexistent-model-e2e-404")
    assert r_404.status == 404, f"Unknown model returned {r_404.status}, expected 404: {r_404.text}"
    err = r_404.json()
    assert "error" in err, f"404 body missing OpenAI error envelope: {err!r}"


@pytest.mark.mock
def test_nonstream_chat_completion(server: ActiveServer) -> None:
    client = server.client()
    payload = {
        "model": server.model_id,
        "messages": [{"role": "user", "content": "Reply briefly with hello."}],
        "max_tokens": 24,
        "temperature": 0.0,
        "stream": False,
    }
    r = client.post_json("/v1/chat/completions", payload)
    assert r.status == 200, f"Non-stream chat failed ({r.status}): {r.text}\n{server.dump_diagnostics()}"
    body = r.json()
    assert body.get("object") == "chat.completion"
    assert isinstance(body.get("id"), str) and body["id"]
    choices = body.get("choices")
    assert isinstance(choices, list) and len(choices) == 1
    msg = choices[0]["message"]
    assert msg.get("role") == "assistant"
    content = msg.get("content") or ""
    helpers.assert_zero_replacement_char(content, context="nonstream_content")
    assert choices[0].get("finish_reason") in ("stop", "length", "tool_calls")

    usage = body.get("usage")
    assert isinstance(usage, dict), f"Missing usage object: {body!r}"
    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] > 0
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]

    if helpers.has_openai_sdk():
        sdk = helpers.make_openai_sdk_client(server.base_url, server.api_key)
        resp = sdk.chat.completions.create(
            model=server.model_id,
            messages=[{"role": "user", "content": "Say hi."}],
            max_tokens=16,
            temperature=0.0,
        )
        assert resp.choices and resp.choices[0].message.role == "assistant"
        assert resp.usage is not None and resp.usage.prompt_tokens > 0


@pytest.mark.mock
def test_streaming_sse_and_include_usage(server: ActiveServer) -> None:
    client = server.client()
    payload = {
        "model": server.model_id,
        "messages": [{"role": "user", "content": "Count from 1 to 5."}],
        "max_tokens": 32,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    sse = client.stream_sse("/v1/chat/completions", payload)
    assert sse.status == 200, f"SSE stream failed ({sse.status}): {sse.raw_body!r}\n{server.dump_diagnostics()}"

    ctype = sse.header("content-type").lower()
    assert "text/event-stream" in ctype, f"Unexpected SSE Content-Type: {ctype!r}"
    assert "charset=utf-8" in ctype, f"SSE Content-Type missing charset=utf-8 (P1-6): {ctype!r}"
    assert sse.header("x-accel-buffering").lower() == "no", (
        f"SSE response missing X-Accel-Buffering: no (P1-6); headers={sse.headers!r}"
    )

    summary = helpers.collect_openai_chat_stream(sse)
    assert summary.done_received, "OpenAI SSE stream must end with `data: [DONE]`"
    assert len(summary.chunks) >= 2, f"Expected multiple SSE chunks, got {len(summary.chunks)}"
    for ch in summary.chunks:
        assert ch.get("object") == "chat.completion.chunk"

    # Dedicated final usage chunk must carry choices: [] and valid usage metrics
    usage_chunks = [c for c in summary.chunks if isinstance(c.get("usage"), dict)]
    assert usage_chunks, f"stream_options.include_usage=True did not emit a usage chunk: {summary.chunks[-3:]!r}"
    last_usage_chunk = usage_chunks[-1]
    assert last_usage_chunk.get("choices") == [], (
        f"Final usage chunk should have choices == [], got {last_usage_chunk.get('choices')!r}"
    )
    usage = last_usage_chunk["usage"]
    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] > 0
    details = usage.get("prompt_tokens_details") or {}
    assert int(details.get("cached_tokens", 0)) >= 0

    if helpers.has_openai_sdk():
        sdk = helpers.make_openai_sdk_client(server.base_url, server.api_key)
        stream = sdk.chat.completions.create(
            model=server.model_id,
            messages=[{"role": "user", "content": "Say hello."}],
            max_tokens=20,
            temperature=0.0,
            stream=True,
            stream_options={"include_usage": True},
        )
        seen_usage = None
        parts: List[str] = []
        for chunk in stream:
            if chunk.usage is not None:
                seen_usage = chunk.usage
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                tok = chunk.choices[0].delta.content
                helpers.assert_zero_replacement_char(tok, context="openai_sdk_stream_chunk")
                parts.append(tok)
        assert seen_usage is not None and seen_usage.prompt_tokens > 0 and seen_usage.completion_tokens > 0
        helpers.assert_zero_replacement_char("".join(parts), context="openai_sdk_stream_concat")


@pytest.mark.mock
def test_utf8_korean_cjk_emoji_boundary_safety(server: ActiveServer) -> None:
    client = server.client()
    prompt = (
        "Repeat this exact multilingual line verbatim without translating: "
        "한글 스트리밍 검증 🚀✨ | 日本語テスト | 简体中文流式输出 🔥🧠"
    )
    sse = client.stream_sse(
        "/v1/chat/completions",
        {
            "model": server.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 64,
            "temperature": 0.0,
            "stream": True,
        },
    )
    assert sse.status == 200, f"Multilingual SSE failed ({sse.status}): {sse.raw_body!r}"
    # collect_openai_chat_stream validates strict UTF-8 and zero U+FFFD on EVERY SSE line & delta
    summary = helpers.collect_openai_chat_stream(sse)
    assert summary.done_received
    if not server.is_mock:
        combined = summary.content + summary.reasoning
        assert combined.strip(), "Live model returned empty multilingual output"
        assert helpers.contains_non_ascii_multibyte(combined), (
            f"Expected Korean/CJK/emoji multibyte output on live GPU, got: {combined!r}"
        )


@pytest.mark.mock
def test_stop_sequences_stream_and_nonstream(server: ActiveServer) -> None:
    client = server.client()
    if server.is_mock:
        # On deterministic mock backend, probe a 32-token T=0 sample and slice an internal
        # substring as our stop sequence so the stop filter is deterministically triggered!
        probe_prompt = "Deterministic stop-sequence probe input 12345"
        probe = client.post_json(
            "/v1/chat/completions",
            {
                "model": server.model_id,
                "messages": [{"role": "user", "content": probe_prompt}],
                "max_tokens": 40,
                "temperature": 0.0,
                "seed": 7,
                "stream": False,
            },
        )
        assert probe.status == 200, f"Probe failed: {probe.text}"
        base_text = probe.json()["choices"][0]["message"].get("content") or ""
        if len(base_text) >= 10:
            stop_seq = base_text[4:8]
            stops = [stop_seq, "\n\n---"]
        else:
            stop_seq = "STOP_HERE"
            stops = ["STOP_HERE", "\n\n---"]
        messages = [{"role": "user", "content": probe_prompt}]
    else:
        stop_seq = "STOP_HERE"
        stops = ["STOP_HERE", "\n\n---"]
        messages = [
            {
                "role": "user",
                "content": "Output the exact string: ALPHA BETA STOP_HERE GAMMA DELTA",
            }
        ]

    # Non-streaming check
    r_ns = client.post_json(
        "/v1/chat/completions",
        {
            "model": server.model_id,
            "messages": messages,
            "max_tokens": 64,
            "temperature": 0.0,
            "seed": 7,
            "stop": stops,
            "stream": False,
        },
    )
    assert r_ns.status == 200, f"Non-stream stop test failed ({r_ns.status}): {r_ns.text}"
    ch_ns = r_ns.json()["choices"][0]
    text_ns = ch_ns["message"].get("content") or ""
    for s in stops:
        assert s not in text_ns, f"Stop sequence {s!r} leaked into non-stream content: {text_ns!r}"
    if stop_seq != "STOP_HERE" or not server.is_mock:
        assert ch_ns.get("finish_reason") == "stop", (
            f"Expected finish_reason='stop' when stop triggered, got {ch_ns.get('finish_reason')!r} (text={text_ns!r})"
        )

    # Streaming check
    sse = client.stream_sse(
        "/v1/chat/completions",
        {
            "model": server.model_id,
            "messages": messages,
            "max_tokens": 64,
            "temperature": 0.0,
            "seed": 7,
            "stop": stops,
            "stream": True,
        },
    )
    assert sse.status == 200, f"Stream stop test failed ({sse.status}): {sse.raw_body!r}"
    summary = helpers.collect_openai_chat_stream(sse)
    assert summary.done_received
    for s in stops:
        assert s not in summary.content, f"Stop sequence {s!r} leaked into SSE content: {summary.content!r}"
    if stop_seq != "STOP_HERE" or not server.is_mock:
        assert summary.finish_reason == "stop", (
            f"Expected streaming finish_reason='stop', got {summary.finish_reason!r}"
        )


@pytest.mark.mock
def test_multiturn_kv_prefix_reuse_and_reasoning_strip(server: ActiveServer) -> None:
    client = server.client()
    sys_msg = {
        "role": "system",
        "content": (
            "You are a concise systems engineering assistant helping review C++20 and CUDA kernels. "
            + ("Context specification line for stable prefix caching. " * 24)
        ),
    }
    messages: List[Dict[str, Any]] = [sys_msg]
    cached_counts: List[int] = []

    turns = [
        "Turn 1: Summarize warp shuffle reduction in one sentence.",
        "Turn 2: Mention shared memory bank conflict avoidance in one sentence.",
        "Turn 3: Explain async copy cp.async in one sentence.",
        "Turn 4: Explain KV cache quantization tradeoffs in one sentence.",
        "Turn 5: Summarize roofline bandwidth bound vs compute bound in one sentence.",
    ]

    first_assistant_idx: Optional[int] = None
    for idx, user_text in enumerate(turns):
        messages.append({"role": "user", "content": user_text})
        r = client.post_json(
            "/v1/chat/completions",
            {
                "model": server.model_id,
                "messages": messages,
                "max_tokens": 24,
                "temperature": 0.0,
                "stream": False,
            },
        )
        assert r.status == 200, f"Turn {idx + 1} failed ({r.status}): {r.text}"
        body = r.json()
        usage = body["usage"]
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        cached_counts.append(cached)
        msg = body["choices"][0]["message"]
        assistant_entry: Dict[str, Any] = {"role": "assistant", "content": msg.get("content") or "ok"}
        if msg.get("reasoning_content"):
            assistant_entry["reasoning_content"] = msg["reasoning_content"]
        elif idx == 0:
            # Synthesize reasoning_content on Turn 1 to exercise VoltaXceed-Dense#10 rollback
            assistant_entry["reasoning_content"] = "Internal step-by-step analysis of warp reduction."
        if first_assistant_idx is None:
            first_assistant_idx = len(messages)
        messages.append(assistant_entry)

    # Turns 2..5 must reuse cached KV prefix tokens
    assert any(c > 0 for c in cached_counts[1:]), (
        f"Expected cached_tokens > 0 on multi-turn prefix reuse; got {cached_counts}"
    )

    # Regression gate for VoltaXceed-Dense#10: strip historical reasoning_content from Turn 1
    assert first_assistant_idx is not None
    stripped_messages = [dict(m) for m in messages]
    stripped_messages[first_assistant_idx].pop("reasoning_content", None)
    stripped_messages.append({"role": "user", "content": "Turn 6: Acknowledge the stripped history."})

    r_strip = client.post_json(
        "/v1/chat/completions",
        {
            "model": server.model_id,
            "messages": stripped_messages,
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": False,
        },
    )
    assert r_strip.status == 200, f"Reasoning-strip turn failed ({r_strip.status}): {r_strip.text}"
    strip_cached = int((r_strip.json()["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    assert strip_cached > 0, (
        "VoltaXceed-Dense#10 regression: stripping prior turn reasoning_content collapsed cached_tokens to 0!"
    )


@pytest.mark.mock
def test_json_object_and_strict_json_schema(server: ActiveServer) -> None:
    client = server.client()

    # 1) json_object (non-streaming)
    r_obj = client.post_json(
        "/v1/chat/completions",
        {
            "model": server.model_id,
            "messages": [{"role": "user", "content": "Return a JSON object with key status."}],
            "response_format": {"type": "json_object"},
            "max_tokens": 512 if server.is_mock else 64,
            "temperature": 0.0,
            "stream": False,
        },
    )
    assert r_obj.status == 200, f"json_object failed ({r_obj.status}): {r_obj.text}"
    obj_txt = (r_obj.json()["choices"][0]["message"].get("content") or "").strip()
    parsed_obj = json.loads(obj_txt)
    assert isinstance(parsed_obj, dict), f"json_object did not return JSON object: {obj_txt!r}"

    # 2) strict json_schema (non-streaming + streaming)
    schema_payload = {
        "model": server.model_id,
        "messages": [
            {
                "role": "user",
                "content": "Return a JSON user profile for Ada, age 36, active true.",
            }
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "user_profile",
                "strict": True,
                "schema": USER_PROFILE_SCHEMA,
            },
        },
        "max_tokens": 512 if server.is_mock else 96,
        "temperature": 0.0,
    }

    r_ns = client.post_json("/v1/chat/completions", {**schema_payload, "stream": False})
    assert r_ns.status == 200, f"strict json_schema non-stream failed ({r_ns.status}): {r_ns.text}"
    ns_txt = (r_ns.json()["choices"][0]["message"].get("content") or "").strip()
    ns_parsed = json.loads(ns_txt)
    helpers.validate_json_schema(ns_parsed, USER_PROFILE_SCHEMA)

    sse = client.stream_sse("/v1/chat/completions", {**schema_payload, "stream": True})
    assert sse.status == 200, f"strict json_schema stream failed ({sse.status}): {sse.raw_body!r}"
    summary = helpers.collect_openai_chat_stream(sse)
    assert summary.done_received
    st_parsed = json.loads(summary.content.strip())
    helpers.validate_json_schema(st_parsed, USER_PROFILE_SCHEMA)


@pytest.mark.mock
def test_single_and_parallel_tool_calls(server: ActiveServer) -> None:
    client = server.client()

    # Forced single tool call via explicit function tool_choice (stream + non-stream)
    single_req = {
        "model": server.model_id,
        "messages": [{"role": "user", "content": "What is the weather in Seoul in celsius?"}],
        "tools": [WEATHER_TOOL],
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        "max_tokens": 512 if server.is_mock else 256,
        "temperature": 0.0,
    }
    r_ns = client.post_json("/v1/chat/completions", {**single_req, "stream": False})
    assert r_ns.status == 200, f"Single tool_call non-stream failed ({r_ns.status}): {r_ns.text}"
    ch_ns = r_ns.json()["choices"][0]
    tcs_ns = ch_ns["message"].get("tool_calls") or []
    assert len(tcs_ns) >= 1, f"Expected tool_calls on forced tool_choice, got: {ch_ns!r}"
    assert tcs_ns[0]["type"] == "function"
    assert tcs_ns[0]["id"]
    assert tcs_ns[0]["function"]["name"] == "get_weather"
    parsed_args = json.loads(tcs_ns[0]["function"]["arguments"])
    assert isinstance(parsed_args, dict)
    if ch_ns.get("finish_reason") != "length":
        assert ch_ns.get("finish_reason") == "tool_calls"

    sse = client.stream_sse("/v1/chat/completions", {**single_req, "stream": True})
    assert sse.status == 200, f"Single tool_call stream failed ({sse.status}): {sse.raw_body!r}"
    summary = helpers.collect_openai_chat_stream(sse)
    assert summary.done_received
    assert summary.tool_calls, f"Streaming forced tool_choice emitted no delta.tool_calls: {summary.chunks[-4:]!r}"
    tc0 = summary.tool_calls[min(summary.tool_calls)]
    assert tc0["id"], f"Missing tool_call id in SSE delta: {tc0!r}"
    assert tc0["type"] == "function"
    assert tc0["name"] == "get_weather"
    assert isinstance(json.loads(tc0["arguments"]), dict)

    # Parallel tool calls (`parallel_tool_calls=True` vs `False`) + `tool_choice="auto"`
    for parallel_flag in (True, False):
        par_req = {
            "model": server.model_id,
            "messages": [
                {
                    "role": "user",
                    "content": "Call BOTH get_weather for Tokyo and get_local_time for Asia/Tokyo.",
                }
            ],
            "tools": [WEATHER_TOOL, TIME_TOOL],
            "tool_choice": "auto" if not server.is_mock else "required",
            "parallel_tool_calls": parallel_flag,
            "max_tokens": 128,
            "temperature": 0.0,
            "stream": True,
        }
        sse_par = client.stream_sse("/v1/chat/completions", par_req)
        assert sse_par.status == 200, f"parallel_tool_calls={parallel_flag} failed ({sse_par.status})"
        par_sum = helpers.collect_openai_chat_stream(sse_par)
        assert par_sum.done_received
        for tc in par_sum.tool_calls.values():
            assert tc["id"] and tc["type"] == "function"
            assert tc["name"] in ("get_weather", "get_local_time")
            assert isinstance(json.loads(tc["arguments"]), dict)
        if not parallel_flag and par_sum.tool_calls:
            assert len(par_sum.tool_calls) == 1, (
                f"parallel_tool_calls=False emitted {len(par_sum.tool_calls)} tool calls"
            )


@pytest.mark.live_gpu
def test_deepseek_dsml_tool_calls(e2e_cfg: E2EConfig, server: ActiveServer) -> None:
    """P1-2 gate: DeepSeek-V4.1 `<｜DSML｜calls>` must parse into structured `tool_calls`."""
    is_ds41 = (
        (bool(e2e_cfg.ds41_model) and server.model_path == e2e_cfg.ds41_model)
        or "ds41" in server.model_id.lower()
        or "deepseek" in server.model_id.lower()
        or "ds41" in server.family_hint.lower()
        or "deepseek" in server.family_hint.lower()
    )
    if not is_ds41:
        pytest.skip("DeepSeek-V4.1 DSML test only runs when the active server is serving a DS4.1 checkpoint")

    client = server.client()
    sse = client.stream_sse(
        "/v1/chat/completions",
        {
            "model": server.model_id,
            "messages": [{"role": "user", "content": "Check the weather in Busan using get_weather."}],
            "tools": [WEATHER_TOOL],
            "tool_choice": "auto",
            "max_tokens": 160,
            "temperature": 0.0,
            "stream": True,
        },
    )
    assert sse.status == 200
    summary = helpers.collect_openai_chat_stream(sse)
    for marker in helpers.LEAKED_DSML_MARKERS:
        assert marker not in summary.content, f"Raw DSML XML leaked into content (P1-2): {summary.content!r}"
    assert summary.tool_calls, f"DS4.1 failed to emit structured tool_calls: content={summary.content!r}"


@pytest.mark.mock
def test_reasoning_content_separation(server: ActiveServer) -> None:
    client = server.client()
    sse = client.stream_sse(
        "/v1/chat/completions",
        {
            "model": server.model_id,
            "messages": [{"role": "user", "content": "Compute 17 * 23 step by step, then state the final number."}],
            "max_tokens": 128,
            "temperature": 0.0,
            "stream": True,
        },
    )
    assert sse.status == 200, f"Reasoning separation request failed ({sse.status}): {sse.raw_body!r}"
    summary = helpers.collect_openai_chat_stream(sse)
    assert summary.done_received
    for tag in helpers.LEAKED_THINK_MARKERS:
        assert tag not in summary.content, (
            f"Reasoning tag {tag!r} leaked into OpenAI `content`: {summary.content!r}"
        )


@pytest.mark.mock
def test_developer_role_and_max_completion_tokens(server: ActiveServer) -> None:
    """P1-1 gate: `role: developer` must be normalized/honored and `max_completion_tokens` respected."""
    client = server.client()
    r = client.post_json(
        "/v1/chat/completions",
        {
            "model": server.model_id,
            "messages": [
                {"role": "developer", "content": "Always reply with the exact single word PINEAPPLE."},
                {"role": "user", "content": "Say hello."},
            ],
            "max_completion_tokens": 16,
            "enable_thinking": False,
            "temperature": 0.0,
            "stream": False,
        },
    )
    assert r.status == 200, f"developer role / max_completion_tokens failed ({r.status}): {r.text}"
    body = r.json()
    assert body["usage"]["completion_tokens"] <= 16, (
        f"Server exceeded max_completion_tokens=16: {body['usage']!r}"
    )
    if not server.is_mock:
        txt = (body["choices"][0]["message"].get("content") or "").strip().upper()
        assert "PINEAPPLE" in txt, (
            f"P1-1 regression: developer role instruction was ignored on live model: {txt!r}"
        )


@pytest.mark.mock
def test_sampler_matrix_and_validation(server: ActiveServer) -> None:
    client = server.client()

    # 1) Greedy determinism with explicit seed
    det_req = {
        "model": server.model_id,
        "messages": [{"role": "user", "content": "Determinism seed check."}],
        "max_tokens": 20,
        "temperature": 0.0,
        "seed": 12345,
        "stream": False,
    }
    r1 = client.post_json("/v1/chat/completions", det_req)
    r2 = client.post_json("/v1/chat/completions", det_req)
    assert r1.status == 200 and r2.status == 200
    assert r1.json()["choices"][0]["message"]["content"] == r2.json()["choices"][0]["message"]["content"]

    # 2) Full SillyTavern/roleplay sampler matrix
    r_mat = client.post_json(
        "/v1/chat/completions",
        {
            "model": server.model_id,
            "messages": [{"role": "user", "content": "Write two short words."}],
            "max_tokens": 24,
            "temperature": 0.7,
            "top_p": 0.9,
            "min_p": 0.05,
            "top_k": 40,
            "repeat_penalty": 1.1,
            "presence_penalty": 0.2,
            "frequency_penalty": 0.2,
            "seed": 42,
            "stream": False,
        },
    )
    assert r_mat.status == 200, f"Sampler matrix rejected ({r_mat.status}): {r_mat.text}"
    helpers.assert_zero_replacement_char(
        r_mat.json()["choices"][0]["message"].get("content") or "",
        context="sampler_matrix",
    )

    # 3) Out-of-range invalid sampler parameters must fail-closed with HTTP 400 JSON
    invalid_cases = [
        {"temperature": -0.5},
        {"top_p": 2.5},
        {"max_tokens": -10},
    ]
    for bad in invalid_cases:
        r_bad = client.post_json(
            "/v1/chat/completions",
            {
                "model": server.model_id,
                "messages": [{"role": "user", "content": "hi"}],
                **bad,
            },
        )
        assert r_bad.status == 400, f"Invalid sampler {bad!r} returned {r_bad.status}, expected 400: {r_bad.text}"
        assert "error" in r_bad.json()


@pytest.mark.mock
def test_midstream_tcp_abort_slot_recovery(server: ActiveServer) -> None:
    hdrs: Dict[str, str] = {}
    if server.api_key:
        hdrs["Authorization"] = f"Bearer {server.api_key}"

    status, _, partial = helpers.raw_http_sse_and_abort(
        server.host,
        server.port,
        "/v1/chat/completions",
        {
            "model": server.model_id,
            "messages": [{"role": "user", "content": "Write a long numbered list from 1 to 500."}],
            "max_tokens": 512,
            "temperature": 0.0,
            "stream": True,
        },
        headers=hdrs,
        min_data_lines=3,
        hard_rst=True,
    )
    assert status == 200, f"Abortable SSE request did not start streaming: HTTP {status}"
    assert len(partial) >= 1, "Expected at least one SSE frame before mid-stream TCP abort"

    client = server.client()
    active_after = helpers.wait_for_zero_active_slots(client, timeout_s=5.0)
    assert active_after == 0, (
        f"Stuck slot after mid-stream TCP abort: active_slots={active_after}\n{server.dump_diagnostics()}"
    )

    # Follow-up request must succeed cleanly
    r_ok = client.post_json(
        "/v1/chat/completions",
        {
            "model": server.model_id,
            "messages": [{"role": "user", "content": "Ping after abort."}],
            "max_tokens": 12,
            "temperature": 0.0,
            "stream": False,
        },
    )
    assert r_ok.status == 200, f"Post-abort request failed ({r_ok.status}): {r_ok.text}"


@pytest.mark.mock
def test_concurrent_multi_client_burst(server: ActiveServer) -> None:
    burst_n = 8

    def _one_stream(idx: int) -> helpers.OpenAIStreamSummary:
        client = server.client(timeout_s=90.0)
        sse = client.stream_sse(
            "/v1/chat/completions",
            {
                "model": server.model_id,
                "messages": [{"role": "user", "content": f"Burst client #{idx}: reply briefly."}],
                "max_tokens": 24,
                "temperature": 0.0,
                "stream": True,
            },
        )
        assert sse.status == 200, f"Burst client {idx} failed with HTTP {sse.status}: {sse.raw_body!r}"
        summary = helpers.collect_openai_chat_stream(sse)
        assert summary.done_received, f"Burst client {idx} missing [DONE]"
        return summary

    summaries = helpers.run_concurrent_requests(_one_stream, burst_n)
    assert len(summaries) == burst_n
    ids = {s.chunks[0].get("id") for s in summaries if s.chunks and s.chunks[0].get("id")}
    assert len(ids) == burst_n, f"Concurrent burst produced duplicate completion IDs: {ids!r}"

    # Also exercise httpx.AsyncClient when installed
    if helpers.has_httpx():
        import httpx  # type: ignore

        async def _async_burst() -> List[int]:
            hdrs = {"Authorization": f"Bearer {server.api_key}"} if server.api_key else {}
            async with httpx.AsyncClient(base_url=server.base_url, headers=hdrs, timeout=60.0) as ac:
                async def _req(i: int) -> int:
                    resp = await ac.post(
                        "/v1/chat/completions",
                        json={
                            "model": server.model_id,
                            "messages": [{"role": "user", "content": f"Async burst {i}"}],
                            "max_tokens": 12,
                            "temperature": 0.0,
                            "stream": False,
                        },
                    )
                    return resp.status_code

                return list(await asyncio.gather(*(_req(i) for i in range(4))))

        statuses = asyncio.run(_async_burst())
        assert statuses == [200, 200, 200, 200], f"httpx AsyncClient burst failed: {statuses}"


@pytest.mark.mock
@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "stream"])
def test_overcontext_http400_stream_and_nonstream(server: ActiveServer, stream: bool) -> None:
    """P0-3 & P0-4 gate: over-context MUST return HTTP 400 JSON (never HTTP 200 SSE or HTTP 500)."""
    client = server.client()
    # Overshoot max_context cleanly (~4+ bytes/token -> ctx * 8 chars guarantees overflow on any vocab)
    huge_text = ("overflow_context_token " * max(server.max_context, 2048))
    payload = {
        "model": server.model_id,
        "messages": [{"role": "user", "content": huge_text}],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": stream,
    }
    if stream:
        sse = client.stream_sse("/v1/chat/completions", payload)
        assert sse.status == 400, (
            f"P0-3/P0-4 regression: streaming over-context returned HTTP {sse.status} instead of 400! "
            f"raw={sse.raw_body[:300]!r}"
        )
        err = sse.json_body_on_error()
        assert isinstance(err, dict) and "error" in err, f"Over-context 400 missing JSON error: {sse.raw_body!r}"
    else:
        r = client.post_json("/v1/chat/completions", payload)
        assert r.status == 400, (
            f"P0-3/P0-4 regression: non-streaming over-context returned HTTP {r.status} instead of 400: {r.text[:300]}"
        )
        assert "error" in r.json()


@pytest.mark.mock
def test_responses_api_codex_contract(server: ActiveServer) -> None:
    """Codex CLI `/v1/responses` contract: non-stream, SSE, previous_response_id, GET/DELETE, alias (P1-4), 400 (P0-4)."""
    client = server.client()

    # 1) Non-streaming create with alias model name (P1-4 gate in single-model mode)
    r_create = client.post_json(
        "/v1/responses",
        {
            "model": "codex-default-alias",
            "instructions": "You are a concise coding assistant.",
            "input": "Say hello in two words.",
            "max_output_tokens": 24,
            "temperature": 0.0,
            "store": True,
            "stream": False,
        },
    )
    assert r_create.status == 200, (
        f"POST /v1/responses (alias model, P1-4) failed ({r_create.status}): {r_create.text}"
    )
    created = r_create.json()
    resp_id = created.get("id")
    assert isinstance(resp_id, str) and resp_id, f"Missing response id: {created!r}"
    assert created.get("status") in ("completed", "incomplete")
    assert isinstance(created.get("output"), list)

    # 2) GET /v1/responses/{id}
    r_get = client.get(f"/v1/responses/{resp_id}")
    assert r_get.status == 200, f"GET /v1/responses/{resp_id} failed ({r_get.status}): {r_get.text}"
    assert r_get.json().get("id") == resp_id

    # 3) Streaming continuation via previous_response_id + tools
    sse = client.stream_sse(
        "/v1/responses",
        {
            "model": server.model_id,
            "previous_response_id": resp_id,
            "input": "Follow up briefly.",
            "tools": [
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Weather lookup",
                    "parameters": WEATHER_TOOL["function"]["parameters"],
                }
            ],
            "max_output_tokens": 24,
            "temperature": 0.0,
            "stream": True,
        },
    )
    assert sse.status == 200, f"Streaming /v1/responses failed ({sse.status}): {sse.raw_body!r}"
    ev_types = [ev.event or ev.json().get("type") for ev in sse.events]
    assert "response.created" in ev_types, f"Missing response.created event: {ev_types}"
    assert any(t in ("response.completed", "response.incomplete") for t in ev_types), (
        f"Missing terminal response.completed/incomplete event: {ev_types}"
    )

    # 4) DELETE /v1/responses/{id} -> subsequent GET returns 404
    r_del = client.delete(f"/v1/responses/{resp_id}")
    assert r_del.status == 200, f"DELETE /v1/responses/{resp_id} failed ({r_del.status}): {r_del.text}"
    r_after = client.get(f"/v1/responses/{resp_id}")
    assert r_after.status == 404, f"Deleted response still accessible ({r_after.status})"

    # 5) Over-context on /v1/responses must return HTTP 400 (not 500 — P0-4)
    huge_input = "overflow_responses_token " * max(server.max_context, 2048)
    r_ov = client.post_json(
        "/v1/responses",
        {
            "model": server.model_id,
            "input": huge_input,
            "max_output_tokens": 16,
            "stream": False,
        },
    )
    assert r_ov.status == 400, (
        f"P0-4 regression: /v1/responses over-context returned HTTP {r_ov.status} instead of 400: {r_ov.text[:300]}"
    )
