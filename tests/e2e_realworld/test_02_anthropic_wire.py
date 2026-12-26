# SPDX-License-Identifier: MIT
"""Category 2: Anthropic `/v1/messages` & `/v1/messages/count_tokens` (Claude Code Wire Contract).

Validates the full Claude Code SSE state machine, non-zero streaming `input_tokens` (P0-5),
`cache_control` / `cache_read_input_tokens`, `tool_use` + `tool_result` (including `is_error`,
image content block, and ordering — P1-3), `stop_sequence` (P1-3), unknown content block
tolerance (P1-3), over-context HTTP 400 Anthropic error JSON (P0-3 & P0-4), aborted SSE clean
close, and `/v1/messages/count_tokens`.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

import helpers
from conftest import ActiveServer

ANTHROPIC_HEADERS = {"anthropic-version": "2023-06-01"}

ANTHROPIC_READ_TOOL: Dict[str, Any] = {
    "name": "read_file",
    "description": "Read a file from disk by relative path.",
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
        },
        "required": ["path"],
    },
}


@pytest.mark.mock
def test_messages_streaming_sse_state_machine(server: ActiveServer) -> None:
    client = server.client()
    sse = client.stream_sse(
        "/v1/messages",
        {
            "model": server.model_id,
            "max_tokens": 32,
            "temperature": 0.0,
            "stream": True,
            "messages": [{"role": "user", "content": "Say hello in Korean: 안녕하세요 🚀"}],
        },
        headers=ANTHROPIC_HEADERS,
    )
    assert sse.status == 200, f"POST /v1/messages SSE failed ({sse.status}): {sse.raw_body!r}\n{server.dump_diagnostics()}"
    ctype = sse.header("content-type").lower()
    assert "text/event-stream" in ctype, f"Unexpected Anthropic SSE Content-Type: {ctype!r}"

    summary = helpers.parse_and_validate_anthropic_stream(sse)
    assert summary.saw_message_stop
    assert summary.stop_reason in ("end_turn", "max_tokens", "stop_sequence", "tool_use")
    helpers.assert_zero_replacement_char(summary.text, context="anthropic_stream_text")
    helpers.assert_zero_replacement_char(summary.thinking, context="anthropic_stream_thinking")

    # Official Anthropic Python SDK streaming check when installed
    if helpers.has_anthropic_sdk():
        sdk = helpers.make_anthropic_sdk_client(server.base_url, server.api_key)
        collected: List[str] = []
        with sdk.messages.stream(
            model=server.model_id,
            max_tokens=24,
            temperature=0.0,
            messages=[{"role": "user", "content": "Say hi."}],
        ) as stream:
            for chunk in stream.text_stream:
                helpers.assert_zero_replacement_char(chunk, context="anthropic_sdk_text_stream")
                collected.append(chunk)
            final_msg = stream.get_final_message()
            assert final_msg.usage.input_tokens > 0
            assert final_msg.usage.output_tokens > 0


@pytest.mark.mock
def test_messages_stream_input_tokens_nonzero_and_cache_control(server: ActiveServer) -> None:
    """P0-5 gate: `message_start.message.usage.input_tokens` MUST be > 0, plus cache_control reuse."""
    client = server.client()
    shared_system = [
        {
            "type": "text",
            "text": "You are Claude Code assisting with CUDAXceed C++ development. " * 20,
            "cache_control": {"type": "ephemeral"},
        }
    ]
    tool_with_cache = {
        **ANTHROPIC_READ_TOOL,
        "cache_control": {"type": "ephemeral"},
    }

    # Turn 1
    turn1_msgs: List[Dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Turn 1: Acknowledge the project context briefly.",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
    ]
    sse1 = client.stream_sse(
        "/v1/messages",
        {
            "model": server.model_id,
            "max_tokens": 24,
            "temperature": 0.0,
            "system": shared_system,
            "tools": [tool_with_cache],
            "messages": turn1_msgs,
            "stream": True,
        },
        headers=ANTHROPIC_HEADERS,
    )
    assert sse1.status == 200, f"Anthropic turn 1 failed ({sse1.status}): {sse1.raw_body!r}"
    s1 = helpers.parse_and_validate_anthropic_stream(sse1)
    assert s1.message_start is not None
    in_tok_1 = int(s1.message_start["message"]["usage"]["input_tokens"])
    assert in_tok_1 > 0, (
        f"P0-5 regression: Anthropic SSE message_start reported input_tokens={in_tok_1} (must be > 0)!"
    )

    # Turn 2 reusing prefix
    turn2_msgs = turn1_msgs + [
        {"role": "assistant", "content": [{"type": "text", "text": s1.text or "Acknowledged."}]},
        {"role": "user", "content": "Turn 2: Continue from cached prefix."},
    ]
    sse2 = client.stream_sse(
        "/v1/messages",
        {
            "model": server.model_id,
            "max_tokens": 24,
            "temperature": 0.0,
            "system": shared_system,
            "tools": [tool_with_cache],
            "messages": turn2_msgs,
            "stream": True,
        },
        headers=ANTHROPIC_HEADERS,
    )
    assert sse2.status == 200, f"Anthropic turn 2 failed ({sse2.status}): {sse2.raw_body!r}"
    s2 = helpers.parse_and_validate_anthropic_stream(sse2)
    assert s2.message_start is not None and s2.message_delta is not None
    start_u = s2.message_start["message"]["usage"]
    delta_u = s2.message_delta.get("usage") or {}
    assert int(start_u["input_tokens"]) > 0
    cache_read = int(start_u.get("cache_read_input_tokens", 0)) or int(delta_u.get("cache_read_input_tokens", 0))
    assert cache_read > 0, (
        f"Expected cache_read_input_tokens > 0 on turn 2 prefix reuse; start_usage={start_u!r}, delta_usage={delta_u!r}"
    )


@pytest.mark.mock
def test_messages_nonstream_and_thinking_block(server: ActiveServer) -> None:
    client = server.client()
    r = client.post_json(
        "/v1/messages",
        {
            "model": server.model_id,
            "max_tokens": 64,
            "temperature": 0.0,
            "thinking": {"type": "enabled", "budget_tokens": 32},
            "messages": [{"role": "user", "content": "What is 19 + 23?"}],
            "stream": False,
        },
        headers=ANTHROPIC_HEADERS,
    )
    assert r.status == 200, f"Non-stream /v1/messages failed ({r.status}): {r.text}"
    body = r.json()
    assert body.get("type") == "message"
    assert body.get("role") == "assistant"
    assert isinstance(body.get("content"), list)
    assert body["usage"]["input_tokens"] > 0
    assert body["usage"]["output_tokens"] > 0

    for blk in body["content"]:
        if blk.get("type") == "thinking":
            assert isinstance(blk.get("thinking"), str)
            helpers.assert_zero_replacement_char(blk["thinking"], context="anthropic_thinking_block")
            if "signature" in blk:
                assert isinstance(blk["signature"], str)
        elif blk.get("type") == "text":
            assert isinstance(blk.get("text"), str)
            helpers.assert_zero_replacement_char(blk["text"], context="anthropic_text_block")


@pytest.mark.mock
def test_messages_tool_use_and_tool_result_roundtrip(server: ActiveServer) -> None:
    """P1-3 gate: `tool_use` -> `tool_result` with `is_error`, optional image block, and user text ordering."""
    client = server.client()

    # Step 1: Request tool call
    r1 = client.post_json(
        "/v1/messages",
        {
            "model": server.model_id,
            "max_tokens": 96,
            "temperature": 0.0,
            "tools": [ANTHROPIC_READ_TOOL],
            "tool_choice": {"type": "tool", "name": "read_file"},
            "messages": [{"role": "user", "content": "Read CMakeLists.txt."}],
            "stream": False,
        },
        headers=ANTHROPIC_HEADERS,
    )
    assert r1.status == 200, f"Anthropic tool_use turn failed ({r1.status}): {r1.text}"
    b1 = r1.json()
    tool_blocks = [blk for blk in b1.get("content", []) if blk.get("type") == "tool_use"]
    assert tool_blocks, f"Expected tool_use content block on forced tool_choice: {b1!r}"
    tu = tool_blocks[0]
    assert tu.get("id") and tu.get("name") == "read_file"
    assert isinstance(tu.get("input"), dict)
    if b1.get("stop_reason") != "max_tokens":
        assert b1.get("stop_reason") == "tool_use"

    # Step 2: Roundtrip tool_result with is_error=True + trailing user text (ordering check)
    tool_result_content: Any = [{"type": "text", "text": "Error: permission denied reading secret.txt"}]
    if server.has_vision:
        png_b64, _ = helpers.make_png_data_uri(width=2, height=2)
        tool_result_content.append(
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": png_b64},
            }
        )

    r2 = client.post_json(
        "/v1/messages",
        {
            "model": server.model_id,
            "max_tokens": 48,
            "temperature": 0.0,
            "tools": [ANTHROPIC_READ_TOOL],
            "messages": [
                {"role": "user", "content": "Read CMakeLists.txt."},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": tu["id"],
                            "name": "read_file",
                            "input": tu["input"] or {"path": "CMakeLists.txt"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tu["id"],
                            "is_error": True,
                            "content": tool_result_content,
                        },
                        {
                            "type": "text",
                            "text": "The tool failed; explain what to do next in one sentence.",
                        },
                    ],
                },
            ],
            "stream": False,
        },
        headers=ANTHROPIC_HEADERS,
    )
    assert r2.status == 200, f"Anthropic tool_result (is_error + trailing text) failed ({r2.status}): {r2.text}"
    assert r2.json().get("type") == "message"


@pytest.mark.mock
def test_messages_stop_sequence(server: ActiveServer) -> None:
    """P1-3 gate: matched `stop_sequences` must emit `stop_reason='stop_sequence'` and `stop_sequence`."""
    client = server.client()

    if server.is_mock:
        probe_prompt = "Anthropic deterministic stop sequence probe 98765"
        probe = client.post_json(
            "/v1/messages",
            {
                "model": server.model_id,
                "max_tokens": 40,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": probe_prompt}],
                "stream": False,
            },
            headers=ANTHROPIC_HEADERS,
        )
        assert probe.status == 200, f"Anthropic stop probe failed: {probe.text}"
        base_txt = "".join(
            b.get("text", "") for b in probe.json().get("content", []) if b.get("type") == "text"
        )
        target_stop = base_txt[4:8] if len(base_txt) >= 10 else "END_MARKER"
        messages = [{"role": "user", "content": probe_prompt}]
    else:
        target_stop = "END_MARKER"
        messages = [{"role": "user", "content": "Print verbatim: ONE TWO END_MARKER THREE FOUR"}]

    # Non-stream
    r_ns = client.post_json(
        "/v1/messages",
        {
            "model": server.model_id,
            "max_tokens": 64,
            "temperature": 0.0,
            "stop_sequences": [target_stop],
            "messages": messages,
            "stream": False,
        },
        headers=ANTHROPIC_HEADERS,
    )
    assert r_ns.status == 200, f"Anthropic stop_sequences non-stream failed ({r_ns.status}): {r_ns.text}"
    b_ns = r_ns.json()
    ns_text = "".join(b.get("text", "") for b in b_ns.get("content", []) if b.get("type") == "text")
    assert target_stop not in ns_text, f"Stop sequence {target_stop!r} leaked into text: {ns_text!r}"
    if target_stop != "END_MARKER" or not server.is_mock:
        assert b_ns.get("stop_reason") == "stop_sequence", (
            f"P1-3 regression: expected stop_reason='stop_sequence', got {b_ns.get('stop_reason')!r}"
        )
        assert b_ns.get("stop_sequence") == target_stop, (
            f"P1-3 regression: expected stop_sequence={target_stop!r}, got {b_ns.get('stop_sequence')!r}"
        )

    # Stream
    sse = client.stream_sse(
        "/v1/messages",
        {
            "model": server.model_id,
            "max_tokens": 64,
            "temperature": 0.0,
            "stop_sequences": [target_stop],
            "messages": messages,
            "stream": True,
        },
        headers=ANTHROPIC_HEADERS,
    )
    assert sse.status == 200
    s_st = helpers.parse_and_validate_anthropic_stream(sse)
    assert target_stop not in s_st.text, f"Stop sequence {target_stop!r} leaked into SSE text: {s_st.text!r}"
    if target_stop != "END_MARKER" or not server.is_mock:
        assert s_st.stop_reason == "stop_sequence", (
            f"P1-3 regression (stream): expected stop_reason='stop_sequence', got {s_st.stop_reason!r}"
        )
        assert s_st.stop_sequence == target_stop, (
            f"P1-3 regression (stream): expected stop_sequence={target_stop!r}, got {s_st.stop_sequence!r}"
        )


@pytest.mark.mock
def test_messages_unknown_content_block_tolerance(server: ActiveServer) -> None:
    """P1-3 gate: newer Claude Code non-critical blocks (server_tool_use, document, redacted_thinking) degrade cleanly."""
    client = server.client()
    r = client.post_json(
        "/v1/messages",
        {
            "model": server.model_id,
            "max_tokens": 24,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {"type": "text", "media_type": "text/plain", "data": "Doc note: x=42."},
                        },
                        {"type": "text", "text": "Acknowledge."},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "redacted_thinking", "data": "opaque_payload_123"},
                        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "test"}},
                        {"type": "text", "text": "Noted."},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []},
                        {"type": "text", "text": "Now reply briefly.", "cache_control": {"type": "ephemeral"}},
                    ],
                },
            ],
            "stream": False,
        },
        headers=ANTHROPIC_HEADERS,
    )
    assert r.status == 200, (
        f"P1-3 regression: unknown/newer Claude Code content blocks returned HTTP {r.status}: {r.text}"
    )
    assert r.json().get("type") == "message"


@pytest.mark.mock
@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "stream"])
def test_messages_overcontext_http400_anthropic_error(server: ActiveServer, stream: bool) -> None:
    """P0-3 & P0-4 gate: over-context MUST return HTTP 400 with Anthropic error JSON (never 500 or 200 SSE)."""
    client = server.client()
    huge_text = "anthropic_overflow_context_token " * max(server.max_context, 2048)
    payload = {
        "model": server.model_id,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": huge_text}],
        "stream": stream,
    }
    if stream:
        sse = client.stream_sse("/v1/messages", payload, headers=ANTHROPIC_HEADERS)
        assert sse.status == 400, (
            f"P0-3/P0-4 regression: Anthropic SSE over-context returned HTTP {sse.status} instead of 400! "
            f"raw={sse.raw_body[:300]!r}"
        )
        err = sse.json_body_on_error()
    else:
        r = client.post_json("/v1/messages", payload, headers=ANTHROPIC_HEADERS)
        assert r.status == 400, (
            f"P0-3/P0-4 regression: Anthropic over-context returned HTTP {r.status} instead of 400! "
            f"body={r.text[:300]}"
        )
        err = r.json()

    assert isinstance(err, dict) and err.get("type") == "error", f"Non-Anthropic error envelope: {err!r}"
    inner = err.get("error")
    assert isinstance(inner, dict) and inner.get("type") == "invalid_request_error", (
        f"Expected error.type='invalid_request_error', got: {err!r}"
    )
    assert isinstance(inner.get("message"), str) and inner["message"]


@pytest.mark.mock
def test_messages_aborted_sse_clean_close(server: ActiveServer) -> None:
    """Aborted Anthropic SSE must immediately release server slot and keep server healthy."""
    hdrs = dict(ANTHROPIC_HEADERS)
    if server.api_key:
        hdrs["x-api-key"] = server.api_key

    status, _, partial = helpers.raw_http_sse_and_abort(
        server.host,
        server.port,
        "/v1/messages",
        {
            "model": server.model_id,
            "max_tokens": 512,
            "temperature": 0.0,
            "stream": True,
            "messages": [{"role": "user", "content": "List numbers 1 through 500 one per line."}],
        },
        headers=hdrs,
        min_data_lines=2,
        hard_rst=True,
    )
    assert status == 200, f"Anthropic SSE failed to start before abort: HTTP {status}"
    assert len(partial) >= 1

    client = server.client()
    active_after = helpers.wait_for_zero_active_slots(client, timeout_s=5.0)
    assert active_after == 0, f"Slot leaked after aborted Anthropic SSE: active_slots={active_after}"

    r_ok = client.post_json(
        "/v1/messages",
        {
            "model": server.model_id,
            "max_tokens": 16,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "Health check after abort."}],
            "stream": False,
        },
        headers=ANTHROPIC_HEADERS,
    )
    assert r_ok.status == 200, f"Server degraded after Anthropic SSE abort: {r_ok.text}"


@pytest.mark.mock
def test_messages_count_tokens(server: ActiveServer) -> None:
    client = server.client()
    req_base = {
        "model": server.model_id,
        "system": "You are a helpful coding assistant.",
        "tools": [ANTHROPIC_READ_TOOL],
        "messages": [{"role": "user", "content": "Inspect README.md and summarize it."}],
    }
    r_cnt = client.post_json("/v1/messages/count_tokens", req_base, headers=ANTHROPIC_HEADERS)
    assert r_cnt.status == 200, f"POST /v1/messages/count_tokens failed ({r_cnt.status}): {r_cnt.text}"
    cnt_body = r_cnt.json()
    counted = int(cnt_body["input_tokens"])
    assert counted > 0, f"count_tokens returned non-positive count: {cnt_body!r}"

    # Verify alignment with actual message_start usage.input_tokens
    sse = client.stream_sse(
        "/v1/messages",
        {**req_base, "max_tokens": 12, "temperature": 0.0, "stream": True},
        headers=ANTHROPIC_HEADERS,
    )
    assert sse.status == 200
    summary = helpers.parse_and_validate_anthropic_stream(sse)
    assert summary.message_start is not None
    u_start = summary.message_start["message"]["usage"]
    actual_in = (
        int(u_start.get("input_tokens", 0))
        + int(u_start.get("cache_read_input_tokens", 0))
        + int(u_start.get("cache_creation_input_tokens", 0))
    )
    assert actual_in > 0
    # Allow minor BOS/template framing variance of <= 4 tokens between count_tokens & live prompt
    assert abs(counted - actual_in) <= 4, (
        f"count_tokens ({counted}) diverged significantly from message_start input_tokens ({actual_in})"
    )


@pytest.mark.mock
def test_messages_missing_max_tokens_returns_400(server: ActiveServer) -> None:
    """P1-3 gate: Anthropic `/v1/messages` requires `max_tokens >= 1`."""
    client = server.client()
    r = client.post_json(
        "/v1/messages",
        {
            "model": server.model_id,
            "messages": [{"role": "user", "content": "Missing max_tokens test"}],
            "stream": False,
        },
        headers=ANTHROPIC_HEADERS,
    )
    assert r.status == 400, f"Expected HTTP 400 when max_tokens omitted, got {r.status}: {r.text}"
    err = r.json()
    assert err.get("type") == "error" and err["error"]["type"] == "invalid_request_error"
