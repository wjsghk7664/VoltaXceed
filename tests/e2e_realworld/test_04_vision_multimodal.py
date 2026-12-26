# SPDX-License-Identifier: MIT
"""Category 4: Multimodal Vision E2E Tests (Base64 PNG/JPEG, Multi-Image, Missing `--mmproj`, Corrupt & SSRF).

Negative/security fail-closed tests (`@pytest.mark.mock`) run on BOTH Lane A (CPU mock CI)
and live GPU lanes. Positive image-understanding tests (`@pytest.mark.live_gpu` + `@pytest.mark.vision`)
run whenever `--mmproj` (`E2E_MMPROJ`) is configured.
"""

from __future__ import annotations

import base64

import pytest

import helpers
from conftest import ActiveServer

ANTHROPIC_HEADERS = {"anthropic-version": "2023-06-01"}


@pytest.mark.live_gpu
@pytest.mark.vision
def test_vision_single_image_base64_png_and_jpeg(vision_server: ActiveServer) -> None:
    """Single-image base64 data URI works for BOTH PNG and JPEG across OpenAI, Anthropic, and Responses."""
    client = vision_server.client()
    png_b64, png_uri = helpers.make_png_data_uri(width=16, height=16, rgb=(220, 30, 30))
    jpeg_b64, jpeg_uri = helpers.make_jpeg_data_uri()

    # 1) OpenAI /v1/chat/completions with PNG & JPEG
    for fmt, uri in (("png", png_uri), ("jpeg", jpeg_uri)):
        r = client.post_json(
            "/v1/chat/completions",
            {
                "model": vision_server.model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"Briefly describe this {fmt} image."},
                            {"type": "image_url", "image_url": {"url": uri}},
                        ],
                    }
                ],
                "max_tokens": 32,
                "temperature": 0.0,
                "stream": False,
            },
        )
        assert r.status == 200, f"Vision OpenAI {fmt} failed ({r.status}): {r.text}"
        txt = r.json()["choices"][0]["message"].get("content") or ""
        helpers.assert_zero_replacement_char(txt, context=f"vision_openai_{fmt}")
        assert txt.strip(), f"Vision OpenAI {fmt} returned empty response"

    # 2) Anthropic /v1/messages with base64 PNG & JPEG
    for fmt, media_type, b64 in (("png", "image/png", png_b64), ("jpeg", "image/jpeg", jpeg_b64)):
        r_ant = client.post_json(
            "/v1/messages",
            {
                "model": vision_server.model_id,
                "max_tokens": 32,
                "temperature": 0.0,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {"type": "base64", "media_type": media_type, "data": b64},
                            },
                            {"type": "text", "text": "What do you see?"},
                        ],
                    }
                ],
                "stream": False,
            },
            headers=ANTHROPIC_HEADERS,
        )
        assert r_ant.status == 200, f"Vision Anthropic {fmt} failed ({r_ant.status}): {r_ant.text}"
        assert r_ant.json().get("type") == "message"

    # 3) OpenAI /v1/responses with input_image
    r_resp = client.post_json(
        "/v1/responses",
        {
            "model": vision_server.model_id,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Describe the attached square."},
                        {"type": "input_image", "image_url": png_uri},
                    ],
                }
            ],
            "max_output_tokens": 32,
            "temperature": 0.0,
            "stream": False,
        },
    )
    assert r_resp.status == 200, f"Vision /v1/responses failed ({r_resp.status}): {r_resp.text}"


@pytest.mark.live_gpu
@pytest.mark.vision
def test_vision_multi_image_and_multiturn_followup(vision_server: ActiveServer) -> None:
    """Two distinct images in one turn followed by a multi-turn follow-up referencing them."""
    client = vision_server.client()
    _, red_uri = helpers.make_png_data_uri(width=16, height=16, rgb=(230, 20, 20))
    _, blue_uri = helpers.make_png_data_uri(width=16, height=16, rgb=(20, 40, 230))

    turn1_user = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Compare the dominant colors of image 1 and image 2."},
            {"type": "image_url", "image_url": {"url": red_uri}},
            {"type": "image_url", "image_url": {"url": blue_uri}},
        ],
    }
    r1 = client.post_json(
        "/v1/chat/completions",
        {
            "model": vision_server.model_id,
            "messages": [turn1_user],
            "max_tokens": 48,
            "temperature": 0.0,
            "stream": False,
        },
    )
    assert r1.status == 200, f"Multi-image turn 1 failed ({r1.status}): {r1.text}"
    ans1 = r1.json()["choices"][0]["message"].get("content") or ""
    helpers.assert_zero_replacement_char(ans1, context="vision_multi_turn1")
    assert ans1.strip()

    # Follow-up turn referencing prior images
    r2 = client.post_json(
        "/v1/chat/completions",
        {
            "model": vision_server.model_id,
            "messages": [
                turn1_user,
                {"role": "assistant", "content": ans1},
                {"role": "user", "content": "Which of the two images was red? Answer in one short sentence."},
            ],
            "max_tokens": 32,
            "temperature": 0.0,
            "stream": False,
        },
    )
    assert r2.status == 200, f"Multi-image follow-up turn 2 failed ({r2.status}): {r2.text}"
    ans2 = r2.json()["choices"][0]["message"].get("content") or ""
    helpers.assert_zero_replacement_char(ans2, context="vision_multi_turn2")
    assert ans2.strip()


@pytest.mark.mock
def test_vision_without_mmproj_returns_400_all_endpoints(server: ActiveServer) -> None:
    """P0-4 gate: missing `--mmproj` MUST return HTTP 400 (NEVER 500!) on all multimodal endpoints."""
    if server.has_vision:
        pytest.skip("Attached server already has --mmproj loaded")

    client = server.client()
    png_b64, png_uri = helpers.make_png_data_uri(width=2, height=2)

    # 1) /v1/chat/completions
    r_chat = client.post_json(
        "/v1/chat/completions",
        {
            "model": server.model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe image"},
                        {"type": "image_url", "image_url": {"url": png_uri}},
                    ],
                }
            ],
            "max_tokens": 16,
            "stream": False,
        },
    )
    assert r_chat.status == 400, (
        f"Missing --mmproj on /v1/chat/completions returned HTTP {r_chat.status} (expected 400): {r_chat.text}"
    )
    assert "error" in r_chat.json()

    # 2) /v1/messages (Anthropic)
    r_ant = client.post_json(
        "/v1/messages",
        {
            "model": server.model_id,
            "max_tokens": 16,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": png_b64},
                        },
                        {"type": "text", "text": "Describe image"},
                    ],
                }
            ],
            "stream": False,
        },
        headers=ANTHROPIC_HEADERS,
    )
    assert r_ant.status == 400, (
        f"P0-4 regression: missing --mmproj on /v1/messages returned HTTP {r_ant.status} (expected 400): {r_ant.text}"
    )
    ant_err = r_ant.json()
    assert ant_err.get("type") == "error" and ant_err["error"]["type"] == "invalid_request_error"

    # 3) /v1/responses
    r_resp = client.post_json(
        "/v1/responses",
        {
            "model": server.model_id,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Describe image"},
                        {"type": "input_image", "image_url": png_uri},
                    ],
                }
            ],
            "max_output_tokens": 16,
            "stream": False,
        },
    )
    assert r_resp.status == 400, (
        f"P0-4 regression: missing --mmproj on /v1/responses returned HTTP {r_resp.status} (expected 400): {r_resp.text}"
    )
    assert "error" in r_resp.json()


@pytest.mark.mock
def test_vision_corrupt_base64_and_truncated_image_fail_closed(server: ActiveServer) -> None:
    """Invalid base64 and truncated PNG bytes must fail-closed with HTTP 400 without crashing the server."""
    client = server.client()
    trunc_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n\x00\x00\x00").decode("ascii")
    bad_uris = [
        "data:image/png;base64,!!!not-valid-base64!!!",
        f"data:image/png;base64,{trunc_b64}",
        "data:image/png;base64,",
    ]
    for uri in bad_uris:
        r = client.post_json(
            "/v1/chat/completions",
            {
                "model": server.model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Decode bad image"},
                            {"type": "image_url", "image_url": {"url": uri}},
                        ],
                    }
                ],
                "max_tokens": 16,
                "stream": False,
            },
        )
        assert r.status == 400, f"Corrupt image {uri[:40]!r} returned HTTP {r.status}, expected 400: {r.text}"
        assert "error" in r.json()

    # Server must remain completely healthy after corrupt image attempts
    r_ok = client.post_json(
        "/v1/chat/completions",
        {
            "model": server.model_id,
            "messages": [{"role": "user", "content": "Post corrupt-image liveness check."}],
            "max_tokens": 12,
            "temperature": 0.0,
            "stream": False,
        },
    )
    assert r_ok.status == 200, f"Server unhealthy after corrupt image inputs: {r_ok.text}"


@pytest.mark.mock
def test_vision_ssrf_remote_url_blocked(server: ActiveServer) -> None:
    """Without `--allow-remote-images`, metadata/loopback/file image URLs MUST fail-closed with HTTP 400."""
    client = server.client()
    ssrf_urls = [
        "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
        "http://127.0.0.1:1/internal-secret.png",
        "file:///etc/passwd",
    ]
    for url in ssrf_urls:
        r = client.post_json(
            "/v1/chat/completions",
            {
                "model": server.model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Fetch remote image"},
                            {"type": "image_url", "image_url": {"url": url}},
                        ],
                    }
                ],
                "max_tokens": 16,
                "stream": False,
            },
        )
        assert r.status == 400, f"SSRF URL {url!r} returned HTTP {r.status}, expected fail-closed 400: {r.text}"
        assert "error" in r.json()
