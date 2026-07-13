"""request_json: the shared retry/error HTTP path (used by agents and the embedder).

Faked with httpx's built-in MockTransport — no network, no extra dependency.
"""

import httpx
import pytest

from llmka.http import request_json


def _auth(kwargs: dict) -> None:
    kwargs.setdefault("headers", {})["Authorization"] = "Bearer test"


async def test_success_applies_auth_and_returns_response():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        resp = await request_json(
            "POST",
            "https://example.test/v1/x",
            apply_auth=_auth,
            timeout_seconds=5.0,
            json={"a": 1},
            client=client,
        )

    assert resp.json() == {"ok": True}
    assert seen[0].headers["Authorization"] == "Bearer test"  # auth was applied


async def test_client_error_raises_with_body_text():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="bad request details")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError) as excinfo:
            await request_json(
                "POST",
                "https://example.test/v1/x",
                apply_auth=_auth,
                timeout_seconds=5.0,
                client=client,
            )

    assert "bad request details" in str(excinfo.value)  # body, not a bare status


async def test_retries_on_5xx_then_succeeds(monkeypatch):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, text="overloaded")
        return httpx.Response(200, json={"ok": True})

    async def _no_sleep(_seconds):
        return None

    monkeypatch.setattr("llmka.http.asyncio.sleep", _no_sleep)  # skip the backoff waits

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        resp = await request_json(
            "POST",
            "https://example.test/v1/x",
            apply_auth=_auth,
            timeout_seconds=5.0,
            client=client,
        )

    assert resp.status_code == 200
    assert calls["n"] == 3  # two 5xx retries, then the success
