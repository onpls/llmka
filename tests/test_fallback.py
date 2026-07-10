"""FallbackAgent: fail a run over to a second provider on an API error.

Primary and fallback are scripted agents (see ``tests/_support``) — mixing Gemini and
OpenAI so the tests also prove the two providers are interchangeable behind one run().
A queued Exception makes a scripted agent's ``_generate`` raise, modelling the API
failing on that step.
"""

from typing import Annotated

import httpx
import pytest

from llmka import FallbackAgent, Message, Verdict, terminator, tool
from tests._support import (
    fc,
    gen_response,
    make_agent,
    make_openai_agent,
    oai_fc,
    oai_msg,
    oai_response,
    txt,
)


def http_error(status: int = 503) -> httpx.HTTPStatusError:
    """A realistic HTTPStatusError (what the base raises after 5xx retries)."""
    request = httpx.Request("POST", "https://example.test/v1")
    response = httpx.Response(status, request=request, text="overloaded")
    return httpx.HTTPStatusError(f"{status}", request=request, response=response)


def fb(primary, fallback) -> FallbackAgent:
    return FallbackAgent(primary, fallback, retry_on=(httpx.HTTPError,))


async def test_failover_runs_secondary_on_api_error():
    primary = make_agent(responses=[http_error()])
    fallback = make_openai_agent(responses=[oai_response(oai_msg("saved you"))])

    result = await fb(primary, fallback).run([Message.user("hi")])

    assert result.answer_text == "saved you"
    assert fallback.sent_bodies  # the fallback actually ran


async def test_no_failover_when_primary_succeeds():
    primary = make_agent(responses=[gen_response(txt("all good"))])
    # If the fallback ran it would raise; empty sent_bodies proves it never did.
    fallback = make_openai_agent(responses=[http_error()])

    result = await fb(primary, fallback).run([Message.user("hi")])

    assert result.answer_text == "all good"
    assert fallback.sent_bodies == []


async def test_failover_runs_full_tool_loop():
    ran: list[str] = []

    @tool
    async def record(value: Annotated[str, "value to record"]) -> str:
        """Record a value."""
        ran.append(value)
        return "recorded"

    primary = make_agent(responses=[http_error()])
    fallback = make_openai_agent(
        tools=[record],
        responses=[
            oai_response(oai_fc("record", value="x")),
            oai_response(oai_msg("done")),
        ],
    )

    result = await fb(primary, fallback).run([Message.user("go")])

    assert ran == ["x"]  # the fallback drove its own tool loop from neutral messages
    assert [tc.name for tc in result.tool_calls] == ["record"]
    assert result.answer_text == "done"


async def test_partial_primary_progress_replays_clean_on_failover():
    calls: list[int] = []

    @tool
    async def count() -> str:
        """Count once."""
        calls.append(1)
        return str(len(calls))

    # Primary runs one tool step, then its next generate fails.
    primary = make_agent(
        tools=[count],
        responses=[gen_response(fc("count")), http_error()],
    )
    # Fallback runs the whole loop fresh (tool then a final answer).
    fallback = make_openai_agent(
        tools=[count],
        responses=[
            oai_response(oai_fc("count")),
            oai_response(oai_msg("done")),
        ],
    )

    result = await fb(primary, fallback).run([Message.user("go")])

    # The tool ran in both attempts — failover replays from the start, not resumes.
    assert len(calls) == 2
    assert result.answer_text == "done"
    # No Gemini-shaped state leaked in: every raw turn is OpenAI's ({"items": ...}).
    assert all(m.raw is None or "items" in m.raw for m in result.contents)


async def test_tool_error_does_not_trigger_failover():
    @tool
    async def boom() -> str:
        """Always raises."""
        raise RuntimeError("kaboom")

    # The tool raises, but the loop turns that into a result string, so the primary
    # finishes normally on its next step — no API error, no failover.
    primary = make_agent(
        tools=[boom],
        responses=[gen_response(fc("boom")), gen_response(txt("recovered"))],
    )
    fallback = make_openai_agent(responses=[http_error()])

    result = await fb(primary, fallback).run([Message.user("go")])

    assert result.answer_text == "recovered"
    assert fallback.sent_bodies == []


async def test_both_providers_fail_raises_chained():
    primary_error = httpx.ConnectError("primary down")
    primary = make_agent(responses=[primary_error])
    fallback = make_openai_agent(responses=[http_error(500)])

    with pytest.raises(httpx.HTTPStatusError) as excinfo:
        await fb(primary, fallback).run([Message.user("hi")])

    assert excinfo.value.__cause__ is primary_error


async def test_retry_on_filters_exception_types():
    # retry_on is httpx only; a ValueError from the primary must propagate untouched.
    primary = make_agent(responses=[ValueError("not an API error")])
    fallback = make_openai_agent(responses=[oai_response(oai_msg("unused"))])

    with pytest.raises(ValueError, match="not an API error"):
        await fb(primary, fallback).run([Message.user("hi")])
    assert fallback.sent_bodies == []


async def test_terminator_result_carries_over_from_fallback():
    @terminator
    async def final(text: Annotated[str, "answer"]) -> Verdict:
        """Submit the answer."""
        return Verdict(True)

    primary = make_agent(responses=[http_error()])
    fallback = make_openai_agent(
        terminators=[final],
        responses=[oai_response(oai_fc("final", text="ok"))],
    )

    result = await fb(primary, fallback).run([Message.user("go")])

    assert result.terminator == "final"


async def test_on_failover_hook_fires_with_the_primary_error():
    primary_error = httpx.ConnectError("primary down")
    primary = make_agent(responses=[primary_error])
    fallback = make_openai_agent(responses=[oai_response(oai_msg("saved"))])

    seen: list[BaseException] = []
    agent = FallbackAgent(
        primary, fallback, retry_on=(httpx.HTTPError,), on_failover=seen.append
    )
    result = await agent.run([Message.user("hi")])

    assert result.answer_text == "saved"
    assert seen == [primary_error]  # called once, with the exact primary exception


async def test_on_failover_hook_supports_async_and_is_awaited():
    events: list[str] = []

    async def notify(error: BaseException) -> None:
        events.append(f"failover: {type(error).__name__}")

    primary = make_agent(responses=[http_error()])
    fallback = make_openai_agent(responses=[oai_response(oai_msg("ok"))])
    agent = FallbackAgent(
        primary, fallback, retry_on=(httpx.HTTPError,), on_failover=notify
    )

    await agent.run([Message.user("hi")])

    assert events == ["failover: HTTPStatusError"]


async def test_on_failover_hook_not_called_on_success():
    called: list[int] = []
    primary = make_agent(responses=[gen_response(txt("fine"))])
    fallback = make_openai_agent(responses=[http_error()])
    agent = FallbackAgent(
        primary,
        fallback,
        retry_on=(httpx.HTTPError,),
        on_failover=lambda _err: called.append(1),
    )

    result = await agent.run([Message.user("hi")])

    assert result.answer_text == "fine"
    assert called == []  # no failover, so the hook never fires


async def test_broken_on_failover_hook_does_not_sink_the_run():
    def boom(_error: BaseException) -> None:
        raise RuntimeError("monitoring is down")

    primary = make_agent(responses=[http_error()])
    fallback = make_openai_agent(responses=[oai_response(oai_msg("still works"))])
    agent = FallbackAgent(
        primary, fallback, retry_on=(httpx.HTTPError,), on_failover=boom
    )

    result = await agent.run([Message.user("hi")])

    assert result.answer_text == "still works"  # hook error swallowed, fallback served


async def test_count_tokens_falls_back():
    primary = make_agent(responses=[])
    fallback = make_openai_agent(responses=[])

    async def _raise(messages=None):
        raise http_error()

    async def _count(messages=None):
        return 123

    primary.count_tokens = _raise
    fallback.count_tokens = _count

    assert await fb(primary, fallback).count_tokens([Message.user("hi")]) == 123


async def test_setup_cache_ignores_fallback_failure():
    primary = make_openai_agent(responses=[])
    fallback = make_openai_agent(responses=[])

    async def _count(messages=None):
        return 4096

    async def _raise(*, ttl_seconds):
        raise http_error()

    # OpenAI setup_cache is a no-op that counts tokens; avoid the network here.
    primary.count_tokens = _count
    fallback.setup_cache = _raise  # priming the fallback fails, and must be swallowed

    setup = await fb(primary, fallback).setup_cache(ttl_seconds=600)

    assert setup.cached is False
    assert setup.tokens == 4096
