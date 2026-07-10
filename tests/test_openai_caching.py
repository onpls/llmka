"""OpenAI explicit prompt caching: cost accounting for writes + prefix breakpoints.

Explicit caching on GPT-5.6 is not a remote resource — ``setup_cache`` flips the agent
into explicit mode and every ``run()`` marks the fixed prefix with a cache breakpoint.
These tests stub ``count_tokens`` (which would otherwise hit the network) and inspect
the request bodies the scripted agent records.
"""

import pytest

from llmka import Message
from tests._support import make_openai_agent, oai_msg, oai_response

BIG_DOC = Message.user("reference document " * 50)
PREFIX = [BIG_DOC, Message.assistant("Understood.")]


def _stub_count(agent, tokens: int) -> None:
    async def _count(messages=None):
        return tokens

    agent.count_tokens = _count


async def test_cache_write_tokens_are_billed_into_run_cost():
    # WORKHORSE: input 2.50, cached 0.25, output 15.00, cache_write 3.125 (per 1M).
    agent = make_openai_agent(
        responses=[
            oai_response(
                oai_msg("hi"),
                usage={
                    "input_tokens": 1000,
                    "output_tokens": 100,
                    "input_tokens_details": {
                        "cached_tokens": 200,
                        "cache_write_tokens": 300,
                    },
                },
            )
        ],
    )
    r = await agent.run([Message.user("q")])
    # 500 plain*2.5 + 200 cached*0.25 + 300 write*3.125 + 100 out*15 = 3737.5 / 1e6
    assert r.cost_usd == pytest.approx(0.0037375)
    assert r.cached_tokens == 200  # writes are not counted as cached reads


async def test_setup_cache_enables_an_explicit_prefix_breakpoint():
    agent = make_openai_agent(
        prefix_messages=PREFIX,
        responses=[oai_response(oai_msg("answer"))],
    )
    _stub_count(agent, 2000)

    setup = await agent.setup_cache(ttl_seconds=1800)
    assert setup.cached is True
    assert setup.name is None  # OpenAI has no cache handle
    assert setup.active is True
    assert (setup.tokens, setup.min_tokens) == (2000, 1024)
    assert setup.cost_usd == 0.0  # no up-front charge; the write lands on the first run

    await agent.run([Message.user("How long is the return window?")])
    body = agent.sent_bodies[0]
    assert body["prompt_cache_options"] == {"mode": "explicit", "ttl": "30m"}

    # The document (first prefix turn) is marked; later turns stay plain string content.
    doc, ack, question = body["input"]
    block = doc["content"][0]
    assert block["type"] == "input_text"
    assert block["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert isinstance(ack["content"], str)
    assert isinstance(question["content"], str)


async def test_explicit_cache_skipped_when_prefix_below_minimum():
    agent = make_openai_agent(
        prefix_messages=PREFIX,
        responses=[oai_response(oai_msg("answer"))],
    )
    _stub_count(agent, 500)  # below the 1024 minimum

    setup = await agent.setup_cache(ttl_seconds=1800)
    assert setup.cached is False

    await agent.run([Message.user("q")])
    body = agent.sent_bodies[0]
    assert "prompt_cache_options" not in body
    assert isinstance(body["input"][0]["content"], str)  # doc left unmarked


async def test_explicit_cache_needs_a_user_prefix_turn_to_anchor():
    agent = make_openai_agent(
        prefix_messages=[Message.assistant("no user turn to anchor on")],
        responses=[],
    )
    _stub_count(agent, 5000)

    setup = await agent.setup_cache(ttl_seconds=1800)
    assert setup.cached is False  # nothing to attach the breakpoint to


async def test_no_breakpoint_without_setup_cache():
    agent = make_openai_agent(
        prefix_messages=PREFIX,
        responses=[oai_response(oai_msg("answer"))],
    )
    await agent.run([Message.user("q")])  # caching stays implicit
    body = agent.sent_bodies[0]
    assert "prompt_cache_options" not in body
    assert isinstance(body["input"][0]["content"], str)
