"""The shared ReAct loop drives the OpenAI adapter unchanged."""

from typing import Annotated

from llmka import Message, Verdict, terminator, tool
from tests._support import make_openai_agent, oai_fc, oai_msg, oai_response


async def test_terminator_acceptance_ends_loop():
    @terminator
    async def final_answer(text: Annotated[str, "answer"]) -> Verdict:
        """Submit the answer."""
        return Verdict(True)

    agent = make_openai_agent(
        terminators=[final_answer],
        responses=[oai_response(oai_fc("final_answer", text="done"))],
    )
    r = await agent.run([Message.user("go")])
    assert r.terminator == "final_answer"
    assert len(r.steps) == 1


async def test_tool_dispatch_echoes_call_id_and_aggregates_usage():
    @tool
    async def add(a: Annotated[int, "a"], b: Annotated[int, "b"]) -> str:
        """Add two numbers."""
        return str(a + b)

    agent = make_openai_agent(
        tools=[add],
        responses=[
            oai_response(
                oai_fc("add", call_id="call_42", a=1, b=2),
                usage={
                    "input_tokens": 10,
                    "output_tokens": 4,
                    "input_tokens_details": {"cached_tokens": 0},
                },
            ),
            oai_response(
                oai_msg("the sum is 3"),
                usage={
                    "input_tokens": 20,
                    "output_tokens": 6,
                    "input_tokens_details": {"cached_tokens": 2},
                },
            ),
        ],
    )
    r = await agent.run([Message.user("add 1 and 2")])
    assert [tc.name for tc in r.tool_calls] == ["add"]
    assert r.answer_text == "the sum is 3"
    assert (r.input_tokens, r.output_tokens, r.cached_tokens) == (30, 10, 2)
    # The tool-result turn must echo the model's call_id back to OpenAI.
    sent = agent.sent_bodies[1]["input"]
    outputs = [i for i in sent if i.get("type") == "function_call_output"]
    assert outputs == [
        {"type": "function_call_output", "call_id": "call_42", "output": "3"}
    ]


async def test_nudge_forces_required_tool_choice():
    @terminator
    async def final(text: Annotated[str, "x"]) -> Verdict:
        """Finish."""
        return Verdict(True)

    agent = make_openai_agent(
        terminators=[final],
        max_steps=5,
        responses=[
            oai_response(oai_msg("no call")),  # bare text -> triggers a nudge
            oai_response(oai_fc("final", text="ok")),  # then it calls the terminator
        ],
    )
    r = await agent.run([Message.user("go")])
    assert r.terminator == "final"
    assert len([e for e in r.trace if e.type == "nudge"]) == 1
    # After the nudge the model is restricted to a required tool call.
    assert agent.sent_bodies[1]["tool_choice"] == "required"


async def test_setup_cache_is_a_noop_not_a_raise():
    # Interchangeability: setup_cache must not raise on a provider without explicit
    # caching; it returns an uncached CacheSetup (cached=False, no cost).
    agent = make_openai_agent(system_prompt="doc", responses=[])

    async def _fake_count(messages=None):
        return 4096

    agent.count_tokens = _fake_count  # avoid a real countTokens network call
    setup = await agent.setup_cache(ttl_seconds=600)
    assert setup.cached is False
    assert setup.cost_usd == 0.0
    assert setup.tokens == 4096


async def test_prompt_cache_key_is_stable_and_prefix_bound():
    # Every request carries the same key so implicit caching actually hits; the key is
    # bound to the fixed prefix, so a different system prompt hashes differently.
    agent = make_openai_agent(
        system_prompt="doc",
        responses=[oai_response(oai_msg("a")), oai_response(oai_msg("b"))],
    )
    await agent.run([Message.user("q1")])
    await agent.run([Message.user("q2")])
    keys = {b["prompt_cache_key"] for b in agent.sent_bodies}
    assert len(keys) == 1

    other = make_openai_agent(
        system_prompt="different",
        responses=[oai_response(oai_msg("a"))],
    )
    await other.run([Message.user("q1")])
    assert other.sent_bodies[0]["prompt_cache_key"] not in keys


async def test_first_turn_forces_tool_choice_with_tools():
    @tool
    async def noop() -> str:
        """Do nothing."""
        return "ok"

    agent = make_openai_agent(
        tools=[noop],
        responses=[oai_response(oai_msg("hi"))],
    )
    await agent.run([Message.user("go")])
    assert agent.sent_bodies[0]["tool_choice"] == "required"
