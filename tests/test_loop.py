"""The shared ReAct loop: termination, retry-on-rejection, nudging, dispatch, usage."""

from typing import Annotated

from llmka import Message, Verdict, terminator, tool
from tests._support import fc, gen_response, make_agent, txt


async def test_terminator_acceptance_ends_loop():
    @terminator
    async def final_answer(text: Annotated[str, "answer"]) -> Verdict:
        """Submit the answer."""
        return Verdict(True)

    agent = make_agent(
        terminators=[final_answer],
        responses=[gen_response(fc("final_answer", text="done"))],
    )
    r = await agent.run([Message.user("go")])
    assert r.terminator == "final_answer"
    assert len(r.steps) == 1


async def test_rejection_feeds_back_and_retries():
    @terminator
    async def submit(amount: Annotated[str, "amount"]) -> Verdict:
        """Submit the amount."""
        return Verdict(True) if "EUR" in amount else Verdict(False, "add EUR")

    agent = make_agent(
        terminators=[submit],
        responses=[
            gen_response(fc("submit", amount="92")),
            gen_response(fc("submit", amount="92 EUR")),
        ],
    )
    r = await agent.run([Message.user("convert")])
    assert r.terminator == "submit"
    assert len(r.steps) == 2
    feedbacks = [e.text for e in r.trace if e.type == "tool_result"]
    assert "add EUR" in feedbacks


async def test_nudges_twice_then_gives_up():
    @terminator
    async def final(text: Annotated[str, "x"]) -> Verdict:
        """Finish."""
        return Verdict(True)

    agent = make_agent(
        terminators=[final],
        max_steps=5,
        responses=[gen_response(txt(f"no call {i}")) for i in range(3)],
    )
    r = await agent.run([Message.user("go")])
    assert r.terminator is None
    assert len([e for e in r.trace if e.type == "nudge"]) == 2


async def test_tool_dispatch_and_usage_aggregation():
    @tool
    async def add(a: Annotated[int, "a"], b: Annotated[int, "b"]) -> str:
        """Add two numbers."""
        return str(a + b)

    agent = make_agent(
        tools=[add],
        responses=[
            gen_response(
                fc("add", a=1, b=2),
                usage={
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 4,
                    "cachedContentTokenCount": 0,
                },
            ),
            gen_response(
                txt("the sum is 3"),
                usage={
                    "promptTokenCount": 20,
                    "candidatesTokenCount": 6,
                    "cachedContentTokenCount": 2,
                },
            ),
        ],
    )
    r = await agent.run([Message.user("add 1 and 2")])
    assert [tc.name for tc in r.tool_calls] == ["add"]
    assert "3" in [e.text for e in r.trace if e.type == "tool_result"]
    assert r.answer_text == "the sum is 3"
    assert (r.input_tokens, r.output_tokens, r.cached_tokens) == (30, 10, 2)
