"""Capability tiers resolve to concrete Gemini ids and per-tier specs."""

import pytest

from llmka import GeminiAgent, Model


def _agent(model: Model) -> GeminiAgent:
    return GeminiAgent(
        api_key="k",
        model=model,
        tools=[],
        terminators=[],
        system_prompt="",
        prefix_messages=[],
        reasoning_effort=None,
        max_steps=1,
        timeout_seconds=5.0,
    )


def test_each_tier_resolves_its_id():
    assert (
        _agent(Model.FLAGSHIP)
        ._endpoint()
        .endswith("/gemini-3.1-pro-preview:generateContent")
    )
    assert (
        _agent(Model.WORKHORSE)
        ._endpoint()
        .endswith("/gemini-3.5-flash:generateContent")
    )
    assert (
        _agent(Model.CHEAP)
        ._endpoint()
        .endswith("/gemini-3.1-flash-lite:generateContent")
    )


def test_spec_carries_pricing_and_thinking_per_tier():
    assert _agent(Model.CHEAP)._spec.pricing.cached_input == 0.025
    assert _agent(Model.FLAGSHIP)._spec.pricing.output == 12.00
    assert _agent(Model.FLAGSHIP)._spec.thinking_max == 32768


def test_unknown_tier_raises():
    class Partial(GeminiAgent):
        models = {Model.FLAGSHIP: "only-flagship"}

    with pytest.raises(ValueError, match="no model for tier"):
        Partial(
            api_key="k",
            model=Model.CHEAP,
            tools=[],
            terminators=[],
            system_prompt="",
            prefix_messages=[],
            reasoning_effort=None,
            max_steps=1,
            timeout_seconds=5.0,
        )
