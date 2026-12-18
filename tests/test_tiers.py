"""Capability tiers resolve to concrete Gemini ids and per-tier specs."""

import pytest

from llmka import GeminiAgent, Model, ReasoningEffort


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
    assert _agent(Model.FLAGSHIP)._endpoint().endswith("/gemini-4-neon:generateContent")
    assert (
        _agent(Model.WORKHORSE)
        ._endpoint()
        .endswith("/gemini-4-hydrogen:generateContent")
    )
    assert (
        _agent(Model.CHEAP)
        ._endpoint()
        .endswith("/gemini-3.5-flash-lite:generateContent")
    )


def test_spec_carries_pricing_and_caching_per_tier():
    assert _agent(Model.CHEAP)._spec.pricing.cached_input == 0.03
    assert _agent(Model.FLAGSHIP)._spec.pricing.output == 15.00
    assert _agent(Model.WORKHORSE)._spec.pricing.cache_storage_per_hour == 0.0
    assert _agent(Model.WORKHORSE)._spec.explicit_cache is False
    assert _agent(Model.CHEAP)._spec.explicit_cache is True


def test_effort_maps_to_thinking_level_per_tier():
    def level(model: Model, effort: ReasoningEffort | None) -> str | None:
        return _agent(model)._resolve_thinking_budget(effort)

    assert level(Model.FLAGSHIP, None) is None
    # Gemini 4 has no "off" or "minimal" level; NONE falls back to its lowest.
    assert level(Model.WORKHORSE, ReasoningEffort.NONE) == "low"
    assert level(Model.FLAGSHIP, ReasoningEffort.MAX) == "xhigh"
    assert level(Model.CHEAP, ReasoningEffort.NONE) == "minimal"
    assert level(Model.CHEAP, ReasoningEffort.MAX) == "high"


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
