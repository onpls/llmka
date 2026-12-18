"""Capability tiers resolve to concrete OpenAI ids, specs, and effort strings."""

import pytest

from llmka import Model, OpenAIAgent, ReasoningEffort


def _agent(model: Model, reasoning_effort=None) -> OpenAIAgent:
    return OpenAIAgent(
        api_key="k",
        model=model,
        tools=[],
        terminators=[],
        system_prompt="",
        prefix_messages=[],
        reasoning_effort=reasoning_effort,
        max_steps=1,
        timeout_seconds=5.0,
    )


def test_endpoint_is_responses_regardless_of_tier():
    # OpenAI puts the model id in the body, not the URL.
    assert _agent(Model.FLAGSHIP)._endpoint().endswith("/v1/responses")
    assert _agent(Model.CHEAP)._endpoint().endswith("/v1/responses")


def test_each_tier_resolves_its_id():
    assert _agent(Model.FLAGSHIP).model_id == "gpt-5.6-sol"
    assert _agent(Model.WORKHORSE).model_id == "gpt-5.6-terra"
    assert _agent(Model.CHEAP).model_id == "gpt-5.6-luna"


def test_spec_carries_pricing_per_tier():
    assert _agent(Model.CHEAP)._spec.pricing.cached_input == 0.02
    assert _agent(Model.FLAGSHIP)._spec.pricing.output == 30.00
    assert _agent(Model.WORKHORSE)._pricing().input == 2.00


def test_effort_maps_to_string():
    agent = _agent(Model.WORKHORSE)
    assert agent._resolve_thinking_budget(None) is None
    # 'minimal' was the GPT-5 spelling, rejected by GPT-5.6; NONE must send 'none'.
    assert agent._resolve_thinking_budget(ReasoningEffort.NONE) == "none"
    assert agent._resolve_thinking_budget(ReasoningEffort.LOW) == "low"
    assert agent._resolve_thinking_budget(ReasoningEffort.MEDIUM) == "medium"
    assert agent._resolve_thinking_budget(ReasoningEffort.HIGH) == "high"
    assert agent._resolve_thinking_budget(ReasoningEffort.MAX) == "max"


def test_every_effort_maps_to_a_supported_value():
    # The full set GPT-5.6 accepts; anything outside it is a 400 at request time.
    supported = {"none", "low", "medium", "high", "xhigh", "max"}
    agent = _agent(Model.WORKHORSE)
    for effort in ReasoningEffort:
        assert agent._resolve_thinking_budget(effort) in supported


def test_apply_auth_sets_bearer_header():
    kwargs: dict = {"json": {}}
    _agent(Model.WORKHORSE)._apply_auth(kwargs)
    assert kwargs["headers"]["Authorization"] == "Bearer k"


def test_unknown_tier_raises():
    class Partial(OpenAIAgent):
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
