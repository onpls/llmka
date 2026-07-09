"""Single entry point that picks a provider subclass from the model enum.

``create_agent`` keeps callers from importing a concrete provider class: it selects the
agent class from the passed model and forwards the configuration. The typed provider
classes remain the precise core — this is an additive convenience layer over a small
registry.
"""

from enum import StrEnum

from .base import Agent
from .gemini import GeminiAgent, GeminiModel
from .types import ReasoningEffort, Terminator, Tool

# The typed "single model" surface; grows to `GeminiModel | GptModel | ...`.
type AnyModel = GeminiModel

# Model-enum type -> agent class. One line per provider.
_REGISTRY: dict[type[StrEnum], type[Agent]] = {
    GeminiModel: GeminiAgent,
}


def create_agent(
    *,
    api_key: str,
    model: AnyModel,
    tools: list[Tool],
    terminators: list[Terminator],
    system_prompt: str,
    reasoning_effort: ReasoningEffort | None,
    max_steps: int,
    timeout_seconds: float,
    cache_ttl: int | None,
) -> Agent:
    """Build the agent for ``model``, forwarding the configuration to its constructor.

    The provider subclass is chosen from the model enum. All arguments are required.
    """
    try:
        cls = _REGISTRY[type(model)]
    except KeyError:
        raise ValueError(f"No provider registered for model {model!r}") from None

    return cls(
        api_key=api_key,
        model=model,
        tools=tools,
        terminators=terminators,
        system_prompt=system_prompt,
        reasoning_effort=reasoning_effort,
        max_steps=max_steps,
        timeout_seconds=timeout_seconds,
        cache_ttl=cache_ttl,
    )
