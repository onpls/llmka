"""Single entry point that picks a provider subclass from the ``provider`` enum.

``create_agent`` keeps callers from importing a concrete provider class: it selects the
agent class from the passed ``provider`` and forwards the configuration (a neutral model
tier plus the rest). The concrete provider classes remain the precise core — this is an
additive convenience layer over a small registry.
"""

from enum import StrEnum

from .base import Agent
from .gemini import GeminiAgent
from .messages import Message
from .tools import Terminator, Tool
from .types import Model, ReasoningEffort


class Provider(StrEnum):
    """Which provider backs the agent. The model is a neutral tier (`Model`)."""

    GEMINI = "gemini"


# Provider -> agent class. One line per provider.
_REGISTRY: dict[Provider, type[Agent]] = {
    Provider.GEMINI: GeminiAgent,
}


def create_agent(
    *,
    provider: Provider,
    api_key: str,
    model: Model,
    tools: list[Tool],
    terminators: list[Terminator],
    system_prompt: str,
    prefix_messages: list[Message],
    reasoning_effort: ReasoningEffort | None,
    max_steps: int,
    timeout_seconds: float,
) -> Agent:
    """Build the agent for ``provider`` at the ``model`` tier, forwarding the rest.

    The provider subclass is chosen from ``provider``; it maps the neutral ``model``
    tier to a concrete model id. All arguments are required.
    """
    try:
        cls = _REGISTRY[provider]
    except KeyError:
        raise ValueError(f"No agent registered for provider {provider!r}") from None

    return cls(
        api_key=api_key,
        model=model,
        tools=tools,
        terminators=terminators,
        system_prompt=system_prompt,
        prefix_messages=prefix_messages,
        reasoning_effort=reasoning_effort,
        max_steps=max_steps,
        timeout_seconds=timeout_seconds,
    )
