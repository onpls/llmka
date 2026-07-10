"""One entry point that picks the provider subclass from the ``provider`` enum.

``create_agent`` saves callers from importing a provider class directly: it looks up the
agent class for ``provider`` and forwards the config (a model tier plus the rest). The
provider classes are still the real core; this is a thin convenience layer over a small
registry.
"""

from enum import StrEnum

import httpx

from .base import Agent
from .fallback import FailoverHook, FallbackAgent
from .gemini import GeminiAgent
from .messages import Message
from .openai import OpenAIAgent
from .tools import Terminator, Tool
from .types import Model, ReasoningEffort


class Provider(StrEnum):
    """Which provider backs the agent. The model tier (`Model`) is passed separately."""

    GEMINI = "gemini"
    OPENAI = "openai"


# Provider -> agent class. One line per provider.
_REGISTRY: dict[Provider, type[Agent]] = {
    Provider.GEMINI: GeminiAgent,
    Provider.OPENAI: OpenAIAgent,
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

    The provider subclass is chosen from ``provider`` and maps the ``model`` tier to a
    real model id. All arguments are required.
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


def create_agent_with_fallback(
    *,
    provider: Provider,
    fallback_provider: Provider,
    api_key: str,
    fallback_api_key: str,
    model: Model,
    tools: list[Tool],
    terminators: list[Terminator],
    system_prompt: str,
    prefix_messages: list[Message],
    reasoning_effort: ReasoningEffort | None,
    max_steps: int,
    timeout_seconds: float,
    retry_on: tuple[type[BaseException], ...] = (httpx.HTTPError,),
    on_failover: FailoverHook | None = None,
) -> FallbackAgent:
    """Build a primary + fallback agent from the same config and wrap them.

    The two agents differ only in ``provider``/``api_key`` (the keys differ because a
    Gemini key and an OpenAI key are not interchangeable); everything else — the neutral
    ``model`` tier, tools, terminators, prompt — is shared, so the two runs are
    behaviorally interchangeable. When the primary provider's API raises anything in
    ``retry_on`` (any ``httpx`` error by default), the run is retried on the fallback.
    ``on_failover`` is a callback (sync or async) invoked with the primary's exception
    when a failover happens — use it to log or notify a monitoring system. See
    ``FallbackAgent`` for the failover semantics (notably: tools may run twice).
    """
    primary = create_agent(
        provider=provider,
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
    fallback = create_agent(
        provider=fallback_provider,
        api_key=fallback_api_key,
        model=model,
        tools=tools,
        terminators=terminators,
        system_prompt=system_prompt,
        prefix_messages=prefix_messages,
        reasoning_effort=reasoning_effort,
        max_steps=max_steps,
        timeout_seconds=timeout_seconds,
    )
    return FallbackAgent(primary, fallback, retry_on=retry_on, on_failover=on_failover)
