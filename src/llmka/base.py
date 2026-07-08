"""Abstract base for raw-HTTP, framework-free ReAct agents.

The ReAct loop is provider-agnostic and lives here as a concrete method. Each
provider subclass implements only the narrow hooks that actually differ:
endpoint/auth, request-body shape, response parsing, and tool-result formatting.
No LangChain, no LangGraph — only httpx.
"""

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import httpx

from .types import (
    AgentResult,
    ReasoningEffort,
    StepUsage,
    Terminator,
    TerminatorHandler,
    Tool,
    ToolCall,
    ToolHandler,
    TraceEvent,
    Verdict,
)

logger = logging.getLogger(__name__)


@dataclass
class ParsedStep:
    """Provider-neutral view of one model response.

    model_message is appended to the transcript verbatim, so it must stay in the
    provider's native shape. calls are normalized to dicts with at least "name" and
    "args"; a provider may attach extra keys (e.g. a call id) that its own
    _format_tool_results reads back.
    """

    model_message: dict
    thoughts: list[str] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)


class Agent[ModelT: StrEnum](ABC):
    """Base class for raw-HTTP ReAct agents.

    ``ModelT`` is each provider's model enum, so a wrong or bare model string is a
    type error at the call site rather than a 404 at runtime. Subclasses bind it and
    implement the abstract hooks; ``run`` and ``_react_loop`` are shared across all
    providers. Every constructor argument is required — callers state the full
    configuration explicitly.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: ModelT,
        tools: list[Tool],
        terminators: list[Terminator],
        system_prompt: str,
        reasoning_effort: ReasoningEffort | None,
        max_steps: int,
        timeout_seconds: float,
    ) -> None:
        self.api_key = api_key
        self.model: ModelT = model
        self.system_prompt = system_prompt
        self.tools = list(tools)
        self.terminators = list(terminators)
        self.reasoning_effort = reasoning_effort
        self.max_steps = max_steps
        self.timeout_seconds = timeout_seconds
        # Terminators are exposed to the model like any other tool, but validate the
        # submission (their names end the loop only when the verdict is accepted).
        self._tool_declarations = [t.declaration for t in self.tools] + [
            t.declaration for t in self.terminators
        ]
        self._tool_handlers = {t.declaration["name"]: t.handler for t in self.tools}
        self._terminator_validators = {
            t.declaration["name"]: t.validate for t in self.terminators
        }
        self._terminator_names = frozenset(self._terminator_validators)

    @abstractmethod
    def _endpoint(self) -> str:
        """Full URL for the generate call (may depend on self.model)."""

    @abstractmethod
    def _apply_auth(self, request_kwargs: dict) -> None:
        """Mutate httpx request kwargs (params/headers) to carry credentials."""

    @abstractmethod
    def _build_body(
        self,
        *,
        step: int,
        contents: list[dict],
        system_prompt: str,
        tool_declarations: list[dict] | None,
        cached_content: str | None,
        thinking_budget: int | None,
        allowed_tools: frozenset[str] | None,
    ) -> dict[str, Any]:
        """Build the JSON request body for one step."""

    @abstractmethod
    def _parse_step(self, data: dict) -> ParsedStep:
        """Extract the model message, thoughts, and tool calls from a response."""

    @abstractmethod
    def _parse_usage(self, data: dict, elapsed_ms: float) -> StepUsage:
        """Extract token usage / cost from a response."""

    @abstractmethod
    def _format_tool_results(self, calls: list[dict], results: list[str]) -> dict:
        """Build the transcript message carrying tool outputs back to the model."""

    @abstractmethod
    def _nudge_message(self, text: str) -> dict:
        """Build a transcript message that nudges the model to call a terminator."""

    def _resolve_thinking_budget(self, effort: ReasoningEffort | None) -> int | None:
        """Map a ReasoningEffort to a provider thinking budget. Default: unsupported."""
        return None

    async def _create_owned_cache(
        self,
        system_prompt: str,
        tool_declarations: list[dict] | None,
        ttl_seconds: int,
    ) -> str | None:
        """Create a provider cache for this call's lifetime. Default: unsupported."""
        raise NotImplementedError(f"{type(self).__name__} does not support cache_ttl")

    async def _delete_owned_cache(self, name: str) -> None:
        """Delete a cache created by _create_owned_cache. Default: no-op."""
        return None

    async def _generate(
        self, client: httpx.AsyncClient, body: dict
    ) -> tuple[dict, float]:
        request_kwargs: dict = {"json": body}
        self._apply_auth(request_kwargs)
        url = self._endpoint()
        t0 = time.monotonic()
        for attempt in range(3):
            resp = await client.post(url, **request_kwargs)
            if resp.status_code < 500:  # retry only server-side failures
                break
            await asyncio.sleep(2**attempt)
        resp.raise_for_status()
        return resp.json(), (time.monotonic() - t0) * 1000

    async def _call_tool(
        self, name: str, args: dict, handlers: dict[str, ToolHandler]
    ) -> str:
        try:
            return (
                await handlers[name](args)
                if name in handlers
                else f"Unknown tool: {name}"
            )
        except Exception as exc:
            # A raising tool must not kill the loop — feed the error back to the model.
            logger.warning("%s: tool %r raised: %s", type(self).__name__, name, exc)
            return f"Error: {exc}"

    async def _call_terminator(
        self, name: str, args: dict, validators: dict[str, TerminatorHandler]
    ) -> Verdict:
        try:
            return await validators[name](args)
        except Exception as exc:
            # A crashing validator rejects — surface the error as a hint.
            logger.warning(
                "%s: terminator %r raised: %s", type(self).__name__, name, exc
            )
            return Verdict(accepted=False, feedback=f"Error: {exc}")

    async def _dispatch(
        self,
        calls: list[dict],
        handlers: dict[str, ToolHandler],
        terminator_validators: dict[str, TerminatorHandler],
    ) -> list[str | Verdict]:
        async def one(c: dict) -> str | Verdict:
            if c["name"] in terminator_validators:
                return await self._call_terminator(
                    c["name"], c["args"], terminator_validators
                )
            return await self._call_tool(c["name"], c["args"], handlers)

        return list(await asyncio.gather(*[one(c) for c in calls]))

    async def _react_loop(
        self,
        *,
        client: httpx.AsyncClient,
        system_prompt: str,
        tool_declarations: list[dict] | None,
        tool_handlers: dict[str, ToolHandler],
        terminator_validators: dict[str, TerminatorHandler],
        contents: list[dict],
        terminators: frozenset[str],
        cached_content: str | None,
        thinking_budget: int | None,
        max_steps: int,
    ) -> AgentResult:
        all_contents = list(contents)
        all_tool_calls: list[ToolCall] = []
        steps: list[StepUsage] = []
        trace: list[TraceEvent] = []
        nudges_sent = 0
        nudge_active = False
        terminator_hit: str | None = None

        for step in range(max_steps):
            body = self._build_body(
                step=step,
                contents=all_contents,
                system_prompt=system_prompt,
                tool_declarations=tool_declarations,
                cached_content=cached_content,
                thinking_budget=thinking_budget,
                allowed_tools=terminators if nudge_active else None,
            )
            data, elapsed_ms = await self._generate(client, body)
            steps.append(self._parse_usage(data, elapsed_ms))

            parsed = self._parse_step(data)
            all_contents.append(parsed.model_message)
            for text in parsed.thoughts:
                trace.append(TraceEvent(step=step, type="thought", text=text))

            calls = parsed.calls
            if not calls:
                # No tool call. With terminators set, nudge up to twice
                # before giving up.
                if terminators and nudges_sent < 2:
                    nudges_sent += 1
                    nudge_active = True
                    nudge = (
                        f"You must call one of: {', '.join(sorted(terminators))}. "
                        "Do not return a bare text response."
                    )
                    logger.warning(
                        "%s: no tool call on step %d, nudge %d/2",
                        type(self).__name__,
                        step,
                        nudges_sent,
                    )
                    trace.append(TraceEvent(step=step, type="nudge", text=nudge))
                    all_contents.append(self._nudge_message(nudge))
                    continue
                break

            nudge_active = False
            outcomes = await self._dispatch(calls, tool_handlers, terminator_validators)
            # A terminator yields a Verdict; its feedback becomes the transcript result
            # and, when accepted, ends the loop. Regular tools yield their str result.
            result_texts: list[str] = []
            accepted_name: str | None = None
            for c, outcome in zip(calls, outcomes, strict=True):
                if isinstance(outcome, Verdict):
                    result_texts.append(
                        outcome.feedback
                        or ("accepted" if outcome.accepted else "rejected")
                    )
                    if outcome.accepted and accepted_name is None:
                        accepted_name = c["name"]
                else:
                    result_texts.append(outcome)

            all_tool_calls.extend(
                ToolCall(name=c["name"], args=c["args"]) for c in calls
            )
            for c in calls:
                trace.append(
                    TraceEvent(
                        step=step, type="tool_call", name=c["name"], args=c["args"]
                    )
                )
            for c, text in zip(calls, result_texts, strict=True):
                trace.append(
                    TraceEvent(step=step, type="tool_result", name=c["name"], text=text)
                )

            all_contents.append(self._format_tool_results(calls, result_texts))
            # Rejections do not break: the hint is already in the transcript, so the
            # model retries on the next step.
            if accepted_name is not None:
                terminator_hit = accepted_name
                break

        return AgentResult(
            contents=all_contents,
            tool_calls=all_tool_calls,
            terminator=terminator_hit,
            steps=steps,
            trace=trace,
        )

    async def run(
        self,
        contents: list[dict],
        *,
        cached_content: str | None = None,
        cache_ttl: int | None = None,
    ) -> AgentResult:
        """Run a ReAct loop over ``contents``; return the transcript + per-step usage.

        The agent's tools, system prompt, terminators, reasoning effort, and step
        budget come from the constructor; only the conversation and cache handling
        are per call.

        cache_ttl: creates and owns a provider cache for this call's lifetime.
        cached_content: externally managed cache handle (takes precedence over
            cache_ttl).
        """
        owned_cache: str | None = None
        if cached_content is None and cache_ttl is not None:
            cached_content = await self._create_owned_cache(
                self.system_prompt, self._tool_declarations, cache_ttl
            )
            owned_cache = cached_content

        thinking_budget = self._resolve_thinking_budget(self.reasoning_effort)

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            try:
                return await self._react_loop(
                    client=client,
                    system_prompt=self.system_prompt,
                    tool_declarations=self._tool_declarations,
                    tool_handlers=self._tool_handlers,
                    terminator_validators=self._terminator_validators,
                    contents=contents,
                    terminators=self._terminator_names,
                    cached_content=cached_content,
                    thinking_budget=thinking_budget,
                    max_steps=self.max_steps,
                )
            finally:
                if owned_cache:
                    await self._delete_owned_cache(owned_cache)
