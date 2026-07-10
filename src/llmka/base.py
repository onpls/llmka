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
from typing import Any

import httpx

from .messages import Message, Text, ToolResult
from .results import (
    AgentResult,
    CacheExpiredError,
    CacheSetup,
    Pricing,
    StepUsage,
    ToolCall,
    TraceEvent,
)
from .tools import (
    Terminator,
    TerminatorHandler,
    Tool,
    ToolHandler,
    Verdict,
)
from .types import Model, ReasoningEffort

logger = logging.getLogger(__name__)


@dataclass
class ParsedStep:
    """Provider-neutral view of one model response.

    ``message`` is the assistant turn (text + any tool calls) to append to the
    transcript; ``thoughts`` is reasoning text surfaced only in the trace.
    """

    message: Message
    thoughts: list[str] = field(default_factory=list)


@dataclass
class _StepOutcome:
    """Result of dispatching one step's tool calls.

    ``tool_message`` is the tool turn to append; ``accepted_name`` is the terminator
    that accepted the submission (ends the loop) or None.
    """

    tool_message: Message
    tool_calls: list[ToolCall]
    trace_events: list[TraceEvent]
    accepted_name: str | None


class Agent(ABC):
    """Base class for raw-HTTP ReAct agents.

    ``model`` is a provider-neutral capability tier (`Model`); each subclass maps it to
    a concrete API id via the ``models`` class attribute. Subclasses implement the
    abstract hooks; ``run`` and ``_react_loop`` are shared across all providers. Every
    constructor argument is required — callers state the full configuration explicitly.
    """

    # Provider fills this: capability tier -> concrete API model id.
    models: dict[Model, str] = {}

    def __init__(
        self,
        *,
        api_key: str,
        model: Model,
        tools: list[Tool],
        terminators: list[Terminator],
        system_prompt: str,
        prefix_messages: list[Message],
        reasoning_effort: ReasoningEffort | None,
        max_steps: int,
        timeout_seconds: float,
    ) -> None:
        self.api_key = api_key
        self.model = model
        try:
            self.model_id = self.models[model]
        except KeyError:
            raise ValueError(
                f"{type(self).__name__} has no model for tier {model}"
            ) from None
        self.system_prompt = system_prompt
        # Fixed starting messages, prepended to every run. When a cache is set up they
        # are baked into the cached prefix (so not re-sent); otherwise prepended inline.
        self.prefix_messages = list(prefix_messages)
        self.tools = list(tools)
        self.terminators = list(terminators)
        self.reasoning_effort = reasoning_effort
        self.max_steps = max_steps
        self.timeout_seconds = timeout_seconds
        # Prefix cache handle (system prompt + tools). Set up explicitly via
        # setup_cache()/use_cache(); run() only references it, never creates it. The
        # cache auto-expires at its TTL, so there's no teardown step. _cache_expiry is
        # the monotonic deadline for an owned cache (None when unknown/uncached); run()
        # raises CacheExpiredError past it.
        self._cache_name: str | None = None
        self._cache_expiry: float | None = None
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
        messages: list[Message],
        system_prompt: str,
        tool_declarations: list[dict] | None,
        cached_content: str | None,
        thinking_budget: int | None,
        allowed_tools: frozenset[str] | None,
    ) -> dict[str, Any]:
        """Serialize the neutral messages + config into the provider request body."""

    @abstractmethod
    def _parse_step(self, data: dict) -> ParsedStep:
        """Parse a response into a neutral assistant message + thoughts."""

    @abstractmethod
    def _parse_usage(self, data: dict, elapsed_ms: float) -> StepUsage:
        """Extract token usage / cost from a response."""

    def _resolve_thinking_budget(self, effort: ReasoningEffort | None) -> int | None:
        """Map a ReasoningEffort to a provider thinking budget. Default: unsupported."""
        return None

    async def _create_owned_cache(
        self,
        system_prompt: str,
        tool_declarations: list[dict] | None,
        prefix_messages: list[Message],
        ttl_seconds: int,
    ) -> tuple[str, int]:
        """Create a provider cache of the prefix; return (handle, cached token count).

        The prefix is the system prompt + tools + ``prefix_messages``. Raises
        httpx.HTTPStatusError if it is too small (or on other errors); setup_cache
        handles that. Default: unsupported.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support caching")

    async def count_tokens(self, messages: list[Message] | None = None) -> int:
        """Count tokens for the prefix (system prompt + tools) + optional messages.

        Default: unsupported. Providers implement it (Gemini via its countTokens
        endpoint); some may only estimate.
        """
        raise NotImplementedError(f"{type(self).__name__} cannot count tokens")

    def _cache_min_tokens(self) -> int:
        """Provider minimum prompt tokens for caching. Default: 0 (no minimum)."""
        return 0

    def _pricing(self) -> Pricing | None:
        """The model's pricing, for cost estimates. Default: unknown."""
        return None

    async def setup_cache(self, *, ttl_seconds: int) -> CacheSetup:
        """Create a cache of the prefix (system prompt + tools) and use it for runs.

        Explicit — nothing is cached until you call this. Tries to create the cache; the
        create response carries the prefix token count, so no extra call is needed on
        success. If the create is rejected (usually the prefix is below the provider
        minimum) it falls back to count_tokens() to report the count and runs uncached.
        Returns a `CacheSetup` either way; a created handle is reused by every run().

        Billing note: storage is charged for the full ``ttl_seconds`` (Gemini bills the
        TTL you set, not actual time, and deleting early does not reduce it), so pick a
        TTL that matches how long you'll use the cache. The cache auto-expires at TTL;
        there is no teardown.
        """
        min_tokens = self._cache_min_tokens()
        try:
            name, tokens = await self._create_owned_cache(
                self.system_prompt,
                self._tool_declarations,
                self.prefix_messages,
                ttl_seconds,
            )
        except httpx.HTTPStatusError as exc:
            # Usually the prefix is too small — count it so the caller sees why.
            tokens = await self.count_tokens(self.prefix_messages)
            logger.info(
                "%s: cache not created (%s); prefix %d tokens < min %d — uncached",
                type(self).__name__,
                exc.response.status_code,
                tokens,
                min_tokens,
            )
            self._cache_name = None
            self._cache_expiry = None
            return CacheSetup(tokens=tokens, min_tokens=min_tokens, name=None)

        self._cache_name = name
        self._cache_expiry = time.monotonic() + ttl_seconds

        pricing = self._pricing()
        write_cost, storage_cost = (
            pricing.cache_setup_cost(tokens, ttl_seconds) if pricing else (0.0, 0.0)
        )
        logger.info(
            "%s: cache created — %d tokens, %ds TTL; est. cost $%.5f "
            "(write $%.5f + storage $%.5f for the full TTL)",
            type(self).__name__,
            tokens,
            ttl_seconds,
            write_cost + storage_cost,
            write_cost,
            storage_cost,
        )
        return CacheSetup(
            tokens=tokens,
            min_tokens=min_tokens,
            name=name,
            ttl_seconds=ttl_seconds,
            write_cost_usd=write_cost,
            storage_cost_usd=storage_cost,
        )

    def use_cache(self, name: str) -> None:
        """Attach an externally-created cache handle for run() to reference.

        Its TTL is unknown here, so run() does not check it for expiry.
        """
        self._cache_name = name
        self._cache_expiry = None

    async def _request(
        self,
        method: str,
        url: str,
        *,
        json: dict | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> httpx.Response:
        """Send one authed HTTP request, retrying 5xx and surfacing the error body.

        Pass ``client`` to reuse an open connection (the ReAct loop does this across
        steps); otherwise a short-lived client is opened and closed for this call.
        """
        kwargs: dict = {} if json is None else {"json": json}
        self._apply_auth(kwargs)
        owns = client is None
        client = client or httpx.AsyncClient(timeout=self.timeout_seconds)
        try:
            resp = await client.request(method, url, **kwargs)
            for retry in range(1, 3):  # up to two retries on server-side failures
                if resp.status_code < 500:
                    break
                await asyncio.sleep(2 ** (retry - 1))  # backoff 1s then 2s
                resp = await client.request(method, url, **kwargs)
            if resp.is_error:
                # Surface the provider's error body — a bare status hides the reason.
                raise httpx.HTTPStatusError(
                    f"{resp.status_code} {resp.reason_phrase}: {resp.text}",
                    request=resp.request,
                    response=resp,
                )
            return resp
        finally:
            if owns:
                await client.aclose()

    async def _generate(
        self, client: httpx.AsyncClient, body: dict
    ) -> tuple[dict, float]:
        t0 = time.monotonic()
        resp = await self._request("POST", self._endpoint(), json=body, client=client)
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
        calls: list[ToolCall],
        handlers: dict[str, ToolHandler],
        terminator_validators: dict[str, TerminatorHandler],
    ) -> list[str | Verdict]:
        async def one(c: ToolCall) -> str | Verdict:
            if c.name in terminator_validators:
                return await self._call_terminator(
                    c.name, c.args, terminator_validators
                )
            return await self._call_tool(c.name, c.args, handlers)

        return list(await asyncio.gather(*[one(c) for c in calls]))

    @staticmethod
    def _nudge_text(terminators: frozenset[str]) -> str:
        return (
            f"You must call one of: {', '.join(sorted(terminators))}. "
            "Do not return a bare text response."
        )

    async def _process_calls(
        self,
        *,
        step: int,
        calls: list[ToolCall],
        tool_handlers: dict[str, ToolHandler],
        terminator_validators: dict[str, TerminatorHandler],
    ) -> _StepOutcome:
        """Dispatch a step's calls into a tool turn + trace, flagging any acceptance.

        A terminator yields a Verdict; its feedback becomes the transcript result and,
        when accepted, names the loop's end. Regular tools yield their str result.
        Rejections do not end the loop — the hint is in the transcript for next step.
        """
        outcomes = await self._dispatch(calls, tool_handlers, terminator_validators)
        result_texts: list[str] = []
        accepted_name: str | None = None
        for c, outcome in zip(calls, outcomes, strict=True):
            if isinstance(outcome, Verdict):
                result_texts.append(
                    outcome.feedback or ("accepted" if outcome.accepted else "rejected")
                )
                if outcome.accepted and accepted_name is None:
                    accepted_name = c.name
            else:
                result_texts.append(outcome)

        trace_events = [
            TraceEvent(step=step, type="tool_call", name=c.name, args=c.args)
            for c in calls
        ] + [
            TraceEvent(step=step, type="tool_result", name=c.name, text=text)
            for c, text in zip(calls, result_texts, strict=True)
        ]
        tool_message = Message(
            "tool",
            [
                ToolResult(id=c.id, name=c.name, content=text)
                for c, text in zip(calls, result_texts, strict=True)
            ],
        )
        return _StepOutcome(
            tool_message=tool_message,
            tool_calls=list(calls),
            trace_events=trace_events,
            accepted_name=accepted_name,
        )

    async def _react_loop(
        self,
        *,
        client: httpx.AsyncClient,
        system_prompt: str,
        tool_declarations: list[dict] | None,
        tool_handlers: dict[str, ToolHandler],
        terminator_validators: dict[str, TerminatorHandler],
        messages: list[Message],
        terminators: frozenset[str],
        cached_content: str | None,
        thinking_budget: int | None,
        max_steps: int,
    ) -> AgentResult:
        all_contents: list[Message] = list(messages)
        all_tool_calls: list[ToolCall] = []
        steps: list[StepUsage] = []
        trace: list[TraceEvent] = []
        nudges_sent = 0
        nudge_active = False
        terminator_hit: str | None = None

        for step in range(max_steps):
            body = self._build_body(
                step=step,
                messages=all_contents,
                system_prompt=system_prompt,
                tool_declarations=tool_declarations,
                cached_content=cached_content,
                thinking_budget=thinking_budget,
                allowed_tools=terminators if nudge_active else None,
            )
            data, elapsed_ms = await self._generate(client, body)
            steps.append(self._parse_usage(data, elapsed_ms))

            parsed = self._parse_step(data)
            all_contents.append(parsed.message)
            for text in parsed.thoughts:
                trace.append(TraceEvent(step=step, type="thought", text=text))

            calls = [p for p in parsed.message.parts if isinstance(p, ToolCall)]
            if not calls:
                # No tool call. With terminators set, nudge up to twice then give up.
                if terminators and nudges_sent < 2:
                    nudges_sent += 1
                    nudge_active = True
                    nudge = self._nudge_text(terminators)
                    logger.warning(
                        "%s: no tool call on step %d, nudge %d/2",
                        type(self).__name__,
                        step,
                        nudges_sent,
                    )
                    trace.append(TraceEvent(step=step, type="nudge", text=nudge))
                    all_contents.append(Message("user", [Text(nudge)]))
                    continue
                break

            nudge_active = False
            outcome = await self._process_calls(
                step=step,
                calls=calls,
                tool_handlers=tool_handlers,
                terminator_validators=terminator_validators,
            )
            all_tool_calls.extend(outcome.tool_calls)
            trace.extend(outcome.trace_events)
            all_contents.append(outcome.tool_message)
            if outcome.accepted_name is not None:
                terminator_hit = outcome.accepted_name
                break

        return AgentResult(
            contents=all_contents,
            tool_calls=all_tool_calls,
            terminator=terminator_hit,
            steps=steps,
            trace=trace,
        )

    async def run(self, messages: list[Message]) -> AgentResult:
        """Run a ReAct loop over ``messages``; return the transcript + per-step usage.

        The full configuration — tools, system prompt, terminators, reasoning effort,
        step budget — comes from the constructor; ``run`` takes only the conversation
        and does no cache I/O. It references a prefix cache only if one was set up
        explicitly via ``setup_cache()`` / ``use_cache()``.

        Raises ``CacheExpiredError`` if a cache set up via ``setup_cache`` has passed
        its TTL — call ``setup_cache`` again (or drop the cache) and retry.
        """
        if (
            self._cache_name is not None
            and self._cache_expiry is not None
            and time.monotonic() >= self._cache_expiry
        ):
            raise CacheExpiredError(
                f"cache {self._cache_name} passed its TTL; call setup_cache() again"
            )

        # The fixed prefix messages are baked into the cache when one is active;
        # otherwise they are prepended inline so the model still sees them.
        if self._cache_name is None:
            messages = [*self.prefix_messages, *messages]

        thinking_budget = self._resolve_thinking_budget(self.reasoning_effort)

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            return await self._react_loop(
                client=client,
                system_prompt=self.system_prompt,
                tool_declarations=self._tool_declarations,
                tool_handlers=self._tool_handlers,
                terminator_validators=self._terminator_validators,
                messages=messages,
                terminators=self._terminator_names,
                cached_content=self._cache_name,
                thinking_budget=thinking_budget,
                max_steps=self.max_steps,
            )
