"""Base class for raw-HTTP ReAct agents.

The ReAct loop lives here and is shared by every provider. A subclass only fills in
what differs: the endpoint, auth, request body, and response parsing. No LangChain or
LangGraph — just httpx.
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
    """One model response, in neutral form.

    ``message`` is the assistant turn (text and any tool calls) to add to the
    transcript; ``thoughts`` is reasoning text shown only in the trace.
    """

    message: Message
    thoughts: list[str] = field(default_factory=list)


@dataclass
class _StepOutcome:
    """What one step's tool calls produced.

    ``tool_message`` is the tool turn to add to the transcript; ``accepted_name`` is
    the terminator that accepted (which ends the loop), or None.
    """

    tool_message: Message
    tool_calls: list[ToolCall]
    trace_events: list[TraceEvent]
    accepted_name: str | None


class Agent(ABC):
    """Base class for raw-HTTP ReAct agents.

    ``model`` is a capability tier (`Model`); each subclass maps it to a real API id via
    the ``models`` attribute. Subclasses fill in the abstract hooks; ``run`` and the
    loop are shared. Every constructor argument is required — you pass the full config.
    """

    # Provider fills this: tier -> real API model id.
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
        # Fixed messages added to the start of every run. If a cache is set up they go
        # into the cache (not re-sent each run); otherwise they're added inline.
        self.prefix_messages = list(prefix_messages)
        self.tools = list(tools)
        self.terminators = list(terminators)
        self.reasoning_effort = reasoning_effort
        self.max_steps = max_steps
        self.timeout_seconds = timeout_seconds
        # Prefix cache handle. Created only by setup_cache()/use_cache(); run() just
        # reads it. The cache expires on its own at the TTL, so there's nothing to tear
        # down. _cache_expiry is when a cache we own expires (None if unknown); past it,
        # run() raises CacheExpiredError.
        self._cache_name: str | None = None
        self._cache_expiry: float | None = None
        # Terminators look like tools to the model, but they validate the submission —
        # their name ends the loop only when the verdict is accepted.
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
        """Full URL for the generate call."""

    @abstractmethod
    def _apply_auth(self, request_kwargs: dict) -> None:
        """Add credentials (params or headers) to the httpx request kwargs."""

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
        """Turn the neutral messages and config into the provider request body."""

    @abstractmethod
    def _parse_step(self, data: dict) -> ParsedStep:
        """Turn a response into a neutral assistant message plus thoughts."""

    @abstractmethod
    def _parse_usage(self, data: dict, elapsed_ms: float) -> StepUsage:
        """Read token usage and cost from a response."""

    def _resolve_thinking_budget(self, effort: ReasoningEffort | None) -> int | None:
        """Map a ReasoningEffort to a thinking budget. Default: not supported."""
        return None

    async def _create_owned_cache(
        self,
        system_prompt: str,
        tool_declarations: list[dict] | None,
        prefix_messages: list[Message],
        ttl_seconds: int,
    ) -> tuple[str, int]:
        """Cache the prefix; return (handle, token count).

        The prefix is the system prompt + tools + ``prefix_messages``. Raises
        httpx.HTTPStatusError if the prefix is too small (or on other errors);
        setup_cache handles that. Default: not supported.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support caching")

    async def count_tokens(self, messages: list[Message] | None = None) -> int:
        """Count tokens for the prefix (system prompt + tools) plus any messages.

        Default: not supported. Providers add it (Gemini uses its countTokens
        endpoint); some may only estimate.
        """
        raise NotImplementedError(f"{type(self).__name__} cannot count tokens")

    def _cache_min_tokens(self) -> int:
        """Smallest prefix that can be cached. Default: 0 (no minimum)."""
        return 0

    def _pricing(self) -> Pricing | None:
        """The model's pricing, for cost estimates. Default: unknown."""
        return None

    async def setup_cache(self, *, ttl_seconds: int) -> CacheSetup:
        """Cache the prefix (system prompt + tools + prefix_messages) for reuse in runs.

        Nothing is cached until you call this. It tries to create the cache; the reply
        carries the token count, so on success there's no extra call. If the create is
        rejected (usually the prefix is below the provider minimum), it falls back to
        count_tokens() to report the size and runs without a cache. Returns a
        `CacheSetup` either way; the handle is reused by every run().

        Billing: storage is charged for the whole ``ttl_seconds`` up front (Gemini bills
        the TTL you set, and deleting early doesn't refund it), so pick a TTL that fits
        how long you'll use the cache. It expires on its own — there's no teardown.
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
        """Use a cache someone else created, by handle.

        We don't know its TTL, so run() won't check it for expiry.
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
        """Make one authenticated request, retrying on 5xx and raising the error body.

        Pass ``client`` to reuse an open connection (the loop does this across steps);
        otherwise a short-lived client is opened and closed here.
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
                # Include the response body — a bare status code hides the reason.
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
            # Don't let a raising tool kill the loop — send the error back to the model.
            logger.warning("%s: tool %r raised: %s", type(self).__name__, name, exc)
            return f"Error: {exc}"

    async def _call_terminator(
        self, name: str, args: dict, validators: dict[str, TerminatorHandler]
    ) -> Verdict:
        try:
            return await validators[name](args)
        except Exception as exc:
            # A crashing validator rejects; send the error back as a hint.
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
        """Run a step's calls, build the tool turn and trace, and flag any acceptance.

        A terminator returns a Verdict: its feedback becomes the tool result, and an
        accepted one ends the loop. Regular tools return their str result. A rejection
        doesn't end the loop — the hint is in the transcript, so the model retries next.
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
        """Run the ReAct loop over ``messages``; return the transcript and usage.

        Everything else — tools, system prompt, terminators, reasoning effort, step
        budget — comes from the constructor. ``run`` takes only the conversation and
        does no cache I/O; it uses a prefix cache only if one was set up with
        ``setup_cache()`` or ``use_cache()``.

        Raises ``CacheExpiredError`` if a ``setup_cache`` cache passed its TTL. Call
        ``setup_cache`` again (or drop the cache) and retry.
        """
        if (
            self._cache_name is not None
            and self._cache_expiry is not None
            and time.monotonic() >= self._cache_expiry
        ):
            raise CacheExpiredError(
                f"cache {self._cache_name} passed its TTL; call setup_cache() again"
            )

        # When a cache is active the prefix is already in it; otherwise add it inline
        # so the model still sees it.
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
