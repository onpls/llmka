"""OpenAI ReAct agent over the Responses API, using httpx directly.

The Responses API (not Chat Completions) is used on purpose: it preserves the model's
reasoning across a tool round-trip. We ask for ``reasoning.encrypted_content`` and
replay the model's own output items verbatim on the next turn — the same trick the
Gemini adapter uses for thought signatures. Chat Completions drops reasoning between
tool turns, which degrades reasoning models.

Requests use ``store: True`` (OpenAI's default): automatic prompt caching only
populates for stored requests, so a stateless ``store: False`` would forfeit every
cache hit. The trade-off is that OpenAI retains the responses server-side (~30 days).

Caching is implicit by default. ``setup_cache`` opts into *explicit* caching: instead of
creating a remote cache (OpenAI has no such endpoint), it marks the fixed prefix with a
per-request cache breakpoint so that prefix is the deliberate cache unit. Either way,
cache reads bill at the cheaper rate and cache writes bill at 1.25x input, per run.
"""

import hashlib
import json
import logging
from dataclasses import dataclass
from typing import Any

from .base import Agent, ParsedStep
from .messages import Message, Text, ToolResult
from .results import CacheSetup, Pricing, StepUsage, ToolCall
from .types import Model, ReasoningEffort

logger = logging.getLogger(__name__)

_API_BASE = "https://api.openai.com/v1"

# Explicit prompt caching on GPT-5.6: a request-level breakpoint over the fixed prefix,
# not a remote cache resource. The prefix must clear the provider minimum, and the only
# supported cache TTL is "30m".
_CACHE_MIN_TOKENS = 1024
_CACHE_TTL = "30m"


@dataclass(frozen=True)
class _ModelSpec:
    """The id and pricing for one capability tier.

    Pricing needs the input, cached-input, and cache-write rates (GPT-5.6 bills cache
    writes at 1.25x input); there is no per-hour storage fee, since OpenAI caching bills
    per run rather than for held storage.
    """

    id: str
    pricing: Pricing


# Pricing is USD per 1M tokens. The GPT-5.6 family are all reasoning models; cached
# input reads at ~1/10 of input, and a cache write costs 1.25x input (billed per run for
# both implicit and explicit caching). Verify rates against the live pricing page.
_SPECS: dict[Model, _ModelSpec] = {
    Model.FLAGSHIP: _ModelSpec("gpt-5.6-sol", Pricing(5.00, 0.50, 30.00, 6.25)),
    Model.WORKHORSE: _ModelSpec("gpt-5.6-terra", Pricing(2.50, 0.25, 15.00, 3.125)),
    Model.CHEAP: _ModelSpec("gpt-5.6-luna", Pricing(1.00, 0.10, 6.00, 1.25)),
}


class OpenAIAgent(Agent):
    """OpenAI ReAct agent over the Responses API."""

    # Base resolves self.model_id from this; derived from the single spec table.
    models = {tier: spec.id for tier, spec in _SPECS.items()}

    # GPT-5.6 accepts none/low/medium/high/xhigh/max. The old GPT-5 'minimal' is gone,
    # so NONE must map to 'none' — sending 'minimal' is rejected outright. Our scale has
    # no separate rung for 'xhigh', so MAX takes the model's top setting.
    _EFFORT_MAP: dict[ReasoningEffort, str] = {
        ReasoningEffort.NONE: "none",
        ReasoningEffort.LOW: "low",
        ReasoningEffort.MEDIUM: "medium",
        ReasoningEffort.HIGH: "high",
        ReasoningEffort.MAX: "max",
    }

    # Flipped on by setup_cache when the fixed prefix is worth an explicit cache
    # breakpoint. Until then, caching stays fully implicit.
    _explicit_cache: bool = False

    @property
    def _spec(self) -> _ModelSpec:
        return _SPECS.get(self.model, _SPECS[Model.WORKHORSE])

    def _cache_min_tokens(self) -> int:
        return _CACHE_MIN_TOKENS

    def _endpoint(self) -> str:
        return f"{_API_BASE}/responses"

    def _apply_auth(self, request_kwargs: dict) -> None:
        request_kwargs.setdefault("headers", {})["Authorization"] = (
            f"Bearer {self.api_key}"
        )

    def _resolve_thinking_budget(  # type: ignore[override]
        self, effort: ReasoningEffort | None
    ) -> str | None:
        # OpenAI takes an effort enum, not a token budget. The base passes this value
        # straight through to _build_body without treating it as an int.
        return None if effort is None else self._EFFORT_MAP[effort]

    def _pricing(self) -> Pricing:
        return self._spec.pricing

    async def setup_cache(self, *, ttl_seconds: int) -> CacheSetup:
        """Turn on explicit prefix caching for later runs (no remote resource created).

        OpenAI has no create-a-cache endpoint; explicit caching is a per-request
        breakpoint over the fixed prefix. This counts the prefix and, if it clears the
        minimum, flips the agent into explicit mode so every ``run()`` marks the prefix
        with a cache breakpoint (see ``_build_body``). There is no up-front charge — the
        1.25x write lands on the first run's ``AgentResult``; later runs read cheaply.

        The breakpoint is anchored on the last user turn in ``prefix_messages``, so a
        prefix that clears the size minimum but has no user turn (or none at all) stays
        implicit and this returns an uncached setup. ``ttl_seconds`` is advisory: OpenAI
        only supports a "30m" cache TTL. Returns a ``CacheSetup`` either way, so callers
        can invoke this on any provider without branching.
        """
        min_tokens = self._cache_min_tokens()
        tokens = await self.count_tokens(self.prefix_messages)
        if tokens < min_tokens or self._breakpoint_anchor() is None:
            self._explicit_cache = False
            return CacheSetup(tokens=tokens, min_tokens=min_tokens, name=None)
        if ttl_seconds != 1800:
            logger.info(
                "OpenAIAgent: cache TTL is fixed at %s; ignoring ttl_seconds=%d",
                _CACHE_TTL,
                ttl_seconds,
            )
        self._explicit_cache = True
        return CacheSetup(tokens=tokens, min_tokens=min_tokens, name=None, active=True)

    def _parse_usage(self, data: dict, elapsed_ms: float) -> StepUsage:
        u = data.get("usage", {})
        in_tok = u.get("input_tokens", 0)
        out_tok = u.get("output_tokens", 0)
        details = u.get("input_tokens_details", {})
        cached = details.get("cached_tokens", 0)
        # Cache writes bill at 1.25x input on GPT-5.6 — for implicit caching too, so
        # this is read whether or not explicit mode is on. Absent on older models.
        writes = details.get("cache_write_tokens", 0)
        return StepUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached,
            elapsed_ms=elapsed_ms,
            cost_usd=self._spec.pricing.usage_cost(in_tok, cached, out_tok, writes),
        )

    def _to_input(self, msg: Message) -> list[dict]:
        """Turn one neutral Message into zero or more Responses ``input`` items."""
        if msg.raw is not None:
            # Replay the model's own output items (reasoning with encrypted_content plus
            # function_call items with call_id). Responses requires these echoed back so
            # the chain-of-thought survives the tool round-trip.
            return list(msg.raw.get("items", []))
        if msg.role == "tool":
            # Tool results are their own item type, keyed by the call_id we echo back.
            return [
                {
                    "type": "function_call_output",
                    "call_id": p.id,
                    "output": p.content,
                }
                for p in msg.parts
                if isinstance(p, ToolResult)
            ]
        role = "assistant" if msg.role == "assistant" else "user"
        text = "".join(p.text for p in msg.parts if isinstance(p, Text))
        return [{"role": role, "content": text}]

    def _breakpoint_anchor(self) -> Message | None:
        """The prefix turn to mark as the cache boundary: the last user turn in it.

        OpenAI cache breakpoints attach to input (user) content blocks, so the marker
        rides the last user turn of the fixed prefix — typically the document. None if
        the prefix has no user turn, in which case explicit caching can't be anchored.
        """
        for msg in reversed(self.prefix_messages):
            if msg.role == "user":
                return msg
        return None

    def _with_breakpoint(self, items: list[dict]) -> list[dict]:
        """Rewrite a plain user item's string content into a marked block.

        The anchor is always a plain user turn (one item, string content), so marking
        its last block puts the cache breakpoint at the end of the fixed prefix.
        """
        marked = list(items)
        item = dict(marked[-1])
        item["content"] = [
            {
                "type": "input_text",
                "text": item.get("content", ""),
                "prompt_cache_breakpoint": {"mode": "explicit"},
            }
        ]
        marked[-1] = item
        return marked

    def _build_input(self, messages: list[Message]) -> list[dict]:
        """Serialize messages to Responses ``input`` items, marking the breakpoint.

        In explicit mode the anchor turn (see ``_breakpoint_anchor``) carries a
        ``prompt_cache_breakpoint``; otherwise this is a plain flatten through
        ``_to_input``.
        """
        anchor = self._breakpoint_anchor() if self._explicit_cache else None
        items: list[dict] = []
        for msg in messages:
            serialized = self._to_input(msg)
            if msg is anchor:
                serialized = self._with_breakpoint(serialized)
            items.extend(serialized)
        return items

    def _prompt_cache_key(self) -> str | None:
        """A stable key over the fixed prefix (system prompt + tools + prefix_messages).

        OpenAI's automatic prompt caching is best-effort: without a key, repeated runs
        can route to different backends and miss the cache. Pinning a key that stays
        constant for a given prefix keeps them on one cache (a run with different tools
        or system prompt hashes differently and gets its own). Gemini needs no such key.
        """
        prefix = [self._to_input(m) for m in self.prefix_messages]
        if not (self.system_prompt or self._tool_declarations or prefix):
            return None
        blob = json.dumps(
            [self.system_prompt, self._tool_declarations, prefix],
            sort_keys=True,
            default=str,
        )
        return "llmka-" + hashlib.sha256(blob.encode()).hexdigest()[:16]

    def _build_body(  # type: ignore[override]  # thinking_budget is an effort str here
        self,
        *,
        step: int,
        messages: list[Message],
        system_prompt: str,
        tool_declarations: list[dict] | None,
        cached_content: str | None,  # always None here; OpenAI has no explicit cache
        thinking_budget: str | None,
        allowed_tools: frozenset[str] | None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model_id,
            "instructions": system_prompt,
            "input": self._build_input(messages),
            # store=True (OpenAI's default) so automatic prompt caching populates; it
            # does not for stateless requests. We still replay reasoning ourselves
            # (below) rather than use previous_response_id, so the loop is unchanged.
            "store": True,
            "include": ["reasoning.encrypted_content"],
        }
        if tool_declarations:
            body["tools"] = [
                {
                    "type": "function",
                    "name": d["name"],
                    "description": d["description"],
                    "parameters": d["parameters"],
                }
                for d in tool_declarations
            ]

        # tool_choice mirrors Gemini's forced-tool logic: require a call after a nudge
        # (allowed_tools set) or on the first turn when tools are available.
        if allowed_tools is not None or (tool_declarations and step == 0):
            body["tool_choice"] = "required"

        if thinking_budget is not None:
            body["reasoning"] = {"effort": thinking_budget}

        # Pin caching to the fixed prefix so repeated runs actually hit it (required on
        # GPT-5.6 for reliable matching, for implicit and explicit alike).
        cache_key = self._prompt_cache_key()
        if cache_key is not None:
            body["prompt_cache_key"] = cache_key

        # Explicit mode: cache only the marked prefix breakpoint, nothing auto-placed.
        if self._explicit_cache:
            body["prompt_cache_options"] = {"mode": "explicit", "ttl": _CACHE_TTL}

        return body

    def _parse_step(self, data: dict) -> ParsedStep:
        output = data.get("output", [])
        thoughts = [
            s["text"]
            for it in output
            if it.get("type") == "reasoning"
            for s in it.get("summary", [])
            if "text" in s
        ]
        parts: list = []
        for it in output:
            if it.get("type") == "function_call":
                parts.append(
                    ToolCall(
                        name=it["name"],
                        args=json.loads(it.get("arguments") or "{}"),
                        id=it["call_id"],
                    )
                )
            elif it.get("type") == "message":
                parts += [
                    Text(c["text"])
                    for c in it.get("content", [])
                    if c.get("type") == "output_text"
                ]
        # Keep the raw output items so _to_input can replay them (reasoning + calls).
        return ParsedStep(
            message=Message("assistant", parts, raw={"items": output}),
            thoughts=thoughts,
        )

    async def count_tokens(self, messages: list[Message] | None = None) -> int:
        """Exact token count for the prefix (system prompt + tools) plus any messages.

        Uses the Responses input-tokens endpoint. Mirrors Gemini's count_tokens so the
        public surface is symmetric.
        """
        body: dict[str, Any] = {
            "model": self.model_id,
            "instructions": self.system_prompt,
            "input": [item for m in (messages or []) for item in self._to_input(m)],
        }
        if self._tool_declarations:
            body["tools"] = [
                {
                    "type": "function",
                    "name": d["name"],
                    "description": d["description"],
                    "parameters": d["parameters"],
                }
                for d in self._tool_declarations
            ]
        resp = await self._request(
            "POST", f"{_API_BASE}/responses/input_tokens", json=body
        )
        return resp.json()["input_tokens"]
