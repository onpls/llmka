"""OpenAI ReAct agent over the Responses API, using httpx directly.

The Responses API (not Chat Completions) is used on purpose: it preserves the model's
reasoning across a tool round-trip. We ask for ``reasoning.encrypted_content`` and
replay the model's own output items verbatim on the next turn — the same trick the
Gemini adapter uses for thought signatures. Chat Completions drops reasoning between
tool turns, which degrades reasoning models.

Requests use ``store: True`` (OpenAI's default): automatic prompt caching only
populates for stored requests, so a stateless ``store: False`` would forfeit every
cache hit. The trade-off is that OpenAI retains the responses server-side (~30 days).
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


@dataclass(frozen=True)
class _ModelSpec:
    """The id and pricing for one capability tier.

    OpenAI prompt caching is implicit (no explicit cache API), so pricing needs only the
    input/cached-input/output rates — no write or per-hour storage fee on our side.
    """

    id: str
    pricing: Pricing


# Pricing is USD per 1M tokens. The GPT-5.6 family are all reasoning models; cached
# input reads at ~1/10 of input. Verify ids and rates against the live pricing page.
_SPECS: dict[Model, _ModelSpec] = {
    Model.FLAGSHIP: _ModelSpec("gpt-5.6-sol", Pricing(5.00, 0.50, 30.00)),
    Model.WORKHORSE: _ModelSpec("gpt-5.6-terra", Pricing(2.50, 0.25, 15.00)),
    Model.CHEAP: _ModelSpec("gpt-5.6-luna", Pricing(1.00, 0.10, 6.00)),
}


class OpenAIAgent(Agent):
    """OpenAI ReAct agent over the Responses API."""

    # Base resolves self.model_id from this; derived from the single spec table.
    models = {tier: spec.id for tier, spec in _SPECS.items()}

    _EFFORT_MAP: dict[ReasoningEffort, str] = {
        ReasoningEffort.NONE: "minimal",
        ReasoningEffort.LOW: "low",
        ReasoningEffort.MEDIUM: "medium",
        ReasoningEffort.HIGH: "high",
        # 'xhigh' is only on some models; 'high' is accepted everywhere.
        ReasoningEffort.MAX: "high",
    }

    @property
    def _spec(self) -> _ModelSpec:
        return _SPECS.get(self.model, _SPECS[Model.WORKHORSE])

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
        """No-op: OpenAI has no explicit cache API (it caches implicitly via store).

        Returns an uncached ``CacheSetup`` — the same shape Gemini returns when it
        can't cache — so callers can invoke this on any provider without branching.
        Implicit cache hits still show up per run in ``cached_tokens`` / ``cache_rate``.
        """
        tokens = await self.count_tokens(self.prefix_messages)
        return CacheSetup(tokens=tokens, min_tokens=self._cache_min_tokens(), name=None)

    def _parse_usage(self, data: dict, elapsed_ms: float) -> StepUsage:
        u = data.get("usage", {})
        in_tok = u.get("input_tokens", 0)
        out_tok = u.get("output_tokens", 0)
        cached = u.get("input_tokens_details", {}).get("cached_tokens", 0)
        return StepUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached,
            elapsed_ms=elapsed_ms,
            cost_usd=self._spec.pricing.usage_cost(in_tok, cached, out_tok),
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
            "input": [item for m in messages for item in self._to_input(m)],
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

        # Pin implicit caching to the fixed prefix so repeated runs actually hit it.
        cache_key = self._prompt_cache_key()
        if cache_key is not None:
            body["prompt_cache_key"] = cache_key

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
