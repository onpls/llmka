"""Gemini ReAct agent over the Generative Language REST API, using httpx directly."""

import logging
from dataclasses import dataclass
from typing import Any

from .base import Agent, ParsedStep
from .messages import Message, Text, ToolResult
from .results import CacheSetup, Pricing, StepUsage, ToolCall
from .types import Model, ReasoningEffort

logger = logging.getLogger(__name__)

_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_CACHE_BASE = "https://generativelanguage.googleapis.com/v1beta/cachedContents"


# Thinking is set by level, not a token budget: Gemini 3+ docs describe only
# thinkingLevel. No model offers an "off" level, so NONE maps to the lowest one each
# model accepts ("minimal" is rejected by Gemini 4 and gemini-3.8-flash).
_LEVELS_3_PRO = {
    ReasoningEffort.NONE: "low",
    ReasoningEffort.LOW: "low",
    ReasoningEffort.MEDIUM: "medium",
    ReasoningEffort.HIGH: "high",
    ReasoningEffort.MAX: "high",
}
_LEVELS_4 = {**_LEVELS_3_PRO, ReasoningEffort.MAX: "xhigh"}
_LEVELS_3_LITE = {**_LEVELS_3_PRO, ReasoningEffort.NONE: "minimal"}


@dataclass(frozen=True)
class _ModelSpec:
    """Everything Gemini needs for one capability tier.

    One entry per tier keeps the id, pricing, thinking levels, and caching rules
    together, so they can't fall out of sync the way separate dicts could.
    ``explicit_cache`` is False for Gemini 4, which only caches implicitly (no
    cachedContents).
    """

    id: str
    pricing: Pricing
    thinking_levels: dict[ReasoningEffort, str]
    explicit_cache: bool
    cache_min_tokens: int = 4096


# Pricing is USD per 1M tokens (storage per 1M tokens per hour), for the text tier up to
# 200k tokens. Gemini 4 has no storage fee (implicit only) and reads cached tokens at
# 0.05x input. Its 1.25x cache-write fee (from 2027-01-12) isn't billed here because
# usageMetadata reports no cache-write token count. Gemini 3.x has no write fee.
# All tiers share the 4096-token cache minimum (assumed for Flash-Lite, whose docs
# don't state it).
_SPECS: dict[Model, _ModelSpec] = {
    Model.FLAGSHIP: _ModelSpec(
        "gemini-4-neon",
        Pricing(3.00, 0.15, 15.00),
        thinking_levels=_LEVELS_4,
        explicit_cache=False,
    ),
    Model.WORKHORSE: _ModelSpec(
        "gemini-4-hydrogen",
        Pricing(1.50, 0.075, 7.50),
        thinking_levels=_LEVELS_4,
        explicit_cache=False,
    ),
    Model.CHEAP: _ModelSpec(
        "gemini-3.5-flash-lite",
        Pricing(0.30, 0.03, 2.50, cache_storage_per_hour=1.00),
        thinking_levels=_LEVELS_3_LITE,
        explicit_cache=True,
    ),
}


class GeminiAgent(Agent):
    """Gemini ReAct agent over the Generative Language REST API."""

    # Base resolves self.model_id from this; derived from the single spec table.
    models = {tier: spec.id for tier, spec in _SPECS.items()}

    @property
    def _spec(self) -> _ModelSpec:
        return _SPECS.get(self.model, _SPECS[Model.WORKHORSE])

    def _endpoint(self) -> str:
        return f"{_API_BASE}/{self.model_id}:generateContent"

    def _apply_auth(self, request_kwargs: dict) -> None:
        request_kwargs.setdefault("params", {})["key"] = self.api_key

    def _resolve_thinking_budget(  # type: ignore[override]
        self, effort: ReasoningEffort | None
    ) -> str | None:
        # Gemini takes a thinking level, not a token budget. The base passes this value
        # straight through to _build_body without treating it as an int.
        return None if effort is None else self._spec.thinking_levels[effort]

    def _parse_usage(self, data: dict, elapsed_ms: float) -> StepUsage:
        u = data.get("usageMetadata", {})
        in_tok = u.get("promptTokenCount", 0)
        # Thinking tokens bill as output but aren't part of candidatesTokenCount.
        out_tok = u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
        cached_tok = u.get("cachedContentTokenCount", 0)
        return StepUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached_tok,
            elapsed_ms=elapsed_ms,
            cost_usd=self._spec.pricing.usage_cost(in_tok, cached_tok, out_tok),
        )

    def _to_content(self, msg: Message) -> dict:
        """Turn one neutral Message into a Gemini `content` dict."""
        if msg.raw is not None:
            # Replay a parsed turn exactly. This keeps the thoughtSignature on
            # functionCall parts, which Gemini needs echoed back when thinking is on.
            return msg.raw
        if msg.role == "tool":
            # Gemini puts tool results in a user turn as functionResponse parts.
            parts = [
                {
                    "functionResponse": {
                        "name": p.name,
                        "response": {"result": p.content},
                    }
                }
                for p in msg.parts
                if isinstance(p, ToolResult)
            ]
            return {"role": "user", "parts": parts}
        parts: list[dict] = []
        for p in msg.parts:
            if isinstance(p, Text):
                parts.append({"text": p.text})
            elif isinstance(p, ToolCall):
                parts.append({"functionCall": {"name": p.name, "args": p.args}})
        return {"role": "model" if msg.role == "assistant" else "user", "parts": parts}

    def _build_body(  # type: ignore[override]  # thinking_budget is a level str here
        self,
        *,
        step: int,
        messages: list[Message],
        system_prompt: str,
        tool_declarations: list[dict] | None,
        cached_content: str | None,
        thinking_budget: str | None,
        allowed_tools: frozenset[str] | None,
    ) -> dict[str, Any]:
        contents = [self._to_content(m) for m in messages]
        if cached_content:
            body: dict[str, Any] = {
                "cachedContent": cached_content,
                "contents": contents,
            }
        else:
            body = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
            }
            if tool_declarations:
                body["tools"] = [{"function_declarations": tool_declarations}]

        if allowed_tools is not None and not cached_content:
            # With cachedContent, the nudge text alone steers the model — some Gemini
            # models reject tool_config (even mode=ANY) while cachedContent is active.
            body["tool_config"] = {
                "function_calling_config": {
                    "mode": "ANY",
                    "allowed_function_names": sorted(allowed_tools),
                }
            }
        elif not cached_content and tool_declarations and step == 0:
            body["tool_config"] = {"function_calling_config": {"mode": "ANY"}}

        if thinking_budget is not None:
            body["generationConfig"] = {
                "thinkingConfig": {"thinkingLevel": thinking_budget}
            }

        return body

    def _parse_step(self, data: dict) -> ParsedStep:
        content = data["candidates"][0]["content"]
        raw_parts = content.get("parts", [])
        thoughts = [p["text"] for p in raw_parts if p.get("thought") and "text" in p]
        parts: list = []
        for p in raw_parts:
            if "functionCall" in p:
                fc = p["functionCall"]
                parts.append(ToolCall(name=fc["name"], args=fc.get("args", {})))
            elif "text" in p and not p.get("thought"):
                parts.append(Text(p["text"]))
        # Keep the raw turn so we can replay it later (for thought signatures).
        return ParsedStep(
            message=Message("assistant", parts, raw=content), thoughts=thoughts
        )

    async def create_cache(
        self,
        *,
        system_prompt: str = "",
        tool_declarations: list[dict] | None = None,
        contents: list[dict] | None = None,
        ttl_seconds: int = 300,
    ) -> tuple[str, int]:
        """Cache the system prompt + tools (+ contents); return (name, token count).

        The prefix must be at least self._spec.cache_min_tokens (4096 on Gemini 3.x).
        Raises httpx.HTTPStatusError on failure (including a too-small prefix), and
        ValueError on Gemini 4 tiers, which don't support explicit caches.
        """
        if not self._spec.explicit_cache:
            raise ValueError(
                f"{self.model_id} supports only implicit caching (no cachedContents)"
            )
        body: dict[str, Any] = {
            "model": f"models/{self.model_id}",
            "ttl": f"{ttl_seconds}s",
        }
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        if tool_declarations:
            body["tools"] = [{"functionDeclarations": tool_declarations}]
        if contents:
            body["contents"] = contents

        resp = await self._request("POST", _CACHE_BASE, json=body)
        data = resp.json()
        name = data["name"]
        tokens = data.get("usageMetadata", {}).get("totalTokenCount", 0)
        logger.info("gemini: created cache %s (%d tokens)", name, tokens)
        return name, tokens

    async def delete_cache(self, *, name: str) -> None:
        """Delete a CachedContent by resource name."""
        await self._request(
            "DELETE", f"https://generativelanguage.googleapis.com/v1beta/{name}"
        )
        logger.info("gemini: deleted cache %s", name)

    def _cache_min_tokens(self) -> int:
        return self._spec.cache_min_tokens

    def _pricing(self) -> Pricing:
        return self._spec.pricing

    async def count_tokens(self, messages: list[Message] | None = None) -> int:
        """Exact token count for the prefix (system prompt + tools) plus any messages.

        Uses Gemini's free countTokens endpoint. It needs non-empty contents, so with
        no messages the system prompt is sent as one content (about the cached prefix
        plus tools).
        """
        contents = [self._to_content(m) for m in (messages or [])]
        request: dict[str, Any] = {"model": f"models/{self.model_id}"}
        if self._tool_declarations:
            request["tools"] = [{"function_declarations": self._tool_declarations}]
        if contents:
            request["contents"] = contents
            if self.system_prompt:
                request["system_instruction"] = {
                    "parts": [{"text": self.system_prompt}]
                }
        else:
            request["contents"] = [
                {"role": "user", "parts": [{"text": self.system_prompt or " "}]}
            ]

        resp = await self._request(
            "POST",
            f"{_API_BASE}/{self.model_id}:countTokens",
            json={"generateContentRequest": request},
        )
        return resp.json()["totalTokens"]

    async def setup_cache(self, *, ttl_seconds: int) -> CacheSetup:
        """Create an explicit cache, or on Gemini 4 tiers report the prefix uncached.

        Gemini 4 has no cachedContents, so there the prefix is counted and sent inline
        on every run, where implicit caching picks it up on its own (see
        ``result.cache_rate``). Returns a ``CacheSetup`` either way, so callers don't
        branch on the model.
        """
        if self._spec.explicit_cache:
            return await super().setup_cache(ttl_seconds=ttl_seconds)
        tokens = await self.count_tokens(self.prefix_messages)
        logger.info(
            "gemini: %s caches implicitly only; prefix %d tokens sent inline",
            self.model_id,
            tokens,
        )
        self._cache_name = None
        self._cache_expiry = None
        return CacheSetup(tokens=tokens, min_tokens=self._cache_min_tokens(), name=None)

    async def _create_owned_cache(
        self,
        system_prompt: str,
        tool_declarations: list[dict] | None,
        prefix_messages: list[Message],
        ttl_seconds: int,
    ) -> tuple[str, int]:
        # Let httpx.HTTPStatusError (e.g. a too-small prefix) propagate; setup_cache
        # handles it by reporting the token count and running without a cache.
        return await self.create_cache(
            system_prompt=system_prompt,
            tool_declarations=tool_declarations,
            contents=[self._to_content(m) for m in prefix_messages],
            ttl_seconds=ttl_seconds,
        )
