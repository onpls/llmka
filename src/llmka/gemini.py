"""Raw-HTTP Gemini ReAct agent — no LangChain, no LangGraph, only httpx."""

import logging
from typing import Any

import httpx

from .base import Agent, ParsedStep
from .messages import Message, Text, ToolResult
from .types import Model, Pricing, ReasoningEffort, StepUsage, ToolCall

logger = logging.getLogger(__name__)

_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_CACHE_BASE = "https://generativelanguage.googleapis.com/v1beta/cachedContents"


class GeminiAgent(Agent):
    """Gemini ReAct agent over the Generative Language REST API."""

    models = {
        Model.FLAGSHIP: "gemini-3.1-pro-preview",
        Model.WORKHORSE: "gemini-3.5-flash",
        Model.CHEAP: "gemini-3.5-flash-lite",
    }

    # USD per 1M tokens (storage is per 1M tokens per hour); Gemini has no cache-write
    # fee, so cache_write stays 0. Rates are the text/<=200k-token tier.
    _PRICING: dict[Model, Pricing] = {
        Model.FLAGSHIP: Pricing(
            input=2.00,
            cached_input=0.20,
            output=12.00,
            cache_write=0.0,
            cache_storage_per_hour=4.50,
        ),
        Model.WORKHORSE: Pricing(
            input=1.50,
            cached_input=0.15,
            output=3.50,
            cache_write=0.0,
            cache_storage_per_hour=1.00,
        ),
        Model.CHEAP: Pricing(
            input=0.25,
            cached_input=0.025,
            output=1.50,
            cache_write=0.0,
            cache_storage_per_hour=1.00,
        ),
    }

    _THINKING_MAX: dict[Model, int] = {
        Model.FLAGSHIP: 32768,
        Model.WORKHORSE: 24576,
        Model.CHEAP: 24576,
    }

    # Minimum prompt tokens for caching to apply. On Gemini 3.x, implicit and explicit
    # caching share this same minimum.
    _CACHE_MIN_TOKENS: dict[Model, int] = {
        Model.FLAGSHIP: 4096,
        Model.WORKHORSE: 4096,
        Model.CHEAP: 4096,  # Flash-Lite unconfirmed; assumed the 3.x-family minimum
    }

    _BUDGET_MAP: dict[int, int] = {
        0: 0,
        1: 2048,
        2: 8192,
        3: 16384,
        4: 24576,
    }

    def _endpoint(self) -> str:
        return f"{_API_BASE}/{self.model_id}:generateContent"

    def _apply_auth(self, request_kwargs: dict) -> None:
        request_kwargs.setdefault("params", {})["key"] = self.api_key

    def _resolve_thinking_budget(self, effort: ReasoningEffort | None) -> int | None:
        if effort is None:
            return None
        max_budget = self._THINKING_MAX.get(self.model)
        if max_budget is None:
            logger.warning(
                "gemini: reasoning_effort ignored for unknown model %r", self.model
            )
            return None
        return min(self._BUDGET_MAP[effort], max_budget)

    def _compute_cost(
        self, input_tokens: int, cached_tokens: int, output_tokens: int
    ) -> float:
        p = self._PRICING.get(self.model, self._PRICING[Model.WORKHORSE])
        uncached = max(0, input_tokens - cached_tokens)
        return (
            uncached * p.input
            + cached_tokens * p.cached_input
            + output_tokens * p.output
        ) / 1_000_000

    def _parse_usage(self, data: dict, elapsed_ms: float) -> StepUsage:
        u = data.get("usageMetadata", {})
        in_tok = u.get("promptTokenCount", 0)
        out_tok = u.get("candidatesTokenCount", 0)
        cached_tok = u.get("cachedContentTokenCount", 0)
        return StepUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached_tok,
            elapsed_ms=elapsed_ms,
            cost_usd=self._compute_cost(in_tok, cached_tok, out_tok),
        )

    def _to_content(self, msg: Message) -> dict:
        """Serialize one neutral Message to a Gemini `content` dict."""
        if msg.raw is not None:
            # Replay a parsed turn verbatim — preserves thoughtSignature on functionCall
            # parts, which Gemini requires echoed back when thinking is enabled.
            return msg.raw
        if msg.role == "tool":
            # Gemini folds tool results into a user turn as functionResponse parts.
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
            # With cachedContent the nudge text alone guides the model — Gemini rejects
            # tool_config (even mode=ANY) when cachedContent is active on some models.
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
                "thinkingConfig": {"thinkingBudget": thinking_budget}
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
        # Keep the native turn so serialization can replay it (thought signatures).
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

        Minimum size: _CACHE_MIN_TOKENS[self.model] (4096 for Gemini 3.x).
        Raises httpx.HTTPStatusError on failure (including content-too-small).
        """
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

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(
                _CACHE_BASE, params={"key": self.api_key}, json=body
            )
            if resp.is_error:
                raise httpx.HTTPStatusError(
                    f"{resp.status_code} {resp.reason_phrase}: {resp.text}",
                    request=resp.request,
                    response=resp,
                )
            data = resp.json()
            name = data["name"]
            tokens = data.get("usageMetadata", {}).get("totalTokenCount", 0)
            logger.info("gemini: created cache %s (%d tokens)", name, tokens)
            return name, tokens

    async def delete_cache(self, *, name: str) -> None:
        """Delete a CachedContent by resource name."""
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.delete(
                f"https://generativelanguage.googleapis.com/v1beta/{name}",
                params={"key": self.api_key},
            )
            resp.raise_for_status()
            logger.info("gemini: deleted cache %s", name)

    def _cache_min_tokens(self) -> int:
        return self._CACHE_MIN_TOKENS.get(self.model, 4096)

    def _pricing(self) -> Pricing:
        return self._PRICING.get(self.model, self._PRICING[Model.WORKHORSE])

    async def count_tokens(self, messages: list[Message] | None = None) -> int:
        """Exact token count for the prefix (system prompt + tools) + optional messages.

        Uses Gemini's free countTokens endpoint. countTokens requires non-empty
        contents, so with no messages the system prompt is counted as a lone content
        (≈ the cached prefix plus tools).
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

        request_kwargs: dict = {"json": {"generateContentRequest": request}}
        self._apply_auth(request_kwargs)
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(
                f"{_API_BASE}/{self.model_id}:countTokens", **request_kwargs
            )
            if resp.is_error:
                raise httpx.HTTPStatusError(
                    f"{resp.status_code} {resp.reason_phrase}: {resp.text}",
                    request=resp.request,
                    response=resp,
                )
            return resp.json()["totalTokens"]

    async def _create_owned_cache(
        self,
        system_prompt: str,
        tool_declarations: list[dict] | None,
        prefix_messages: list[Message],
        ttl_seconds: int,
    ) -> tuple[str, int]:
        # Let httpx.HTTPStatusError (e.g. too-small prefix) propagate; setup_cache
        # handles it by reporting the token count and running uncached.
        return await self.create_cache(
            system_prompt=system_prompt,
            tool_declarations=tool_declarations,
            contents=[self._to_content(m) for m in prefix_messages],
            ttl_seconds=ttl_seconds,
        )
