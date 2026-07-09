"""Raw-HTTP Gemini ReAct agent — no LangChain, no LangGraph, only httpx."""

import logging
from enum import StrEnum
from typing import Any

import httpx

from .base import Agent, ParsedStep
from .messages import Message, Text, ToolResult
from .types import ReasoningEffort, StepUsage, ToolCall

logger = logging.getLogger(__name__)

_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_CACHE_BASE = "https://generativelanguage.googleapis.com/v1beta/cachedContents"


class GeminiModel(StrEnum):
    """Supported Gemini models. StrEnum so members double as the API model string."""

    FLASH_3_5 = "gemini-3.5-flash"
    FLASH_2_5 = "gemini-2.5-flash"


class GeminiAgent(Agent[GeminiModel]):
    """Gemini ReAct agent over the Generative Language REST API."""

    # model -> (input $/M, cached $/M, output $/M)
    _PRICING: dict[GeminiModel, tuple[float, float, float]] = {
        GeminiModel.FLASH_3_5: (1.50, 0.15, 3.50),
        GeminiModel.FLASH_2_5: (0.30, 0.03, 1.00),
    }

    _THINKING_MAX: dict[GeminiModel, int] = {
        GeminiModel.FLASH_3_5: 24576,
        GeminiModel.FLASH_2_5: 24576,
    }

    _BUDGET_MAP: dict[int, int] = {
        0: 0,
        1: 2048,
        2: 8192,
        3: 16384,
        4: 24576,
    }

    def _endpoint(self) -> str:
        return f"{_API_BASE}/{self.model}:generateContent"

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
        in_rate, cache_rate, out_rate = self._PRICING.get(
            self.model, self._PRICING[GeminiModel.FLASH_2_5]
        )
        uncached = max(0, input_tokens - cached_tokens)
        return (
            uncached * in_rate + cached_tokens * cache_rate + output_tokens * out_rate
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
        ttl_seconds: int = 300,
    ) -> str:
        """Upload system prompt + tools as CachedContent; return its resource name.

        Minimum size: 4096 tokens for gemini-3.5-flash, 2048 for gemini-2.5-flash.
        Raises httpx.HTTPStatusError on failure (including content-too-small).
        """
        body: dict[str, Any] = {
            "model": f"models/{self.model}",
            "ttl": f"{ttl_seconds}s",
        }
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        if tool_declarations:
            body["tools"] = [{"functionDeclarations": tool_declarations}]

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(
                _CACHE_BASE, params={"key": self.api_key}, json=body
            )
            resp.raise_for_status()
            name = resp.json()["name"]
            logger.info("gemini: created cache %s", name)
            return name

    async def delete_cache(self, *, name: str) -> None:
        """Delete a CachedContent by resource name."""
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.delete(
                f"https://generativelanguage.googleapis.com/v1beta/{name}",
                params={"key": self.api_key},
            )
            resp.raise_for_status()
            logger.info("gemini: deleted cache %s", name)

    async def _create_owned_cache(
        self,
        system_prompt: str,
        tool_declarations: list[dict] | None,
        ttl_seconds: int,
    ) -> str | None:
        try:
            return await self.create_cache(
                system_prompt=system_prompt,
                tool_declarations=tool_declarations,
                ttl_seconds=ttl_seconds,
            )
        except httpx.HTTPStatusError as exc:
            # Too-small content is common and non-fatal — run uncached rather than fail.
            logger.warning(
                "gemini: cache creation failed (%s), continuing without cache",
                exc.response.status_code,
            )
            return None

    async def _delete_owned_cache(self, name: str) -> None:
        try:
            await self.delete_cache(name=name)
        except Exception as exc:
            logger.warning("gemini: cache deletion failed: %s", exc)
