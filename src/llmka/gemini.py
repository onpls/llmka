"""Raw-HTTP Gemini ReAct agent — no LangChain, no LangGraph, only httpx."""

import asyncio
import logging
import time
from typing import Any

import httpx

from .types import (
    AgentResult,
    ReasoningEffort,
    StepUsage,
    ToolCall,
    ToolHandler,
    TraceEvent,
)

logger = logging.getLogger(__name__)

_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_CACHE_BASE = "https://generativelanguage.googleapis.com/v1beta/cachedContents"

# input $/M, cached $/M, output $/M
_PRICING: dict[str, tuple[float, float, float]] = {
    "gemini-3.5-flash": (1.50, 0.15, 3.50),
    "gemini-2.5-flash": (0.30, 0.03, 1.00),
}

_THINKING_MAX: dict[str, int] = {
    "gemini-3.5-flash": 24576,
    "gemini-2.5-flash": 24576,
}

_BUDGET_MAP: dict[int, int] = {
    0: 0,
    1: 2048,
    2: 8192,
    3: 16384,
    4: 24576,
}


def _compute_cost(
    model: str, input_tokens: int, cached_tokens: int, output_tokens: int
) -> float:
    in_rate, cache_rate, out_rate = _PRICING.get(model, _PRICING["gemini-2.5-flash"])
    uncached = max(0, input_tokens - cached_tokens)
    return (
        uncached * in_rate + cached_tokens * cache_rate + output_tokens * out_rate
    ) / 1_000_000


def _resolve_thinking_budget(model: str, effort: ReasoningEffort | None) -> int | None:
    if effort is None:
        return None
    max_budget = _THINKING_MAX.get(model)
    if max_budget is None:
        logger.warning(
            "gemini_agent: reasoning_effort ignored for unknown model %r", model
        )
        return None
    return min(_BUDGET_MAP[effort], max_budget)


def _parse_usage(model: str, data: dict, elapsed_ms: float) -> StepUsage:
    u = data.get("usageMetadata", {})
    in_tok = u.get("promptTokenCount", 0)
    out_tok = u.get("candidatesTokenCount", 0)
    cached_tok = u.get("cachedContentTokenCount", 0)
    return StepUsage(
        input_tokens=in_tok,
        output_tokens=out_tok,
        cached_tokens=cached_tok,
        elapsed_ms=elapsed_ms,
        cost_usd=_compute_cost(model, in_tok, cached_tok, out_tok),
    )


def _build_body(
    *,
    step: int,
    contents: list[dict],
    system_prompt: str,
    tool_declarations: list[dict] | None,
    cached_content: str | None,
    thinking_budget: int | None,
    allowed_tools: frozenset[str] | None = None,
) -> dict[str, Any]:
    if cached_content:
        body: dict[str, Any] = {"cachedContent": cached_content, "contents": contents}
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


async def _generate(
    client: httpx.AsyncClient, *, model: str, api_key: str, body: dict
) -> tuple[dict, float]:
    t0 = time.monotonic()
    for attempt in range(3):
        resp = await client.post(
            f"{_API_BASE}/{model}:generateContent",
            params={"key": api_key},
            json=body,
        )
        if resp.status_code < 500:
            break
        await asyncio.sleep(2**attempt)
    resp.raise_for_status()
    return resp.json(), (time.monotonic() - t0) * 1000


async def _call_tool(name: str, args: dict, handlers: dict[str, ToolHandler]) -> str:
    try:
        return (
            await handlers[name](args) if name in handlers else f"Unknown tool: {name}"
        )
    except Exception as exc:
        logger.warning("gemini_agent: tool %r raised: %s", name, exc)
        return f"Error: {exc}"


async def _dispatch_tools(
    fcs: list[dict],
    handlers: dict[str, ToolHandler],
    terminators: frozenset[str],
) -> tuple[list[ToolCall], list[dict], list[str], bool]:
    tool_calls = [ToolCall(name=fc["name"], args=fc.get("args", {})) for fc in fcs]
    results = await asyncio.gather(
        *[_call_tool(fc["name"], fc.get("args", {}), handlers) for fc in fcs]
    )
    parts = [
        {"functionResponse": {"name": fc["name"], "response": {"result": str(out)}}}
        for fc, out in zip(fcs, results, strict=True)
    ]
    return (
        tool_calls,
        parts,
        list(results),
        any(fc["name"] in terminators for fc in fcs),
    )


async def _react_loop(
    *,
    client: httpx.AsyncClient,
    model: str,
    api_key: str,
    system_prompt: str,
    tool_declarations: list[dict] | None,
    tool_handlers: dict[str, ToolHandler],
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

    for step in range(max_steps):
        body = _build_body(
            step=step,
            contents=all_contents,
            system_prompt=system_prompt,
            tool_declarations=tool_declarations,
            cached_content=cached_content,
            thinking_budget=thinking_budget,
            allowed_tools=terminators if nudge_active else None,
        )
        data, elapsed_ms = await _generate(
            client, model=model, api_key=api_key, body=body
        )
        steps.append(_parse_usage(model, data, elapsed_ms))

        model_content = data["candidates"][0]["content"]
        all_contents.append(model_content)

        for part in model_content.get("parts", []):
            if part.get("thought") and "text" in part:
                trace.append(TraceEvent(step=step, type="thought", text=part["text"]))

        fcs = [
            p["functionCall"]
            for p in model_content.get("parts", [])
            if "functionCall" in p
        ]

        if not fcs:
            if terminators and nudges_sent < 2:
                nudges_sent += 1
                nudge_active = True
                nudge = (
                    f"You must call one of: {', '.join(sorted(terminators))}. "
                    "Do not return a bare text response."
                )
                logger.warning(
                    "gemini_agent: no tool call on step %d, nudge %d/2",
                    step,
                    nudges_sent,
                )
                trace.append(TraceEvent(step=step, type="nudge", text=nudge))
                all_contents.append({"role": "user", "parts": [{"text": nudge}]})
                continue
            break

        nudge_active = False
        new_calls, parts, results, hit_terminator = await _dispatch_tools(
            fcs, tool_handlers, terminators
        )
        all_tool_calls.extend(new_calls)

        for fc in fcs:
            trace.append(
                TraceEvent(
                    step=step, type="tool_call", name=fc["name"], args=fc.get("args")
                )
            )
        for fc, result in zip(fcs, results, strict=True):
            trace.append(
                TraceEvent(
                    step=step, type="tool_result", name=fc["name"], text=str(result)
                )
            )

        all_contents.append({"role": "user", "parts": parts})
        if hit_terminator:
            break

    return AgentResult(
        contents=all_contents,
        tool_calls=all_tool_calls,
        terminator=next(
            (tc.name for tc in all_tool_calls if tc.name in terminators), None
        ),
        steps=steps,
        trace=trace,
    )


async def create_cache(
    *,
    api_key: str,
    model: str = "gemini-3.5-flash",
    system_prompt: str = "",
    tool_declarations: list[dict] | None = None,
    ttl_seconds: int = 300,
    timeout: float = 30.0,
) -> str:
    """Upload system prompt + tools as explicit CachedContent; return the resource name.

    Minimum size: 4096 tokens for gemini-3.5-flash, 2048 for gemini-2.5-flash.
    Raises httpx.HTTPStatusError on failure (including content-too-small).
    """
    body: dict[str, Any] = {"model": f"models/{model}", "ttl": f"{ttl_seconds}s"}
    if system_prompt:
        body["systemInstruction"] = {"parts": [{"text": system_prompt}]}
    if tool_declarations:
        body["tools"] = [{"functionDeclarations": tool_declarations}]

    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(_CACHE_BASE, params={"key": api_key}, json=body)
        resp.raise_for_status()
        name = resp.json()["name"]
        logger.info("gemini_agent: created cache %s", name)
        return name


async def delete_cache(*, api_key: str, name: str, timeout: float = 10.0) -> None:
    """Delete a CachedContent by resource name."""
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.delete(
            f"https://generativelanguage.googleapis.com/v1beta/{name}",
            params={"key": api_key},
        )
        resp.raise_for_status()
        logger.info("gemini_agent: deleted cache %s", name)


async def run(
    *,
    api_key: str,
    model: str = "gemini-3.5-flash",
    system_prompt: str = "",
    tool_declarations: list[dict] | None = None,
    tool_handlers: dict[str, ToolHandler],
    contents: list[dict],
    terminators: frozenset[str] = frozenset(),
    cached_content: str | None = None,
    cache_ttl: int | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    max_steps: int = 15,
    timeout: float = 90.0,
) -> AgentResult:
    """Run a Gemini ReAct loop; return accumulated contents + per-step usage.

    cache_ttl: creates and owns a CachedContent for this call's lifetime.
    cached_content: externally managed cache name (takes precedence over cache_ttl).
    """
    owned_cache: str | None = None
    if cached_content is None and cache_ttl is not None:
        try:
            cached_content = await create_cache(
                api_key=api_key,
                model=model,
                system_prompt=system_prompt,
                tool_declarations=tool_declarations,
                ttl_seconds=cache_ttl,
                timeout=timeout,
            )
            owned_cache = cached_content
        except httpx.HTTPStatusError as exc:
            logger.warning(
                "gemini_agent: cache creation failed (%s), continuing without cache",
                exc.response.status_code,
            )

    thinking_budget = _resolve_thinking_budget(model, reasoning_effort)

    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            return await _react_loop(
                client=client,
                model=model,
                api_key=api_key,
                system_prompt=system_prompt,
                tool_declarations=tool_declarations,
                tool_handlers=tool_handlers,
                contents=contents,
                terminators=terminators,
                cached_content=cached_content,
                thinking_budget=thinking_budget,
                max_steps=max_steps,
            )
        finally:
            if owned_cache:
                try:
                    await delete_cache(
                        api_key=api_key, name=owned_cache, timeout=timeout
                    )
                except Exception as exc:
                    logger.warning("gemini_agent: cache deletion failed: %s", exc)
