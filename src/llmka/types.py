"""Shared types for Gemini and GPT ReAct agents."""

from __future__ import annotations

import inspect
import json
import types
import typing
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .messages import Message


class Model(StrEnum):
    """Provider-neutral capability tier; each provider maps it to a concrete id."""

    FLAGSHIP = "flagship"
    WORKHORSE = "workhorse"
    CHEAP = "cheap"


class ReasoningEffort(IntEnum):
    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    MAX = 4


ToolHandler = Callable[[dict], Awaitable[str]]


@dataclass
class Tool:
    declaration: dict
    handler: ToolHandler


@dataclass
class Verdict:
    """A terminator's ruling on a submission.

    accepted ends the loop; on rejection, feedback is shown to the model as the tool
    result so it can correct and resubmit.
    """

    accepted: bool
    feedback: str = ""


TerminatorHandler = Callable[[dict], Awaitable[Verdict]]


@dataclass
class Terminator:
    declaration: dict
    validate: TerminatorHandler


def _annotation_to_schema(tp) -> tuple[dict, bool, str | None]:
    """Convert a Python type annotation to (json_schema, is_optional, description)."""
    description: str | None = None

    # Unwrap Annotated[T, "description", ...]
    if typing.get_origin(tp) is typing.Annotated:
        inner = typing.get_args(tp)
        tp = inner[0]
        for extra in inner[1:]:
            if isinstance(extra, str):
                description = extra
                break

    # Detect T | None (handles both typing.Union and Python 3.10+ X|Y syntax)
    is_optional = False
    origin = typing.get_origin(tp)
    if (
        origin is typing.Union
        or hasattr(types, "UnionType")
        and isinstance(tp, types.UnionType)
    ):
        non_none = [a for a in typing.get_args(tp) if a is not type(None)]
        if len(non_none) == 1:
            is_optional, tp = True, non_none[0]
            origin = typing.get_origin(tp)

    if tp is str:
        return {"type": "string"}, is_optional, description
    if tp is int:
        return {"type": "integer"}, is_optional, description
    if tp is float:
        return {"type": "number"}, is_optional, description
    if tp is bool:
        return {"type": "boolean"}, is_optional, description
    if origin is list:
        item_args = typing.get_args(tp)
        if item_args:
            item_schema, _, _ = _annotation_to_schema(item_args[0])
            return {"type": "array", "items": item_schema}, is_optional, description
        return {"type": "array"}, is_optional, description
    return {"type": "string"}, is_optional, description  # fallback


def _declaration_and_invoker(fn: Callable) -> tuple[dict, Callable]:
    """Build a function's JSON declaration and an args-dict → call invoker.

    Docstring → description.
    Annotated[T, "desc"] → per-parameter description in JSON schema.
    T | None or a default value → not required in schema.

    The invoker returns whatever ``fn`` returns (a str for tools, a Verdict for
    terminators), so `tool` and `terminator` share this builder.
    """
    hints = typing.get_type_hints(fn, include_extras=True)
    sig = inspect.signature(fn)

    properties: dict = {}
    required: list[str] = []

    for name, param in sig.parameters.items():
        tp = hints.get(name)
        if tp is None:
            continue
        schema, is_optional, desc = _annotation_to_schema(tp)
        if desc:
            schema = {**schema, "description": desc}
        properties[name] = schema
        if param.default is inspect.Parameter.empty and not is_optional:
            required.append(name)

    parameters: dict = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required

    declaration = {
        "name": fn.__name__,
        "description": (inspect.getdoc(fn) or "").strip(),
        "parameters": parameters,
    }

    async def invoke(args: dict):
        kwargs: dict = {}
        for name, param in sig.parameters.items():
            if name in args:
                kwargs[name] = args[name]
            elif param.default is inspect.Parameter.empty:
                kwargs[name] = None  # T | None annotation with no Python default
            # else: has a Python default — omit, let Python apply it
        return await fn(**kwargs)

    return declaration, invoke


def tool(fn: Callable) -> Tool:
    """Create a Tool from a typed async function returning a str result."""
    declaration, invoke = _declaration_and_invoker(fn)
    return Tool(declaration=declaration, handler=invoke)


def terminator(fn: Callable) -> Terminator:
    """Create a Terminator from a typed async function returning a Verdict.

    Like `tool`, but the function validates the model's submission: it returns a
    Verdict, and the ReAct loop ends only when one is accepted.
    """
    declaration, invoke = _declaration_and_invoker(fn)
    return Terminator(declaration=declaration, validate=invoke)


class CacheExpiredError(Exception):
    """Raised by run() when the cache set up via setup_cache has passed its TTL.

    Catch it to re-run setup_cache() (or drop the cache) before retrying.
    """


@dataclass
class CacheSetup:
    """Outcome of ``Agent.setup_cache``.

    ``tokens`` is the prefix (system prompt + tools) token count; ``min_tokens`` is the
    provider's cache minimum. ``name`` is the cache handle if one was created, else None
    (e.g. the prefix was below the minimum — ``cached`` is then False).

    Cost estimate for a created cache: ``write_cost_usd`` is the one-time write (0 on
    Gemini) and ``storage_cost_usd`` is storage for the full ``ttl_seconds`` — billed
    whether or not the cache is read. ``cost_usd`` sums them. All zero when uncached.
    """

    tokens: int
    min_tokens: int
    name: str | None = None
    ttl_seconds: int = 0
    write_cost_usd: float = 0.0
    storage_cost_usd: float = 0.0

    @property
    def cached(self) -> bool:
        return self.name is not None

    @property
    def cost_usd(self) -> float:
        return self.write_cost_usd + self.storage_cost_usd


@dataclass(frozen=True)
class Pricing:
    """Per-1M-token USD rates for a model.

    ``cache_write`` is the one-time cost to write a token into an explicit cache (0 on
    Gemini, which bills no write fee); ``cache_storage_per_hour`` is the hourly cost to
    hold a cached token. Both are per 1M tokens.
    """

    input: float
    cached_input: float  # cached-read rate
    output: float
    cache_write: float = 0.0
    cache_storage_per_hour: float = 0.0


@dataclass
class StepUsage:
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    elapsed_ms: float = 0.0
    cost_usd: float = 0.0

    @property
    def cache_rate(self) -> float:
        return self.cached_tokens / self.input_tokens if self.input_tokens else 0.0


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    id: str = ""  # provider call id (GPT); empty for Gemini, which matches by name


@dataclass
class TraceEvent:
    step: int
    type: str  # "thought" | "tool_call" | "tool_result" | "nudge"
    name: str | None = None
    args: dict[str, Any] | None = None
    text: str | None = None


@dataclass
class AgentResult:
    contents: list[Message]
    tool_calls: list[ToolCall] = field(default_factory=list)
    terminator: str | None = None
    steps: list[StepUsage] = field(default_factory=list)
    trace: list[TraceEvent] = field(default_factory=list)

    @property
    def input_tokens(self) -> int:
        return sum(s.input_tokens for s in self.steps)

    @property
    def output_tokens(self) -> int:
        return sum(s.output_tokens for s in self.steps)

    @property
    def cached_tokens(self) -> int:
        return sum(s.cached_tokens for s in self.steps)

    @property
    def elapsed_ms(self) -> float:
        return sum(s.elapsed_ms for s in self.steps)

    @property
    def cache_rate(self) -> float:
        return self.cached_tokens / self.input_tokens if self.input_tokens else 0.0

    @property
    def cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.steps)

    def format_trace(self, max_text: int = 200) -> str:
        by_step: dict[int, list[TraceEvent]] = {}
        for e in self.trace:
            by_step.setdefault(e.step, []).append(e)

        lines: list[str] = []
        for step_idx, events in sorted(by_step.items()):
            s = self.steps[step_idx] if step_idx < len(self.steps) else None
            header = f"Step {step_idx + 1}"
            if s:
                header += (
                    f"  [{s.input_tokens} in / {s.cached_tokens} cached / "
                    f"{s.cache_rate:.0%} / ${s.cost_usd:.5f} / {s.elapsed_ms:.0f}ms]"
                )
            lines.append(header)
            for e in events:
                if e.type == "thought":
                    lines.append(f"  \U0001f4ad {(e.text or '')[:max_text]}")
                elif e.type == "tool_call":
                    lines.append(f"  → {e.name}({json.dumps(e.args or {})})")
                elif e.type == "tool_result":
                    lines.append(f"  ← {e.name}: {(e.text or '')[:max_text]}")
                elif e.type == "nudge":
                    lines.append(f"  ⚠ nudge: {e.text}")
            lines.append("")

        return "\n".join(lines).rstrip()
