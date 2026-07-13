"""Run results: token usage, cost, trace, and the aggregated AgentResult."""

import json
from dataclasses import dataclass, field
from typing import Any

from .messages import Message, Text


class CacheExpiredError(Exception):
    """Raised by run() when a cache from setup_cache has passed its TTL.

    Catch it, call setup_cache() again (or drop the cache), and retry.
    """


@dataclass
class CacheSetup:
    """What ``Agent.setup_cache`` returns.

    ``tokens`` is the prefix (system prompt + tools) token count; ``min_tokens`` is the
    provider's cache minimum. ``name`` is the cache handle if one was created, else it
    is None.

    Providers cache in two shapes. Gemini creates a named remote cache (``name`` set)
    and bills storage for the whole TTL up front. OpenAI has no handle: caching is a
    per-run prefix breakpoint (``name`` stays None, ``active`` True) and writes bill per
    run, so there is no up-front cost. ``cached`` is True in either case; it is False
    only when nothing was cached (usually the prefix was below ``min_tokens``).

    For a created cache, ``write_cost_usd`` is the one-time write (0 on Gemini) and
    ``storage_cost_usd`` is storage for the whole ``ttl_seconds``, charged whether or
    not the cache is read. ``cost_usd`` is their sum. All zero when nothing was cached,
    and zero for OpenAI (whose write cost lands on each run's ``AgentResult`` instead).
    """

    tokens: int
    min_tokens: int
    name: str | None = None
    ttl_seconds: int = 0
    write_cost_usd: float = 0.0
    storage_cost_usd: float = 0.0
    # True when caching is on without a handle (OpenAI's per-run explicit breakpoint).
    active: bool = False

    @property
    def cached(self) -> bool:
        return self.name is not None or self.active

    @property
    def cost_usd(self) -> float:
        return self.write_cost_usd + self.storage_cost_usd


@dataclass(frozen=True)
class Pricing:
    """Per-1M-token USD rates for a model.

    ``cache_write`` is the one-time cost to write a token into a cache (0 on Gemini,
    which has no write fee); ``cache_storage_per_hour`` is the hourly cost to keep a
    token cached. Both are per 1M tokens.
    """

    input: float
    cached_input: float  # cached-read rate
    output: float
    cache_write: float = 0.0
    cache_storage_per_hour: float = 0.0

    def usage_cost(
        self,
        input_tokens: int,
        cached_tokens: int,
        output_tokens: int,
        cache_write_tokens: int = 0,
    ) -> float:
        """USD for one step: uncached + cached-read + cache-write input, plus output.

        ``cache_write_tokens`` are input tokens written to the cache this step (a subset
        of ``input_tokens``, disjoint from ``cached_tokens``). They are billed at
        ``cache_write`` instead of the plain input rate — e.g. OpenAI charges 1.25x for
        them. Providers with no per-step write fee (Gemini) leave this 0.
        """
        uncached = max(0, input_tokens - cached_tokens - cache_write_tokens)
        return (
            uncached * self.input
            + cached_tokens * self.cached_input
            + cache_write_tokens * self.cache_write
            + output_tokens * self.output
        ) / 1_000_000

    def cache_setup_cost(self, tokens: int, ttl_seconds: int) -> tuple[float, float]:
        """(write_cost, storage_cost) for caching ``tokens`` for ``ttl_seconds``.

        Storage is charged for the whole TTL up front, so this is the full cost the
        moment the cache is created.
        """
        write = self.cache_write * tokens / 1_000_000
        storage = self.cache_storage_per_hour * tokens / 1_000_000 * ttl_seconds / 3600
        return write, storage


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

    @property
    def answer_text(self) -> str:
        """The latest assistant text in the transcript, or '' if there is none."""
        for msg in reversed(self.contents):
            if msg.role == "assistant":
                texts = [p.text for p in msg.parts if isinstance(p, Text)]
                if texts:
                    return " ".join(texts)
        return ""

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


@dataclass
class EmbeddingResult:
    """Vectors from one embedding call, plus what they cost.

    ``vectors`` is one embedding per input, in input order. ``dimensions`` is the length
    of each vector (the model default, or the reduced size if ``dimensions`` was set).
    ``cost_usd`` is the input-token cost (embeddings have no output).
    """

    vectors: list[list[float]]
    model: str
    dimensions: int
    prompt_tokens: int
    cost_usd: float
    elapsed_ms: float = 0.0

    @property
    def count(self) -> int:
        return len(self.vectors)
