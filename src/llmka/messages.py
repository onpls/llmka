"""Neutral message format for the chain passed to ``Agent.run``.

Messages are provider-independent: each `Agent` serializes them to its own wire format
(`_build_body`) and parses responses back into them (`_parse_step`). This is what lets
Gemini and (later) GPT share one loop — they use different names on the wire (`"model"`
vs `"assistant"`, `functionResponse` parts vs `role: "tool"`), but the loop only ever
sees `Message`s. Build turns with `Message.user(...)` / `Message.assistant(...)`.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Self

if TYPE_CHECKING:
    from .results import ToolCall


@dataclass
class Text:
    """A text content part."""

    text: str


@dataclass
class ToolResult:
    """The result of a tool call, fed back to the model."""

    id: str
    name: str
    content: str


type Part = Text | ToolCall | ToolResult
type Role = Literal["user", "assistant", "tool"]


@dataclass
class Message:
    """One conversation turn: a role and its content parts.

    ``raw`` is the provider's own form of this turn, saved when a provider parses a
    response and replayed exactly when it serializes the transcript. It keeps data the
    neutral parts don't model (e.g. Gemini thought signatures, which the API needs
    echoed back). None for turns you build yourself; only meaningful to the provider
    that made it.
    """

    role: Role
    parts: list[Part] = field(default_factory=list)
    raw: dict | None = field(default=None, compare=False, repr=False)

    @classmethod
    def user(cls, text: str) -> Self:
        """A user turn carrying text."""
        return cls("user", [Text(text)])

    @classmethod
    def assistant(cls, text: str) -> Self:
        """An assistant turn carrying text (for few-shot examples or resumed chats)."""
        return cls("assistant", [Text(text)])
