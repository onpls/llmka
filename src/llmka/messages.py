"""Neutral message IR for the chain passed to ``Agent.run``.

Messages are provider-independent: each `Agent` serializes them to its own wire format
(`_build_body`) and parses responses back into them (`_parse_step`). This is the seam
that lets Gemini and (soon) GPT share one loop — they use different literals
(`"model"` vs `"assistant"`, `functionResponse` parts vs `role:"tool"`), but the loop
only ever sees `Message`s. Construct turns with `Message.user(...)` /
`Message.assistant(...)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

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

    ``raw`` is the provider-native form of this turn, set when a provider parses a
    response and replayed verbatim when it serializes the transcript. It preserves
    opaque round-trip data the neutral parts don't model (e.g. Gemini thought
    signatures, which the API requires echoed back). None for user-constructed turns;
    only meaningful to the provider that produced it.
    """

    role: Role
    parts: list[Part] = field(default_factory=list)
    raw: dict | None = field(default=None, compare=False, repr=False)

    @classmethod
    def user(cls, text: str) -> Message:
        """A user turn carrying text."""
        return cls("user", [Text(text)])

    @classmethod
    def assistant(cls, text: str) -> Message:
        """An assistant turn carrying text (few-shot examples or resumed chats)."""
        return cls("assistant", [Text(text)])
