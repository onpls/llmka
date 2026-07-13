"""Provider-neutral enums: the capability tier and reasoning-effort scale.

Tools/terminators live in ``tools.py``; usage, cost, and results in ``results.py``.
"""

from enum import IntEnum, StrEnum


class Model(StrEnum):
    """A capability tier; each provider maps it to a real model id."""

    FLAGSHIP = "flagship"
    WORKHORSE = "workhorse"
    CHEAP = "cheap"


class ReasoningEffort(IntEnum):
    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    MAX = 4


class EmbeddingModel(StrEnum):
    """A neutral embedding-model size; each provider maps it to a real id."""

    LARGE = "large"  # text-embedding-3-large
    SMALL = "small"  # text-embedding-3-small
