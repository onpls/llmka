"""Provider-neutral enums: the capability tier and reasoning-effort scale.

Tools/terminators live in ``tools.py``; usage, cost, and results in ``results.py``.
"""

from enum import IntEnum, StrEnum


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
