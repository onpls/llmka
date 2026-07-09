"""llmka — a lightweight, framework-independent toolkit for LLM clients and agents."""

from .base import Agent, ParsedStep
from .factory import AnyModel, create_agent
from .gemini import GeminiAgent, GeminiModel
from .messages import Message, Text, ToolResult
from .structured import ModelTerminator, model_terminator
from .types import (
    AgentResult,
    ReasoningEffort,
    StepUsage,
    Terminator,
    Tool,
    ToolCall,
    ToolHandler,
    TraceEvent,
    Verdict,
    terminator,
    tool,
)

__all__ = [
    "Agent",
    "ParsedStep",
    "create_agent",
    "AnyModel",
    "GeminiAgent",
    "GeminiModel",
    "AgentResult",
    "ReasoningEffort",
    "StepUsage",
    "Tool",
    "ToolCall",
    "ToolHandler",
    "TraceEvent",
    "Terminator",
    "Verdict",
    "tool",
    "terminator",
    "model_terminator",
    "ModelTerminator",
    "Message",
    "Text",
    "ToolResult",
]
