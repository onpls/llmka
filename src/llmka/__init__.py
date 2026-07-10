"""llmka — a lightweight, framework-independent toolkit for LLM clients and agents."""

from .base import Agent, ParsedStep
from .factory import Provider, create_agent, create_agent_with_fallback
from .fallback import FailoverHook, FallbackAgent
from .gemini import GeminiAgent
from .messages import Message, Text, ToolResult
from .openai import OpenAIAgent
from .results import (
    AgentResult,
    CacheExpiredError,
    CacheSetup,
    Pricing,
    StepUsage,
    ToolCall,
    TraceEvent,
)
from .structured import ModelTerminator, model_terminator
from .tools import (
    Terminator,
    Tool,
    ToolHandler,
    Verdict,
    terminator,
    tool,
)
from .types import Model, ReasoningEffort

__all__ = [
    "Agent",
    "ParsedStep",
    "create_agent",
    "create_agent_with_fallback",
    "FallbackAgent",
    "FailoverHook",
    "Provider",
    "Model",
    "GeminiAgent",
    "OpenAIAgent",
    "AgentResult",
    "CacheSetup",
    "CacheExpiredError",
    "Pricing",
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
