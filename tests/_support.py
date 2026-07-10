"""Shared test helpers: a Gemini agent whose HTTP layer is replaced by a script.

``ScriptedGemini`` overrides ``_generate`` to replay canned responses, so the whole
ReAct loop runs with no network. ``gen_response``/``fc``/``txt`` build the minimal
Gemini ``generateContent`` shapes the parser expects.
"""

from typing import Any

from llmka import GeminiAgent, Model


def gen_response(*parts: dict, usage: dict | None = None) -> dict:
    """A minimal Gemini generateContent response carrying the given content parts."""
    return {
        "candidates": [{"content": {"role": "model", "parts": list(parts)}}],
        "usageMetadata": usage
        or {
            "promptTokenCount": 10,
            "candidatesTokenCount": 5,
            "cachedContentTokenCount": 0,
        },
    }


def fc(name: str, **args: Any) -> dict:
    """A functionCall content part."""
    return {"functionCall": {"name": name, "args": args}}


def txt(text: str) -> dict:
    """A text content part."""
    return {"text": text}


class ScriptedGemini(GeminiAgent):
    """GeminiAgent whose ``_generate`` pops from a queue of canned responses."""

    def __init__(self, *, responses, **kwargs) -> None:
        super().__init__(**kwargs)
        self._responses = list(responses)
        self.sent_bodies: list[dict] = []

    async def _generate(self, client, body):
        self.sent_bodies.append(body)
        return self._responses.pop(0), 1.0


def make_agent(
    *,
    responses=(),
    tools=(),
    terminators=(),
    system_prompt="You are a test.",
    prefix_messages=(),
    reasoning_effort=None,
    max_steps=4,
    model=Model.WORKHORSE,
) -> ScriptedGemini:
    """Construct a ScriptedGemini with test defaults for the obligatory params."""
    return ScriptedGemini(
        responses=responses,
        api_key="test-key",
        model=model,
        tools=list(tools),
        terminators=list(terminators),
        system_prompt=system_prompt,
        prefix_messages=list(prefix_messages),
        reasoning_effort=reasoning_effort,
        max_steps=max_steps,
        timeout_seconds=5.0,
    )
