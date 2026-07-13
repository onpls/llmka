"""Shared test helpers: a Gemini agent whose HTTP layer is replaced by a script.

``ScriptedGemini`` overrides ``_generate`` to replay canned responses, so the whole
ReAct loop runs with no network. ``gen_response``/``fc``/``txt`` build the minimal
Gemini ``generateContent`` shapes the parser expects.
"""

import json
from typing import Any

from llmka import EmbeddingModel, GeminiAgent, Model, OpenAIAgent, OpenAIEmbedder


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
    """GeminiAgent whose ``_generate`` pops from a queue of canned responses.

    A queued item that is an ``Exception`` is raised instead of returned, so a script
    can model the API failing on a given step.
    """

    def __init__(self, *, responses, **kwargs) -> None:
        super().__init__(**kwargs)
        self._responses = list(responses)
        self.sent_bodies: list[dict] = []

    async def _generate(self, client, body):
        self.sent_bodies.append(body)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item, 1.0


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


def oai_response(*items: dict, usage: dict | None = None) -> dict:
    """A minimal Responses API response carrying the given output items."""
    return {
        "output": list(items),
        "usage": usage
        or {
            "input_tokens": 10,
            "output_tokens": 5,
            "input_tokens_details": {"cached_tokens": 0},
        },
    }


def oai_fc(name: str, call_id: str = "call_1", **args: Any) -> dict:
    """A function_call output item (arguments serialized as JSON, as OpenAI does)."""
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": json.dumps(args),
    }


def oai_msg(text: str) -> dict:
    """A message output item carrying assistant text."""
    return {"type": "message", "content": [{"type": "output_text", "text": text}]}


class ScriptedOpenAI(OpenAIAgent):
    """OpenAIAgent whose ``_generate`` pops from a queue of canned responses.

    A queued item that is an ``Exception`` is raised instead of returned, so a script
    can model the API failing on a given step.
    """

    def __init__(self, *, responses, **kwargs) -> None:
        super().__init__(**kwargs)
        self._responses = list(responses)
        self.sent_bodies: list[dict] = []

    async def _generate(self, client, body):
        self.sent_bodies.append(body)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item, 1.0


def make_openai_agent(
    *,
    responses=(),
    tools=(),
    terminators=(),
    system_prompt="You are a test.",
    prefix_messages=(),
    reasoning_effort=None,
    max_steps=4,
    model=Model.WORKHORSE,
) -> ScriptedOpenAI:
    """Construct a ScriptedOpenAI with test defaults for the obligatory params."""
    return ScriptedOpenAI(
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


def emb_response(*vectors: list[float], prompt_tokens: int = 0) -> dict:
    """A minimal embeddings response carrying the given vectors, indexed in order."""
    return {
        "data": [
            {"object": "embedding", "index": i, "embedding": v}
            for i, v in enumerate(vectors)
        ],
        "model": "text-embedding-3-small",
        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
    }


class ScriptedEmbedder(OpenAIEmbedder):
    """OpenAIEmbedder whose ``_post`` pops from a queue of canned responses.

    A queued item that is an ``Exception`` is raised, to model the API failing.
    """

    def __init__(self, *, responses, **kwargs) -> None:
        super().__init__(**kwargs)
        self._responses = list(responses)
        self.sent_bodies: list[dict] = []

    async def _post(self, body):
        self.sent_bodies.append(body)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_embedder(
    *,
    responses=(),
    model=EmbeddingModel.SMALL,
    dimensions=None,
) -> ScriptedEmbedder:
    """Construct a ScriptedEmbedder with test defaults for the obligatory params."""
    return ScriptedEmbedder(
        responses=responses,
        api_key="test-key",
        model=model,
        dimensions=dimensions,
        timeout_seconds=5.0,
    )
