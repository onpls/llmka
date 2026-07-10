"""Neutral messages serialize to / parse from Gemini's wire format."""

from llmka import GeminiAgent, Message, Model, Text, ToolCall, ToolResult


def _agent() -> GeminiAgent:
    return GeminiAgent(
        api_key="k",
        model=Model.WORKHORSE,
        tools=[],
        terminators=[],
        system_prompt="",
        prefix_messages=[],
        reasoning_effort=None,
        max_steps=1,
        timeout_seconds=5.0,
    )


def test_assistant_serializes_to_model_role():
    content = _agent()._to_content(Message.assistant("hi"))
    assert content == {"role": "model", "parts": [{"text": "hi"}]}


def test_tool_result_serializes_to_function_response():
    msg = Message("tool", [ToolResult(id="", name="add", content="3")])
    content = _agent()._to_content(msg)
    assert content == {
        "role": "user",
        "parts": [{"functionResponse": {"name": "add", "response": {"result": "3"}}}],
    }


def test_raw_turn_replayed_verbatim():
    raw = {"role": "model", "parts": [{"functionCall": {"name": "x", "args": {}}}]}
    msg = Message("assistant", [Text("ignored")], raw=raw)
    # A parsed turn replays exactly (preserves opaque data like thought signatures).
    assert _agent()._to_content(msg) is raw


def test_parse_step_splits_thoughts_calls_and_text():
    content = {
        "parts": [
            {"text": "reasoning", "thought": True},
            {"text": "answer"},
            {"functionCall": {"name": "add", "args": {"a": 1}}},
        ]
    }
    parsed = _agent()._parse_step({"candidates": [{"content": content}]})
    assert parsed.thoughts == ["reasoning"]
    assert Text("answer") in parsed.message.parts
    assert ToolCall(name="add", args={"a": 1}) in parsed.message.parts
    assert parsed.message.raw == content
