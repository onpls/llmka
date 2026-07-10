"""Neutral messages serialize to / parse from the Responses API wire format."""

from llmka import Message, Model, OpenAIAgent, Text, ToolCall, ToolResult


def _agent() -> OpenAIAgent:
    return OpenAIAgent(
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


def test_user_serializes_to_message_item():
    assert _agent()._to_input(Message.user("hi")) == [{"role": "user", "content": "hi"}]


def test_assistant_text_serializes_to_message_item():
    items = _agent()._to_input(Message.assistant("done"))
    assert items == [{"role": "assistant", "content": "done"}]


def test_tool_result_serializes_to_function_call_output():
    msg = Message("tool", [ToolResult(id="call_9", name="add", content="3")])
    assert _agent()._to_input(msg) == [
        {"type": "function_call_output", "call_id": "call_9", "output": "3"}
    ]


def test_raw_turn_replayed_verbatim():
    # A parsed assistant turn replays its stored output items (reasoning + calls),
    # which the Responses API requires echoed back across a tool round-trip.
    output_items = [
        {"type": "reasoning", "id": "rs_1", "encrypted_content": "xyz"},
        {"type": "function_call", "call_id": "call_1", "name": "x", "arguments": "{}"},
    ]
    msg = Message("assistant", [Text("ignored")], raw={"items": output_items})
    assert _agent()._to_input(msg) == output_items


def test_parse_step_splits_thoughts_calls_and_text():
    output = [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "think"}]},
        {
            "type": "function_call",
            "call_id": "call_7",
            "name": "add",
            "arguments": '{"a": 1}',
        },
        {"type": "message", "content": [{"type": "output_text", "text": "answer"}]},
    ]
    parsed = _agent()._parse_step({"output": output})
    assert parsed.thoughts == ["think"]
    assert ToolCall(name="add", args={"a": 1}, id="call_7") in parsed.message.parts
    assert Text("answer") in parsed.message.parts
    # raw keeps the output items for verbatim replay next turn.
    assert parsed.message.raw == {"items": output}


def test_parse_usage_reads_responses_fields():
    data = {
        "usage": {
            "input_tokens": 100,
            "output_tokens": 20,
            "input_tokens_details": {"cached_tokens": 40},
        }
    }
    usage = _agent()._parse_usage(data, elapsed_ms=12.0)
    assert usage.input_tokens == 100
    assert usage.output_tokens == 20
    assert usage.cached_tokens == 40
    # cost: (60 uncached * 2.50 + 40 * 0.25 + 20 * 15.00) / 1e6 for the WORKHORSE tier.
    assert usage.cost_usd == (60 * 2.50 + 40 * 0.25 + 20 * 15.00) / 1_000_000
