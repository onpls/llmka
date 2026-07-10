"""model_terminator: Pydantic model → schema, validation, and typed parse."""

from pydantic import BaseModel, Field

from llmka import AgentResult, Message, ToolCall, Verdict, model_terminator


class Contact(BaseModel):
    """A person."""

    name: str = Field(description="Full name")
    email: str = Field(description="Email address")


def test_declaration_schema_from_fields():
    t = model_terminator(Contact)
    params = t.declaration["parameters"]
    assert set(params["properties"]) == {"name", "email"}
    assert set(params["required"]) == {"name", "email"}
    assert params["properties"]["name"]["description"] == "Full name"
    assert t.declaration["name"] == "Contact"


async def test_validate_accepts_valid_and_rejects_invalid():
    t = model_terminator(Contact)
    assert await t.validate({"name": "A", "email": "b@c"}) == Verdict(True)
    bad = await t.validate({"name": "A"})  # missing email
    assert bad.accepted is False
    assert bad.feedback  # carries the pydantic error JSON as the hint


def test_parse_returns_typed_instance():
    t = model_terminator(Contact)
    result = AgentResult(
        contents=[Message.user("x")],
        tool_calls=[ToolCall("Contact", {"name": "A", "email": "b@c"})],
        terminator="Contact",
    )
    parsed = t.parse(result)
    assert isinstance(parsed, Contact)
    assert parsed.name == "A"


def test_parse_none_when_not_accepted():
    t = model_terminator(Contact)
    assert t.parse(AgentResult(contents=[], terminator=None)) is None
