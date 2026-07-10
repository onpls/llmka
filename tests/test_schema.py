"""tool()/terminator() build the right JSON declaration from type hints."""

from typing import Annotated

from llmka import Verdict, terminator, tool


@tool
async def sample(
    a: Annotated[str, "the a"],
    n: int,
    ratio: float,
    flag: bool,
    tags: list[str],
    note: str | None,
    limit: int = 5,
) -> str:
    """Sample tool."""
    return ""


def test_tool_declaration_types_and_descriptions():
    props = sample.declaration["parameters"]["properties"]
    assert props["a"] == {"type": "string", "description": "the a"}
    assert props["n"] == {"type": "integer"}
    assert props["ratio"] == {"type": "number"}
    assert props["flag"] == {"type": "boolean"}
    assert props["tags"] == {"type": "array", "items": {"type": "string"}}
    assert props["note"] == {"type": "string"}


def test_required_excludes_optional_and_defaulted():
    required = set(sample.declaration["parameters"]["required"])
    # note is `str | None` (optional); limit has a default — neither is required.
    assert required == {"a", "n", "ratio", "flag", "tags"}


def test_docstring_becomes_description():
    assert sample.declaration["description"] == "Sample tool."


def test_terminator_wraps_a_validator():
    @terminator
    async def done(x: Annotated[str, "x"]) -> Verdict:
        """Finish."""
        return Verdict(True)

    assert done.declaration["name"] == "done"
    assert done.declaration["parameters"]["required"] == ["x"]
    assert callable(done.validate)
