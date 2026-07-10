"""Build a validating terminator directly from a Pydantic model.

``model_terminator(Model)`` turns a Pydantic model into a terminator: the fields (and
their ``Field(description=...)``) become the tool schema the model fills, and each
submission is validated with ``Model.model_validate``. A ``ValidationError`` is fed back
as the correction hint; ``.parse(result)`` returns the accepted, validated instance.
"""

from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

from .results import AgentResult
from .tools import Terminator, Verdict, _annotation_to_schema


def _params_schema(model: type[BaseModel]) -> dict:
    """Provider-friendly parameters schema from a model's fields (via the builder)."""
    properties: dict = {}
    required: list[str] = []
    for name, field in model.model_fields.items():
        schema, _, _ = _annotation_to_schema(field.annotation)
        if field.description:
            schema = {**schema, "description": field.description}
        properties[name] = schema
        if field.is_required():
            required.append(name)
    params: dict = {"type": "object", "properties": properties}
    if required:
        params["required"] = required
    return params


@dataclass
class ModelTerminator[M: BaseModel](Terminator):
    """A Terminator backed by a Pydantic model; ``.parse`` reads the instance."""

    model: type[M]

    def parse(self, result: AgentResult) -> M | None:
        """The accepted submission as a validated instance, or None if unaccepted."""
        name = self.declaration["name"]
        if result.terminator != name:
            return None
        raw = next(
            (tc.args for tc in reversed(result.tool_calls) if tc.name == name), None
        )
        return self.model.model_validate(raw) if raw is not None else None


def model_terminator[M: BaseModel](
    model: type[M],
    *,
    name: str | None = None,
    description: str | None = None,
) -> ModelTerminator[M]:
    """Create a validating terminator from a Pydantic model.

    Field types and ``Field(description=...)`` define the tool schema; the terminator
    validates each submission with ``model.model_validate`` and returns the pydantic
    error JSON as the correction hint on failure. Defaults: ``name`` is the model class
    name, ``description`` is its docstring.
    """
    tool_name = name or model.__name__
    doc = (description or model.__doc__ or f"Submit a {model.__name__}.").strip()
    declaration = {
        "name": tool_name,
        "description": doc,
        "parameters": _params_schema(model),
    }

    async def validate(args: dict) -> Verdict:
        try:
            model.model_validate(args)
            return Verdict(True)
        except ValidationError as exc:
            return Verdict(False, exc.json())

    return ModelTerminator(declaration=declaration, validate=validate, model=model)
