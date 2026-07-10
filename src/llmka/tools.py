"""Tools and terminators: typed async functions → JSON declarations + invokers.

`tool` and `terminator` share one builder (`_declaration_and_invoker`): type hints
become the parameter schema, the docstring becomes the description. A tool's function
returns a str result; a terminator's returns a `Verdict` that the ReAct loop uses to
decide whether to end.
"""

import inspect
import types
import typing
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

ToolHandler = Callable[[dict], Awaitable[str]]


@dataclass
class Tool:
    declaration: dict
    handler: ToolHandler


@dataclass
class Verdict:
    """A terminator's ruling on a submission.

    accepted ends the loop; on rejection, feedback is shown to the model as the tool
    result so it can correct and resubmit.
    """

    accepted: bool
    feedback: str = ""


TerminatorHandler = Callable[[dict], Awaitable[Verdict]]


@dataclass
class Terminator:
    declaration: dict
    validate: TerminatorHandler


def _annotation_to_schema(tp) -> tuple[dict, bool, str | None]:
    """Convert a Python type annotation to (json_schema, is_optional, description)."""
    description: str | None = None

    # Unwrap Annotated[T, "description", ...]
    if typing.get_origin(tp) is typing.Annotated:
        inner = typing.get_args(tp)
        tp = inner[0]
        for extra in inner[1:]:
            if isinstance(extra, str):
                description = extra
                break

    # Detect T | None (handles both typing.Union and Python 3.10+ X|Y syntax)
    is_optional = False
    origin = typing.get_origin(tp)
    if (
        origin is typing.Union
        or hasattr(types, "UnionType")
        and isinstance(tp, types.UnionType)
    ):
        non_none = [a for a in typing.get_args(tp) if a is not type(None)]
        if len(non_none) == 1:
            is_optional, tp = True, non_none[0]
            origin = typing.get_origin(tp)

    if tp is str:
        return {"type": "string"}, is_optional, description
    if tp is int:
        return {"type": "integer"}, is_optional, description
    if tp is float:
        return {"type": "number"}, is_optional, description
    if tp is bool:
        return {"type": "boolean"}, is_optional, description
    if origin is list:
        item_args = typing.get_args(tp)
        if item_args:
            item_schema, _, _ = _annotation_to_schema(item_args[0])
            return {"type": "array", "items": item_schema}, is_optional, description
        return {"type": "array"}, is_optional, description
    return {"type": "string"}, is_optional, description  # fallback


def _declaration_and_invoker(fn: Callable) -> tuple[dict, Callable]:
    """Build a function's JSON declaration and an args-dict → call invoker.

    Docstring → description.
    Annotated[T, "desc"] → per-parameter description in JSON schema.
    T | None or a default value → not required in schema.

    The invoker returns whatever ``fn`` returns (a str for tools, a Verdict for
    terminators), so `tool` and `terminator` share this builder.
    """
    hints = typing.get_type_hints(fn, include_extras=True)
    sig = inspect.signature(fn)

    properties: dict = {}
    required: list[str] = []

    for name, param in sig.parameters.items():
        tp = hints.get(name)
        if tp is None:
            continue
        schema, is_optional, desc = _annotation_to_schema(tp)
        if desc:
            schema = {**schema, "description": desc}
        properties[name] = schema
        if param.default is inspect.Parameter.empty and not is_optional:
            required.append(name)

    parameters: dict = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required

    declaration = {
        "name": fn.__name__,
        "description": (inspect.getdoc(fn) or "").strip(),
        "parameters": parameters,
    }

    async def invoke(args: dict):
        kwargs: dict = {}
        for name, param in sig.parameters.items():
            if name in args:
                kwargs[name] = args[name]
            elif param.default is inspect.Parameter.empty:
                kwargs[name] = None  # T | None annotation with no Python default
            # else: has a Python default — omit, let Python apply it
        return await fn(**kwargs)

    return declaration, invoke


def tool(fn: Callable) -> Tool:
    """Create a Tool from a typed async function returning a str result."""
    declaration, invoke = _declaration_and_invoker(fn)
    return Tool(declaration=declaration, handler=invoke)


def terminator(fn: Callable) -> Terminator:
    """Create a Terminator from a typed async function returning a Verdict.

    Like `tool`, but the function validates the model's submission: it returns a
    Verdict, and the ReAct loop ends only when one is accepted.
    """
    declaration, invoke = _declaration_and_invoker(fn)
    return Terminator(declaration=declaration, validate=invoke)
