"""Structured output from a Pydantic model via `model_terminator`.

The model's fields become the tool schema, `model_validate` is the check, and
`submit.parse(result)` returns the typed instance.

Run:  GEMINI_API_KEY=... python examples/structured_output.py "Jane Doe, jane@acme.io"
      OPENAI_API_KEY=... python examples/structured_output.py -p openai "Jane Doe"
"""

import asyncio

from pydantic import BaseModel, Field, field_validator

from _common import cli_provider
from llmka import (
    Message,
    Model,
    ReasoningEffort,
    create_agent,
    model_terminator,
)


class Contact(BaseModel):
    name: str = Field(description="Person's full name")
    email: str = Field(description="Email address")
    company: str | None = Field(default=None, description="Company or organization")

    @field_validator("email")
    @classmethod
    def _valid_email(cls, v: str) -> str:
        if "@" not in v or "." not in v.split("@")[-1]:
            raise ValueError("must be a valid address like name@host.com")
        return v


submit = model_terminator(Contact)


async def main() -> None:
    provider, api_key, args = cli_provider()
    text = args[0] if args else "Jane Doe, jane@acme.io, Acme Corp"
    agent = create_agent(
        provider=provider,
        api_key=api_key,
        model=Model.WORKHORSE,
        tools=[],
        terminators=[submit],
        system_prompt="Extract the contact from the user's text and submit it.",
        prefix_messages=[],
        reasoning_effort=ReasoningEffort.LOW,
        max_steps=3,
        timeout_seconds=90.0,
    )
    result = await agent.run([Message.user(text)])

    contact = submit.parse(result)  # Contact | None, already validated
    if contact is None:
        print("no valid contact was produced")
        return
    print("contact:", contact)
    print(f"cost: ${result.cost_usd:.5f}")


if __name__ == "__main__":
    asyncio.run(main())
