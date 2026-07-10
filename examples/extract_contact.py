"""Structured output straight from a Pydantic model.

`model_terminator(Contact)` turns the model into a validating terminator: its fields
become the tool schema the LLM fills, `Contact.model_validate` checks each submission,
and a ValidationError is fed back as the correction hint. `submit.parse(result)` returns
the accepted, typed `Contact` instance.

Run:  GEMINI_API_KEY=... python examples/extract_contact.py "Jane Doe, jane@acme.io"
"""

import asyncio
import os
import sys

from pydantic import BaseModel, Field, field_validator

from llmka import (
    Message,
    Model,
    Provider,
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


async def main(text: str) -> None:
    agent = create_agent(
        provider=Provider.GEMINI,
        api_key=os.environ["GEMINI_API_KEY"],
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
    text = sys.argv[1] if len(sys.argv) > 1 else "Jane Doe, jane@acme.io, Acme Corp"
    asyncio.run(main(text))
