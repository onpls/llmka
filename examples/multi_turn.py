"""Multi-turn chat — no tools, the conversation is carried across runs.

Run:  GEMINI_API_KEY=... python examples/multi_turn.py
"""

import asyncio
import os

from llmka import Message, Model, Provider, Text, create_agent


def last_text(result) -> str:
    for msg in reversed(result.contents):
        if msg.role == "assistant":
            parts = [p.text for p in msg.parts if isinstance(p, Text)]
            if parts:
                return " ".join(parts)
    return ""


async def main() -> None:
    agent = create_agent(
        provider=Provider.GEMINI,
        api_key=os.environ["GEMINI_API_KEY"],
        model=Model.WORKHORSE,
        tools=[],
        terminators=[],
        system_prompt="You are a concise assistant.",
        prefix_messages=[],
        reasoning_effort=None,
        max_steps=1,
        timeout_seconds=90.0,
    )

    history: list[Message] = []
    for turn in ["My name is Sam.", "What's my name?"]:
        history.append(Message.user(turn))
        result = await agent.run(history)
        history = result.contents  # carry the full transcript into the next turn
        print(f"You: {turn}\nBot: {last_text(result)}\n")


if __name__ == "__main__":
    asyncio.run(main())
