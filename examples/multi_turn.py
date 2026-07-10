"""Multi-turn chat — no tools, the conversation is carried across runs.

Run:  GEMINI_API_KEY=... python examples/multi_turn.py
      OPENAI_API_KEY=... python examples/multi_turn.py --provider openai
"""

import asyncio

from _common import cli_provider
from llmka import Message, Model, create_agent


async def main() -> None:
    provider, api_key, _ = cli_provider()
    agent = create_agent(
        provider=provider,
        api_key=api_key,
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
        print(f"You: {turn}\nBot: {result.answer_text}\n")


if __name__ == "__main__":
    asyncio.run(main())
