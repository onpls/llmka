"""Implicit caching — no setup_cache, just a large shared prefix reused across runs.

Gemini and OpenAI both cache a repeated prompt prefix automatically (best-effort, no
storage cost) — watch the `cache:` rate. For guaranteed savings on Gemini use
`setup_cache` (explicit). The short policy is repeated to clear the cache minimum.

Run:  GEMINI_API_KEY=... python examples/implicit_caching.py
      OPENAI_API_KEY=... python examples/implicit_caching.py -p openai
"""

import asyncio

from _common import cli_provider
from llmka import Message, Model, create_agent

# A short policy repeated to clear the 4096-token cache minimum for the demo.
DOCUMENT = (
    "ACME STORE POLICY. Returns: accepted within 30 days with a receipt; refunds go "
    "to the original payment method within 5 business days. Shipping: US, EU, and UK; "
    "standard 3-5 business days; express 1-2 days for an extra $15. Accounts: reset "
    "your password from the account page via 'Forgot password'. Warranty: electronics "
    "carry a 1-year limited warranty covering manufacturing defects, not accidental "
    "damage. Support hours: Mon-Fri 9am-6pm ET."
) * 45

PREFIX_MESSAGES = [
    Message.user(f"Reference document:\n{DOCUMENT}"),
    Message.assistant("Understood. I'll answer questions using this document."),
]

QUESTIONS = [
    "How long is the return window?",
    "Do you ship express, and how much extra?",
    "What does the warranty cover?",
    "What are the support hours?",
]


async def main() -> None:
    provider, api_key, _ = cli_provider()
    agent = create_agent(
        provider=provider,
        api_key=api_key,
        model=Model.WORKHORSE,
        tools=[],
        terminators=[],
        system_prompt="Answer using only the reference document.",
        prefix_messages=PREFIX_MESSAGES,
        reasoning_effort=None,
        max_steps=1,
        timeout_seconds=90.0,
    )
    # No setup_cache() — the shared prefix relies on implicit caching alone.
    print(f"shared prefix: {await agent.count_tokens(PREFIX_MESSAGES)} tokens\n")

    for q in QUESTIONS:  # first call is cold; later calls should hit the implicit cache
        result = await agent.run([Message.user(q)])
        print(f"Q: {q}")
        print(f"A: {result.answer_text}")
        print(
            f"   cached {result.cached_tokens}/{result.input_tokens} tokens "
            f"({result.cache_rate:.0%})  cost: ${result.cost_usd:.5f}\n"
        )


if __name__ == "__main__":
    asyncio.run(main())
