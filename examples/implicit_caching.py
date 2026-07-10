"""Observe *implicit* caching — no setup_cache, just a shared prefix reused across runs.

Gemini caches repeated prompt prefixes automatically (on by default for 2.5+/3.x), with
no cache to create or manage and no storage cost. This agent has a large fixed
prefix (system prompt + prefix_messages) but never calls `setup_cache`; each `run()`
re-sends that prefix followed by a new question, so from the second call on the shared
prefix should hit the implicit cache — watch the `cache:` rate climb.

Caveat: implicit hits are best-effort — not guaranteed and often inconsistent (they
depend on timing and load, and any change to the prefix misses). For guaranteed savings
use `setup_cache` (explicit). Requires a prefix over the minimum (4096 tokens on Gemini
3.x) — the short policy is repeated below to clear it.

Run:  GEMINI_API_KEY=... python examples/implicit_caching.py
"""

import asyncio
import os

from llmka import AgentResult, Message, Model, Provider, Text, create_agent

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


def answer_text(result: AgentResult) -> str:
    """The latest assistant text from the transcript."""
    for msg in reversed(result.contents):
        if msg.role == "assistant":
            texts = [p.text for p in msg.parts if isinstance(p, Text)]
            if texts:
                return " ".join(texts)
    return "(no text answer)"


async def main() -> None:
    agent = create_agent(
        provider=Provider.GEMINI,
        api_key=os.environ["GEMINI_API_KEY"],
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
        print(f"A: {answer_text(result)}")
        print(
            f"   cached {result.cached_tokens}/{result.input_tokens} tokens "
            f"({result.cache_rate:.0%})  cost: ${result.cost_usd:.5f}\n"
        )


if __name__ == "__main__":
    asyncio.run(main())
