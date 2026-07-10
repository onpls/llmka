"""Document Q&A over a cached prefix.

The document is the agent's fixed ``prefix_messages`` (a starting message chain) rather
than stuffed into every prompt. ``setup_cache()`` bakes those messages (+ system prompt)
into the provider cache once, so each question reuses them — the document isn't re-sent
or billed at the full input rate on every call. Without a cache the prefix messages are
simply prepended inline instead.

Run:  GEMINI_API_KEY=... python examples/document_qa.py
"""

import asyncio
import os

from llmka import AgentResult, Message, Model, Provider, Text, create_agent

# A real document is long (a contract, manual, knowledge base) — that's exactly when
# caching a fixed prefix pays off. Repeated here to clear the 4096-token cache minimum.
DOCUMENT = (
    "ACME STORE POLICY. Returns: accepted within 30 days with a receipt; refunds go "
    "to the original payment method within 5 business days. Shipping: US, EU, and UK; "
    "standard 3-5 business days; express 1-2 days for an extra $15. Accounts: reset "
    "your password from the account page via 'Forgot password'. Warranty: electronics "
    "carry a 1-year limited warranty covering manufacturing defects, not accidental "
    "damage. Support hours: Mon-Fri 9am-6pm ET."
) * 40

PREFIX_MESSAGES = [
    Message.user(f"Reference document:\n{DOCUMENT}"),
    Message.assistant("Understood. I'll answer questions using this document."),
]

QUESTIONS = [
    "How long is the return window?",
    "Do you ship express, and how much extra?",
    "What does the warranty cover?",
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
        prefix_messages=PREFIX_MESSAGES,  # the document rides in the cached prefix
        reasoning_effort=None,
        max_steps=1,
        timeout_seconds=90.0,
    )

    setup = await agent.setup_cache(ttl_seconds=600)
    print(f"cached prefix: {setup.tokens} tokens (min {setup.min_tokens})")
    if setup.cached:
        print(f"  {setup.name}")
        print(f"  est. cost ${setup.cost_usd:.5f} for the {setup.ttl_seconds}s TTL")
    else:
        print("  (below cache minimum — prefix prepended inline instead)")

    for q in QUESTIONS:  # each question reuses the cached document
        result = await agent.run([Message.user(q)])
        print(f"\nQ: {q}")
        print(f"A: {answer_text(result)}")
        print(f"   cache: {result.cache_rate:.0%}  cost: ${result.cost_usd:.5f}")


if __name__ == "__main__":
    asyncio.run(main())
