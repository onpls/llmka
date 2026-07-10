"""Reuse a cached prefix across many runs.

`setup_cache()` writes the agent's fixed prefix (system prompt + tools) to the provider
cache once; every `run()` then references it, so the write amortizes across calls. The
cache auto-expires at its TTL — Gemini bills storage for the full TTL (deleting early
doesn't save), so there's no teardown; pick a TTL that matches how long you'll use it.

The prefix must exceed the provider minimum (4096 tokens for Gemini 3.x) to be cached;
below that, `setup_cache` runs uncached (Gemini's implicit caching still applies). This
demo repeats a short prompt to clear that minimum.

Run:  GEMINI_API_KEY=... python examples/cached_agent.py
"""

import asyncio
import os

from llmka import AgentResult, Message, Model, Provider, Text, create_agent

# In a real app this prefix is large (a long policy doc, knowledge base, or tool set) —
# that's when caching pays off. Kept short here and repeated below for the example.
SYSTEM_PROMPT = (
    "You are the support assistant for Acme Store. Answer concisely from policy: "
    "returns are accepted within 30 days with a receipt; refunds issue to the original "
    "payment method within 5 business days; we ship to the US, EU, and UK; standard "
    "shipping is 3-5 business days; password resets are done from the account page via "
    "'Forgot password'. If a question is outside this policy, say you don't know."
)

QUESTIONS = [
    "What's the return window?",
    "Do you ship to the UK?",
    "How do I reset my password?",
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
        system_prompt=SYSTEM_PROMPT,
        prefix_messages=[],
        reasoning_effort=None,
        max_steps=1,
        timeout_seconds=90.0,
    )

    setup = await agent.setup_cache(ttl_seconds=600)  # write once; auto-expires at TTL
    print(f"prefix: {setup.tokens} tokens (cache min {setup.min_tokens})")
    if setup.cached:
        print(f"cache: {setup.name}")
        print(f"  est. cost ${setup.cost_usd:.5f} for the {setup.ttl_seconds}s TTL")
    else:
        print("cache: (prefix too small — running uncached)")

    for q in QUESTIONS:  # every run reuses the cache
        result = await agent.run([Message.user(q)])
        print(f"\nQ: {q}")
        print(f"A: {answer_text(result)}")
        print(f"   cache: {result.cache_rate:.0%}  cost: ${result.cost_usd:.5f}")


if __name__ == "__main__":
    asyncio.run(main())
