"""Reuse a cached prefix across many runs.

`setup_cache()` writes the agent's fixed prefix (system prompt + tools) to the provider
cache once; every `run()` then references it, so the write amortizes across calls. The
cache is deleted automatically on `async with` exit.

Note: the prefix must exceed the provider minimum (4096 tokens for Gemini 3.x) to be
cached. Below that, `setup_cache` returns None and runs proceed uncached — Gemini's
implicit caching still applies (same 4096-token minimum), so `cache_rate` may still be
non-zero.

Run:  GEMINI_API_KEY=... python examples/cached_agent.py
"""

import asyncio
import os

from llmka import AgentResult, Message, Model, Provider, Text, create_agent

# In a real app this prefix is large (a long policy doc, knowledge base, or tool set) —
# that's when caching pays off. Kept short here for the example.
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
    async with create_agent(
        provider=Provider.GEMINI,
        api_key=os.environ["GEMINI_API_KEY"],
        model=Model.WORKHORSE,
        tools=[],
        terminators=[],
        system_prompt=SYSTEM_PROMPT,
        reasoning_effort=None,
        max_steps=1,
        timeout_seconds=90.0,
    ) as agent:
        setup = await agent.setup_cache(ttl_seconds=600)  # write once
        print(f"prefix: {setup.tokens} tokens (cache min {setup.min_tokens})")
        print("cache:", setup.name or "(prefix too small — running uncached)")

        for q in QUESTIONS:  # every run reuses the cache
            result = await agent.run([Message.user(q)])
            print(f"\nQ: {q}")
            print(f"A: {answer_text(result)}")
            print(f"   cache: {result.cache_rate:.0%}  cost: ${result.cost_usd:.5f}")
    # clear_cache() ran on exit — the cache this agent created is deleted.


if __name__ == "__main__":
    asyncio.run(main())
