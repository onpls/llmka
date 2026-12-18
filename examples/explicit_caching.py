"""Document Q&A over a cached prefix.

The document is the agent's `prefix_messages`; `setup_cache` makes it (+ system prompt)
the deliberate cache unit, so each question reuses it instead of paying full input.
The two providers cache differently: Gemini creates a named remote cache billed for the
whole TTL up front, while OpenAI has no handle — it marks the prefix with a per-request
cache breakpoint and bills the write on the first run instead. Either way `setup.cached`
is True and later runs read the prefix more cheaply.

Run:  GEMINI_API_KEY=... python examples/explicit_caching.py
      OPENAI_API_KEY=... python examples/explicit_caching.py -p openai
"""

import asyncio

from _common import cli_provider
from llmka import Message, Model, create_agent

# A short policy repeated to clear the 4096-token cache minimum for the demo.
DOCUMENT = (
    "ACME STORE POLICY.x Returns: accepted within 30 days with a receipt; refunds go "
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
]


async def main() -> None:
    provider, api_key, _ = cli_provider()
    agent = create_agent(
        provider=provider,
        api_key=api_key,
        model=Model.CHEAP,  # Gemini 4 tiers cache implicitly only; CHEAP is Gemini 3.x
        tools=[],
        terminators=[],
        system_prompt="Answer using only the reference document.",
        prefix_messages=PREFIX_MESSAGES,  # the document rides in the cached prefix
        reasoning_effort=None,
        max_steps=1,
        timeout_seconds=90.0,
    )

    # setup_cache works on any provider: Gemini 3.x creates a real cache; OpenAI marks a
    # prefix breakpoint; Gemini 4 (implicit only) returns an uncached setup.
    setup = await agent.setup_cache(ttl_seconds=600)
    print(f"cached prefix: {setup.tokens} tokens (min {setup.min_tokens})")
    if setup.cached and setup.name:
        print(f"  handle {setup.name}")
        print(f"  est. cost ${setup.cost_usd:.5f} for the {setup.ttl_seconds}s TTL")
    elif setup.cached:
        print("  explicit prefix breakpoint (cache write billed on the first run)")
    else:
        print("  (prefix below the cache minimum; sent inline)")

    for q in QUESTIONS:  # each question reuses the cached document
        result = await agent.run([Message.user(q)])
        print(f"\nQ: {q}")
        print(f"A: {result.answer_text}")
        print(f"   cache: {result.cache_rate:.0%}  cost: ${result.cost_usd:.5f}")


if __name__ == "__main__":
    asyncio.run(main())
