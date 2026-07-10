"""Provider fallback: when the primary provider errors, the fallback saves the run.

``create_agent_with_fallback`` builds a primary + fallback agent from one config and
retries the whole run on the fallback if the primary's API raises. To make the takeover
visible without waiting for a real outage, this demo hands the primary (Gemini) a
deliberately invalid key, so its first call fails and OpenAI answers instead. In real
use both keys are valid and the fallback only engages when the primary actually fails.

Run:  OPENAI_API_KEY=... python examples/fallback.py
"""

import asyncio
import os

from llmka import Message, Model, Provider, create_agent_with_fallback

FALLBACK_KEY_ENV = "OPENAI_API_KEY"


async def on_failover(error: BaseException) -> None:
    # Where you'd bump a metric or notify a monitoring system; here we just print.
    # It can be async, so awaiting an HTTP notification is fine.
    print(f"[on_failover] primary failed: {type(error).__name__}\n")


async def main() -> None:
    try:
        fallback_api_key = os.environ[FALLBACK_KEY_ENV]
    except KeyError:
        raise SystemExit(f"set {FALLBACK_KEY_ENV} to run this example") from None

    agent = create_agent_with_fallback(
        provider=Provider.GEMINI,
        fallback_provider=Provider.OPENAI,
        api_key="invalid-key-to-force-a-primary-failure",
        fallback_api_key=fallback_api_key,
        model=Model.WORKHORSE,
        tools=[],
        terminators=[],
        system_prompt="Answer in one short sentence.",
        prefix_messages=[],
        reasoning_effort=None,
        max_steps=1,
        timeout_seconds=90.0,
        on_failover=on_failover,  # fires when the primary errors out
    )

    print("primary  : Gemini (bad key — will fail)")
    print("fallback : OpenAI (should answer)\n")

    result = await agent.run([Message.user("Name a primary color.")])
    print(f"answer: {result.answer_text}")
    print(f"cost:   ${result.cost_usd:.5f}")


if __name__ == "__main__":
    asyncio.run(main())
