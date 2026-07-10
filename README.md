# llmka

A lightweight, **framework-independent** toolkit for building LLM clients and agents.
No LangChain, no LangGraph — just raw HTTP (`httpx`) and `pydantic`, and you own the loop.

- Small, transparent core you can read end-to-end; minimal dependencies.
- Provider-neutral **model tiers** and a neutral **message** format.
- One provider today (Gemini); others slot in by implementing two hooks.

Requires Python >= 3.14.

```bash
pip install llmka
```

## Quickstart

```python
import asyncio
from llmka import create_agent, Provider, Model, Message

async def main():
    agent = create_agent(
        provider=Provider.GEMINI,
        api_key="...",              # your Gemini API key
        model=Model.WORKHORSE,      # FLAGSHIP | WORKHORSE | CHEAP
        tools=[],
        terminators=[],
        system_prompt="You are a helpful assistant.",
        prefix_messages=[],
        reasoning_effort=None,
        max_steps=8,
        timeout_seconds=90.0,
    )
    result = await agent.run([Message.user("Say hi in one word.")])
    print(result.format_trace())

asyncio.run(main())
```

Every argument is required — you state the full configuration explicitly. The snippets
below abbreviate construction as `create_agent(...)`.

## Features

### Tools

`@tool` turns a typed async function into a JSON-schema tool: type hints become the
parameter schema, the docstring becomes the description.

```python
from typing import Annotated
from llmka import tool

@tool
async def get_weather(city: Annotated[str, "City name"]) -> str:
    """Return the current weather for a city."""
    return f"It's sunny in {city}."

agent = create_agent(..., tools=[get_weather])
result = await agent.run([Message.user("Weather in Oslo?")])
```

### Validated termination

Terminators *validate* the model's answer instead of blindly ending the loop. A
`@terminator` returns a `Verdict`; on rejection the feedback is fed back and the model
corrects and resubmits (bounded by `max_steps`).

```python
from llmka import terminator, Verdict

@terminator
async def final_answer(amount: Annotated[str, "e.g. '92 EUR'"]) -> Verdict:
    """Submit the final answer."""
    if "EUR" not in amount:
        return Verdict(False, "Include the currency, e.g. '92 EUR'.")
    return Verdict(True)

agent = create_agent(..., terminators=[final_answer])
result = await agent.run([Message.user("Convert 100 USD at 0.92.")])
assert result.terminator == "final_answer"   # None if never accepted
```

### Structured output (Pydantic)

`model_terminator(Model)` builds a validating terminator straight from a Pydantic model:
the fields become the tool schema, `model_validate` is the check, and `.parse(result)`
returns the typed instance.

```python
from pydantic import BaseModel, Field
from llmka import model_terminator

class Contact(BaseModel):
    name: str = Field(description="Full name")
    email: str = Field(description="Email address")

submit = model_terminator(Contact)
agent = create_agent(..., tools=[], terminators=[submit])
result = await agent.run([Message.user("Jane Doe, jane@acme.io")])
contact: Contact | None = submit.parse(result)
```

### Model tiers & providers

`model` is a provider-neutral **capability tier** — `Model.FLAGSHIP` (smartest),
`Model.WORKHORSE` (balanced), `Model.CHEAP` (fastest). Each provider maps it to a concrete
id, so switching model or provider is a one-token change.

```python
agent = create_agent(provider=Provider.GEMINI, model=Model.FLAGSHIP, ...)
```

Gemini: FLAGSHIP → `gemini-3.1-pro-preview`, WORKHORSE → `gemini-3.5-flash`, CHEAP →
`gemini-3.5-flash-lite`. `reasoning_effort` (`ReasoningEffort.LOW … MAX`) sets the
thinking budget.

### Messages & multi-turn

The loop speaks a neutral message format. Build turns with `Message.user()` /
`Message.assistant()`, and continue a conversation by passing the prior transcript back.

```python
history = [Message.user("My name is Sam.")]
r1 = await agent.run(history)
history = r1.contents + [Message.user("What's my name?")]
r2 = await agent.run(history)     # remembers "Sam"
```

### Caching

Caching is explicit — `run()` never writes a cache on its own. `setup_cache` caches the
fixed prefix (system prompt + tools + `prefix_messages`) once; every `run()` reuses it.

```python
setup = await agent.setup_cache(ttl_seconds=600)
print(setup.tokens, setup.cached, setup.cost_usd)   # cost = write + full-TTL storage
for q in questions:
    await agent.run([Message.user(q)])              # all reuse the cache
```

- Below the provider minimum (4096 tokens on Gemini 3.x) the create is rejected and it
  runs uncached (`setup.cached is False`).
- Gemini bills storage for the **full TTL** (deleting early doesn't save), so the cache
  just auto-expires; `run()` raises `CacheExpiredError` past it.
- Without an explicit cache, Gemini's **implicit** prefix caching still applies for free —
  see `result.cache_rate`.
- `await agent.count_tokens(messages)` gives an exact token count.

### Fixed prefix (`prefix_messages`)

`prefix_messages` is a fixed chain (a document, few-shot examples) prepended to every run —
and baked into the cache when one is set up, so it isn't re-sent per request.

```python
agent = create_agent(..., prefix_messages=[Message.user(long_document)])
await agent.setup_cache(ttl_seconds=600)          # the document rides in the cache
await agent.run([Message.user("Summarize section 3.")])
```

### Usage & cost

`AgentResult` aggregates per-step **generation** usage across the whole run (cached-read
input is billed at the cheaper rate, so `cost_usd` already reflects any cache hits).

```python
r = await agent.run([Message.user("hi")])
r.input_tokens, r.output_tokens, r.cached_tokens
r.cache_rate, r.cost_usd
print(r.format_trace())     # thoughts, tool calls/results, nudges, per step
```

The one-time **cache write + storage** cost is separate — it's on the `CacheSetup` that
`setup_cache` returns, not on the per-run `AgentResult`:

```python
setup = await agent.setup_cache(ttl_seconds=600)
setup.tokens            # prefix size that was cached
setup.write_cost_usd    # one-time write (0 on Gemini — no write fee)
setup.storage_cost_usd  # storage for the FULL ttl_seconds, billed up front
setup.cost_usd          # write + storage
```

So the total bill for a cached workload is `setup.cost_usd` once, plus each run's
`r.cost_usd`. When the prefix is below the provider minimum nothing is cached
(`setup.cached is False`) and all cost fields are `0.0`.

## Examples

Run with `GEMINI_API_KEY=... python examples/<name>.py`:

- `multi_turn.py` — multi-turn conversation, no tools.
- `tools.py` — a multi-tool ReAct agent with a validated terminator.
- `structured_output.py` — structured output from a Pydantic model.
- `tools_and_structured_output.py` — tools + structured output together.
- `explicit_caching.py` — cache a document prefix, answer questions that reuse it.
- `implicit_caching.py` — automatic prefix caching (no `setup_cache`).

## Adding a provider

Subclass `Agent`, set the `models` tier→id map (plus per-tier pricing and thinking
budgets), and implement the hooks: `_endpoint`, `_apply_auth`, `_build_body` (serialize
neutral messages → request), `_parse_step` (parse → neutral message), and `_parse_usage`.
The ReAct loop, tracing, caching, and usage accounting are shared. Then add a `Provider`
value and a `_REGISTRY` line in `factory.py`. `GeminiAgent` is the reference.

## Status

Early (0.1.0) — the public API is not yet stable. One provider (Gemini) today; the design
is set up so others slot in by implementing the two message hooks.
