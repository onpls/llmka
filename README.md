# llmka

A small, **framework-independent** toolkit for building LLM clients and agents. No
LangChain, no LangGraph — just raw HTTP (`httpx`) and `pydantic`, and you own the loop.

- A small, readable core with few dependencies.
- Provider-neutral **model tiers** and one neutral **message** format.
- One provider today (Gemini); adding another means implementing two hooks.

Requires Python >= 3.14.

```bash
pip install llmka
```

## Quickstart

```python
from llmka import create_agent, Provider, Model, Message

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
```

Every argument is required — you set the whole configuration yourself. The snippets below
shorten it to `create_agent(...)`.

## Features

### Tools

`@tool` turns a typed async function into a tool: the type hints become the parameter
schema and the docstring becomes the description.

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

A terminator checks the model's answer instead of just ending the loop. A `@terminator`
returns a `Verdict`; if it's rejected, the feedback goes back to the model, which fixes
the answer and resubmits (up to `max_steps`).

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

`model_terminator(Model)` builds a validating terminator from a Pydantic model: the
fields become the tool schema, `model_validate` does the check, and `.parse(result)`
gives you the typed instance.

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

`model` is a **capability tier** — `Model.FLAGSHIP` (smartest), `Model.WORKHORSE`
(balanced), `Model.CHEAP` (fastest). Each provider maps it to a real model id, so changing
model or provider is a one-word change.

```python
agent = create_agent(provider=Provider.GEMINI, model=Model.FLAGSHIP, ...)
```

Gemini: FLAGSHIP → `gemini-3.1-pro-preview`, WORKHORSE → `gemini-3.5-flash`, CHEAP →
`gemini-3.5-flash-lite`. `reasoning_effort` (`ReasoningEffort.LOW … MAX`) sets the
thinking budget.

OpenAI (`Provider.OPENAI`): FLAGSHIP → `gpt-5.6-sol`, WORKHORSE → `gpt-5.6-terra`, CHEAP →
`gpt-5.6-luna`. It uses the Responses API (so reasoning survives tool turns). Prompt
caching is implicit by default (hits show in `result.cached_tokens` / `cache_rate`), and
`setup_cache` opts into *explicit* caching — see below. Here `reasoning_effort` maps to
the effort level (`minimal … high`).

### Provider fallback

`create_agent_with_fallback` builds a primary and a fallback agent from the same config
(same tier, tools, prompt — only the provider and api key differ) and returns a
`FallbackAgent`. If the primary provider's API errors out — a rate limit, an outage, a bad
key — the whole run is retried on the fallback. `retry_on` picks which exceptions trigger
it (default: any `httpx` error).

```python
from llmka import create_agent_with_fallback, Provider, Model

agent = create_agent_with_fallback(
    provider=Provider.GEMINI,          # tried first
    fallback_provider=Provider.OPENAI, # takes over on a primary API error
    api_key=gemini_key,
    fallback_api_key=openai_key,
    model=Model.WORKHORSE, tools=[...], terminators=[...],
    system_prompt="...", prefix_messages=[], reasoning_effort=None,
    max_steps=8, timeout_seconds=90.0,
)
result = await agent.run([Message.user("hi")])   # same run() as a plain agent
```

Failover is at the `run()` boundary: the fallback restarts from your neutral messages, so
no provider-specific reasoning state crosses over. The catch with **tools**: a tool already
executed in the failed primary attempt runs *again* in the fallback (the run replays from
the start, it doesn't resume) — keep tools idempotent, or accept the replay. A tool
*raising* is not an API error and never triggers failover. To wrap two agents you built
yourself, use `FallbackAgent(primary, fallback, retry_on=(httpx.HTTPError,))` directly.

To observe failovers — log them, bump a metric, page a monitoring system — pass an
`on_failover` callback. It's called with the primary's exception the moment a failover
happens, and may be sync or async (an async hook is awaited); a hook that raises is logged
and ignored so a broken monitor never sinks the run.

```python
async def on_failover(error: BaseException) -> None:
    metrics.increment("llm.failover")
    await alert(f"primary LLM failed: {error!r}")

agent = create_agent_with_fallback(..., on_failover=on_failover)
```

Without a hook, a failover still emits a `logging.WARNING` on the `llmka.fallback` logger.

### Messages & multi-turn

The loop uses one neutral message format. Build turns with `Message.user()` /
`Message.assistant()`, and continue a conversation by passing the previous transcript back.

```python
history = [Message.user("My name is Sam.")]
r1 = await agent.run(history)
history = r1.contents + [Message.user("What's my name?")]
r2 = await agent.run(history)     # remembers "Sam"
```

### Caching

`setup_cache` makes the fixed prefix (system prompt + tools + `prefix_messages`) the
deliberate cache unit, and every `run()` reuses it. `run()` never caches on its own.

```python
setup = await agent.setup_cache(ttl_seconds=600)
print(setup.tokens, setup.cached, setup.cost_usd)
for q in questions:
    await agent.run([Message.user(q)])              # all reuse the cached prefix
```

The two providers cache in different shapes, but `setup_cache` is uniform — call it on
either and check `setup.cached`:

- **Gemini** creates a named remote cache (`setup.name`) and bills storage for the **full
  TTL** up front (deleting early doesn't save), so `setup.cost_usd` = write + storage. The
  cache expires on its own; `run()` raises `CacheExpiredError` once it has. Minimum prefix
  is 4096 tokens on Gemini 3.x — below it nothing is cached (`setup.cached is False`).
- **OpenAI** has no cache handle: `setup_cache` marks the prefix with a per-request
  breakpoint (`setup.name is None`, `setup.cached is True`), so there's no up-front cost —
  the 1.25× cache write lands on the **first run's** `result.cost_usd` and later runs read
  the prefix cheaply. Minimum prefix is 1024 tokens, and the prefix needs a user turn to
  anchor the breakpoint; otherwise it stays implicit.
- Even without `setup_cache`, both providers apply **implicit** prefix caching — see
  `result.cache_rate`.
- `await agent.count_tokens(messages)` gives an exact token count.

### Fixed prefix (`prefix_messages`)

`prefix_messages` is a fixed set of turns (a document, few-shot examples) added to the
start of every run — and put in the cache when one is set up, so it isn't re-sent each time.

```python
agent = create_agent(..., prefix_messages=[Message.user(long_document)])
await agent.setup_cache(ttl_seconds=600)          # the document rides in the cache
await agent.run([Message.user("Summarize section 3.")])
```

### Usage & cost

`AgentResult` adds up per-step **generation** usage across the whole run (cached-read
input is billed at the cheaper rate, so `cost_usd` already includes any cache hits).

```python
r = await agent.run([Message.user("hi")])
r.input_tokens, r.output_tokens, r.cached_tokens
r.cache_rate, r.cost_usd
print(r.format_trace())     # thoughts, tool calls/results, nudges, per step
```

The one-time **cache write + storage** cost is separate. It's on the `CacheSetup` that
`setup_cache` returns, not on the per-run `AgentResult`:

```python
setup = await agent.setup_cache(ttl_seconds=600)
setup.tokens            # prefix size that was cached
setup.write_cost_usd    # one-time write (0 on Gemini — no write fee)
setup.storage_cost_usd  # storage for the FULL ttl_seconds, billed up front
setup.cost_usd          # write + storage
```

So the total for a cached workload is `setup.cost_usd` once, plus each run's `r.cost_usd`.
When the prefix is below the provider minimum, nothing is cached (`setup.cached is False`)
and all cost fields are `0.0`.

## Examples

Run with `GEMINI_API_KEY=... python examples/<name>.py`:

- `multi_turn.py` — multi-turn conversation, no tools.
- `tools.py` — a multi-tool ReAct agent with a validated terminator.
- `structured_output.py` — structured output from a Pydantic model.
- `tools_and_structured_output.py` — tools + structured output together.
- `explicit_caching.py` — cache a document prefix, answer questions that reuse it.
- `implicit_caching.py` — automatic prefix caching (no `setup_cache`).
- `fallback.py` — fail a run over to a second provider when the first errors.
