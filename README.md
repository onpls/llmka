# llmka

A small, **framework-independent** toolkit for building LLM clients and agents. No
LangChain, no LangGraph — just raw HTTP (`httpx`) and `pydantic`, and you own the loop.

- Small, readable core; two runtime dependencies (`httpx`, `pydantic`).
- Provider-neutral **model tiers** and one neutral **message** format.
- Two providers — **Gemini** and **OpenAI** — with failover between them built in.

Requires Python >= 3.12.

```bash
pip install llmka
```

## Quickstart

```python
from llmka import create_agent, Provider, Model, Message

agent = create_agent(
    provider=Provider.GEMINI,
    api_key="...",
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
print(result.answer_text)
```

Every argument is required — you set the whole configuration. The snippets below shorten it
to `create_agent(...)`.

## Features

### Tools

`@tool` turns a typed async function into a tool: the type hints become the parameter
schema, the docstring becomes the description.

```python
from typing import Annotated
from llmka import tool

@tool
async def get_weather(city: Annotated[str, "City name"]) -> str:
    """Return the current weather for a city."""
    return f"It's sunny in {city}."

agent = create_agent(..., tools=[get_weather])
```

### Validated termination

A terminator checks the model's answer instead of just ending the loop. It returns a
`Verdict`; a rejection sends the feedback back to the model, which resubmits (up to
`max_steps`).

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

`model_terminator(Model)` builds a validating terminator from a Pydantic model: fields
become the schema, `model_validate` is the check, and `.parse(result)` returns the typed
instance.

```python
from pydantic import BaseModel, Field
from llmka import model_terminator

class Contact(BaseModel):
    name: str = Field(description="Full name")
    email: str = Field(description="Email address")

submit = model_terminator(Contact)
agent = create_agent(..., terminators=[submit])
result = await agent.run([Message.user("Jane Doe, jane@acme.io")])
contact: Contact | None = submit.parse(result)
```

### Model tiers & providers

`model` is a **capability tier** — `FLAGSHIP` (smartest), `WORKHORSE` (balanced), `CHEAP`
(fastest). Each provider maps it to a real model id, so switching model or provider is a
one-word change.

- **Gemini** (`Provider.GEMINI`) — FLAGSHIP `gemini-4-neon`, WORKHORSE `gemini-4-hydrogen`,
  CHEAP `gemini-3.5-flash-lite`; `reasoning_effort` maps to a thinking level (`NONE` →
  the model's lowest, since Gemini has no "off").
- **OpenAI** (`Provider.OPENAI`) — Responses API, so reasoning survives tool turns;
  `reasoning_effort` maps to an effort level (`none … max`).

### Provider fallback

`create_agent_with_fallback` builds a primary and a fallback agent from one config (only the
provider and api key differ) and returns a `FallbackAgent`. If the primary's API errors out
— rate limit, outage, bad key — the run is retried on the fallback. `retry_on` picks the
triggering exceptions (default: any `httpx` error).

```python
from llmka import create_agent_with_fallback, Provider, Model

agent = create_agent_with_fallback(
    provider=Provider.GEMINI,
    fallback_provider=Provider.OPENAI,
    api_key=gemini_key,
    fallback_api_key=openai_key,
    model=Model.WORKHORSE, tools=[...], terminators=[...],
    system_prompt="...", prefix_messages=[], reasoning_effort=None,
    max_steps=8, timeout_seconds=90.0,
)
result = await agent.run([Message.user("hi")])   # same run() as a plain agent
```

Failover is at the `run()` boundary — the fallback restarts from your neutral messages, so
no provider-specific state crosses over. Two things to know: a tool already run in the failed
attempt runs *again* in the fallback (replay, not resume), and a tool *raising* never
triggers failover. Pass `on_failover` (sync or async) to log or alert on each failover; to
wrap two agents you built yourself, use `FallbackAgent(primary, fallback, retry_on=...)`.

### Messages & multi-turn

One neutral message format drives the loop. Build turns with `Message.user()` /
`Message.assistant()`, and continue a conversation by passing the transcript back.

```python
history = [Message.user("My name is Sam.")]
r1 = await agent.run(history)
history = r1.contents + [Message.user("What's my name?")]
r2 = await agent.run(history)     # remembers "Sam"
```

### Caching

`setup_cache` makes the fixed prefix (system prompt + tools + `prefix_messages`) the cache
unit that every `run()` reuses; `run()` never caches on its own. The call is uniform across
providers — check `setup.cached`.

```python
setup = await agent.setup_cache(ttl_seconds=600)
print(setup.tokens, setup.cached, setup.cost_usd)
for q in questions:
    await agent.run([Message.user(q)])   # all reuse the cached prefix
```

- **Gemini** creates a named remote cache and bills storage for the full TTL up front
  (`setup.cost_usd`); `run()` raises `CacheExpiredError` once it expires. Minimum prefix
  4096 tokens. Only the CHEAP tier (Gemini 3.x) supports this: Gemini 4 (FLAGSHIP,
  WORKHORSE) caches implicitly only, so there `setup_cache` returns an uncached setup.
- **OpenAI** has no handle — it marks the prefix with a per-request breakpoint (no up-front
  cost; the 1.25× write lands on the first run). Minimum prefix 1024 tokens, and it needs a
  user turn to anchor on.
- Without `setup_cache`, both still apply **implicit** prefix caching — see
  `result.cache_rate`. `count_tokens(messages)` gives an exact count.

### Usage & cost

`AgentResult` sums per-step usage across the run; `cost_usd` already reflects cache hits
(cached reads bill at the cheaper rate).

```python
r = await agent.run([Message.user("hi")])
r.input_tokens, r.output_tokens, r.cached_tokens, r.cache_rate, r.cost_usd
print(r.format_trace())     # thoughts, tool calls/results, nudges, per step
```

The one-time cache **write + storage** cost is separate — it's on the `CacheSetup` from
`setup_cache` (`setup.cost_usd`), not on the per-run result. So a cached workload costs
`setup.cost_usd` once plus each run's `r.cost_usd`.

## Embeddings

`OpenAIEmbedder` turns text into vectors in one call. `model` is a neutral size —
`EmbeddingModel.LARGE` (`text-embedding-3-large`) or `EmbeddingModel.SMALL`
(`text-embedding-3-small`); `dimensions` truncates the vectors (`None` = model default,
3072 / 1536). The result carries the vectors plus token usage and cost.

```python
from llmka import OpenAIEmbedder, EmbeddingModel

embedder = OpenAIEmbedder(
    api_key="...",
    model=EmbeddingModel.SMALL,
    dimensions=None,            # or an int to shorten the vectors
    timeout_seconds=30.0,
)
r = await embedder.embed(["first text", "second text"])   # one request, input order
r.vectors        # list[list[float]], one per input
r.dimensions, r.count, r.prompt_tokens, r.cost_usd

vec = await embedder.embed_one("just one")                # -> list[float]
```

`EMBEDDING_DIMENSIONS` maps each model to its native vector size (`{LARGE: 3072, SMALL:
1536}`), and an embedder exposes `default_dimensions` and `output_dimensions` (the size it
will actually produce, given any `dimensions` override) — so you can size a vector store
without making a call.

## Examples

Each example (except `fallback.py`, which wires both providers) takes
`-p/--provider gemini|openai` (default `gemini`) and reads that provider's key from the
environment:

```bash
GEMINI_API_KEY=... python examples/tools.py
OPENAI_API_KEY=... python examples/tools.py -p openai
```

- `multi_turn.py` — multi-turn conversation, no tools.
- `tools.py` — a multi-tool ReAct agent with a validated terminator.
- `structured_output.py` — structured output from a Pydantic model.
- `tools_and_structured_output.py` — tools + structured output together.
- `explicit_caching.py` — cache a document prefix, answer questions that reuse it.
- `implicit_caching.py` — automatic prefix caching (no `setup_cache`).
- `fallback.py` — fail over to a second provider (needs `OPENAI_API_KEY`).
- `embeddings.py` — embed text and compare vectors by cosine similarity (needs
  `OPENAI_API_KEY`).
