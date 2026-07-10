# llmka

A lightweight Python toolkit for building **LLM clients and agents** — without the weight of a framework.

## Philosophy

`llmka` is deliberately **framework-independent**. It does **not** depend on
[LangChain](https://github.com/langchain-ai/langchain),
[LangGraph](https://github.com/langchain-ai/langgraph),
or any comparable orchestration/agent framework.

The goal is a small, transparent, dependency-light core you can read end-to-end and
build on directly:

- **No hidden abstractions.** You own the control flow of your agents.
- **Minimal dependencies.** The core stays free of heavyweight third-party frameworks.
- **Bring your own provider.** Talk to any LLM API without adapting to a framework's worldview.

If a feature can only be built by pulling in LangChain, LangGraph, or a similar
framework, it does not belong in `llmka`.

Runtime dependencies are kept to two focused libraries:
[`httpx`](https://www.python-httpx.org/) for raw-HTTP provider calls and
[`pydantic`](https://docs.pydantic.dev/) for validating structured results. Providers
are talked to over raw HTTP, not through their SDKs — and neither dependency is an agent
framework.

## Requirements

- Python >= 3.14

## Installation

```bash
pip install llmka
```

## Usage

Define tools as typed async functions and run a provider ReAct loop:

```python
import asyncio
from typing import Annotated

from llmka import tool, Message, Model, GeminiAgent, ReasoningEffort

@tool
async def get_weather(city: Annotated[str, "City to look up"]) -> str:
    """Return the current weather for a city."""
    return f"It's sunny in {city}."

async def main():
    agent = GeminiAgent(
        api_key="...",
        model=Model.WORKHORSE,   # FLAGSHIP | WORKHORSE | CHEAP
        tools=[get_weather],
        terminators=[],
        system_prompt="You are a helpful assistant.",
        prefix_messages=[],   # fixed starting messages, if any
        reasoning_effort=ReasoningEffort.LOW,
        max_steps=15,
        timeout_seconds=90.0,
    )
    result = await agent.run([Message.user("Weather in Prague?")])
    print(result.format_trace())
    print(f"cost: ${result.cost_usd:.5f}  cache: {result.cache_rate:.0%}")

asyncio.run(main())
```

The `@tool` decorator turns the function's type hints and docstring into a JSON-schema
tool declaration; `AgentResult` aggregates per-step token usage, cost, and a readable
trace.

### Validated termination

Terminators are passed separately (`terminators=[...]`) and *validate* the model's
submission instead of blindly ending the loop. A `@terminator` returns a `Verdict`:
when accepted the loop stops and `AgentResult.terminator` is set to its name; when
rejected the `feedback` is shown to the model as the tool result and the loop continues,
so the model can correct and resubmit (bounded by `max_steps`).

```python
from llmka import terminator, Verdict

@terminator
async def final_answer(answer: Annotated[str, "The result, e.g. '92 EUR'"]) -> Verdict:
    """Submit the final answer for validation."""
    if not any(code in answer for code in ("USD", "EUR", "GBP")):
        return Verdict(False, "Include the target currency code, e.g. '92 EUR'.")
    return Verdict(True)
```

A terminator that never rejects is just `return Verdict(True)`.

### Structured output from a Pydantic model

`model_terminator(Model)` turns a Pydantic model into a validating terminator — this is
the idiomatic way to get typed, structured output. The model's fields (and their
`Field(description=...)`) become the tool schema the LLM fills; each submission is
checked with `Model.model_validate`, and a `ValidationError` is fed back as the
correction hint. `submit.parse(result)` returns the accepted, typed instance:

```python
from pydantic import BaseModel, Field, field_validator
from llmka import create_agent, model_terminator, Message, Model, Provider, ReasoningEffort

class Contact(BaseModel):
    name: str = Field(description="Person's full name")
    email: str = Field(description="Email address")
    company: str | None = Field(default=None, description="Company or organization")

    @field_validator("email")
    @classmethod
    def _valid_email(cls, v: str) -> str:
        if "@" not in v:
            raise ValueError("must be a valid address")
        return v

submit = model_terminator(Contact)              # ModelTerminator[Contact]
agent = create_agent(
    provider=Provider.GEMINI, api_key="...", model=Model.WORKHORSE,
    tools=[], terminators=[submit],
    system_prompt="Extract the contact and submit it.", prefix_messages=[],
    reasoning_effort=ReasoningEffort.LOW, max_steps=3, timeout_seconds=90.0,
)
result = await agent.run([Message.user("Jane, jane@acme.io")])
contact = submit.parse(result)                  # Contact | None, already validated
```

An agent with no tools and one such terminator *is* a structured-extraction call — no
separate machinery. See `examples/extract_contact.py`. (Field schemas are flat; a field
whose type is another model currently falls back to a string.)

### Model tiers and `create_agent`

`model` is a provider-neutral **capability tier** — `Model.FLAGSHIP` (smartest),
`Model.WORKHORSE` (balanced default), or `Model.CHEAP` (fastest/cheapest). Each provider
maps it to a concrete model id internally, so switching providers or models is a
one-token change. For Gemini: `FLAGSHIP` → `gemini-3.1-pro-preview`, `WORKHORSE` →
`gemini-3.5-flash`, `CHEAP` → `gemini-3.5-flash-lite`.

`create_agent` picks the provider (the tier alone doesn't identify it) so you don't
import a concrete agent class:

```python
from llmka import create_agent, Provider, Model, ReasoningEffort

agent = create_agent(
    provider=Provider.GEMINI,
    api_key="...",
    model=Model.WORKHORSE,
    tools=[get_weather],
    terminators=[],
    system_prompt="You are a helpful assistant.",
    prefix_messages=[],
    reasoning_effort=ReasoningEffort.LOW,
    max_steps=15,
    timeout_seconds=90.0,
)
```

### Caching

Caching is explicit — `run()` never writes a cache on its own. Call `setup_cache()` to
cache the agent's fixed prefix (system prompt + tools) once; every subsequent `run()`
references it, so the write cost amortizes across many calls:

```python
agent = create_agent(...)
setup = await agent.setup_cache(ttl_seconds=600)   # writes once; auto-expires at TTL
print(setup.tokens, setup.cached, setup.cost_usd)  # cost_usd = write + full-TTL storage
for q in queries:
    await agent.run([Message.user(q)])             # all reuse the cache
```

> **Billing:** Gemini charges cache *storage* for the **full TTL you set** (prorated to
> the minute), whether or not you read it — and **deleting early does not reduce it**.
> So there's no teardown step: the cache auto-expires at its TTL. Pick `ttl_seconds` to
> match how long you'll actually use the cache. `setup_cache` logs the estimated cost,
> and `CacheSetup` exposes it as `write_cost_usd`, `storage_cost_usd` (for the full TTL),
> and `cost_usd` (the sum).

- `setup_cache(ttl_seconds=...)` tries to create the cache; the create response carries
  the prefix token count, so a successful cache costs no extra call. If the prefix is
  below the minimum (4096 tokens for Gemini 3.x) the create is rejected, and it falls back
  to `count_tokens()` to report the count and runs uncached. Either way it returns a
  `CacheSetup(tokens, min_tokens, name, ...)` (`name is None` ⇒ not cached).
- `await agent.count_tokens(messages=None)` gives an exact count (Gemini's free
  `countTokens` endpoint) for the prefix plus any messages.
- `prefix_messages=[...]` on the constructor is a fixed message chain prepended to every
  run (e.g. a shared document or few-shot examples). It's part of the cached prefix —
  when a cache is active it rides in the cache (not re-sent each request); otherwise it's
  prepended inline. Large `prefix_messages` are often what push the prefix past the cache
  minimum (see `examples/document_qa.py`).
- `use_cache(name)` attaches an externally-created handle so **one cache can back many
  agents** (e.g. per-request agents with the same prefix).
- Without a cache, Gemini's implicit prefix caching still applies for free and shows up in
  `cache_rate`/cost.

## Adding a provider

The ReAct loop lives once in the `Agent` base class and works entirely in neutral
`Message`s (see `messages.py`). A new provider subclasses `Agent` and implements only
the parts that differ — endpoint/auth, and the two translation hooks: `_build_body`
(**serialize** neutral messages + config into the provider's request) and `_parse_step`
(**parse** a response back into a neutral assistant message). It never touches the loop,
tracing, or usage accounting. It also sets a `models` map (each `Model` tier → concrete
id) plus per-tier pricing and thinking budgets. `GeminiAgent` is the reference
implementation. To make it reachable from `create_agent`, add a `Provider` enum value and
one line to `_REGISTRY` in `factory.py`.

Because messages are neutral, each provider maps them to its own literals — e.g. Gemini
serializes an assistant turn to `role: "model"` with `functionCall` parts and tool
results to a `functionResponse` part in a user turn, whereas GPT would use
`role: "assistant"` with `tool_calls` and a separate `role: "tool"` message.

## Status

Early development — the public API is not yet stable.

## License

See repository for license details.
