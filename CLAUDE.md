# CLAUDE.md

Guidance for Claude Code (and other assistants) working in this repository.

## What this is

`llmka` is a lightweight Python package for building **LLM clients and agents**.
It targets Python >= 3.14.

## Core principle: framework independence

**`llmka` must remain independent of LLM orchestration/agent frameworks.**

Do **not** add dependencies on, or write code that imports from:

- `langchain` (and any `langchain-*` package)
- `langgraph`
- Comparable agent/orchestration frameworks (e.g. LlamaIndex, Haystack, CrewAI, AutoGen, Semantic Kernel)

The value of this package is a small, transparent, dependency-light core. Prefer the
Python standard library and direct provider HTTP calls over pulling in a framework.
If a task seems to require one of the above frameworks, stop and flag it rather than
adding the dependency.

Keep `dependencies` in `pyproject.toml` minimal. There are two runtime dependencies:
`httpx` (a low-level async HTTP client — providers are talked to over raw HTTP, not via
their SDKs) and `pydantic` (for validating structured submissions). Neither is an agent
framework, so both are consistent with the principle above. Any additional runtime
dependency should be justified and, ideally, discussed before being added.

## Layout

- `src/llmka/` — package source
  - `types.py` — the provider-neutral enums: `Model` (capability tier: FLAGSHIP /
    WORKHORSE / CHEAP) and `ReasoningEffort`.
  - `tools.py` — `Tool`/`tool()` (typed-async-function → JSON-schema declaration),
    `Terminator`/`terminator()` + `Verdict` (validating terminators — accepted ends the
    loop, rejected feeds the feedback back as a hint), and the shared schema builder
    (`_annotation_to_schema`, `_declaration_and_invoker`).
  - `results.py` — run outputs and accounting: `Pricing` (rates + `usage_cost` /
    `cache_setup_cost`), `StepUsage`, `ToolCall`, `TraceEvent`, `AgentResult`
    (usage/cost aggregation + `answer_text` + `format_trace`), `CacheSetup`,
    `CacheExpiredError`.
  - `base.py` — `Agent` ABC. Holds the shared ReAct loop, which works entirely in
    neutral `Message`s (tool dispatch, nudging, tracing, terminator validation, usage
    accounting), and defines the abstract hooks a provider must implement. `run()` takes
    only the messages and does no cache I/O; a constructor `prefix_messages` (fixed
    starting messages) is prepended to every run, or baked into the cache prefix when one
    is set up. Caching is explicit: `setup_cache(ttl_seconds=)` / `use_cache(name)`, and `run()`
    raises `CacheExpiredError` past the TTL. The cache auto-expires at its TTL and storage
    bills the full TTL (deleting early doesn't save), so there's no teardown step.
  - `gemini.py` — `GeminiAgent(Agent)`: the reference provider, implementing the hooks
    over the Generative Language REST API plus explicit-cache helpers
    (`create_cache`/`delete_cache`).
  - `factory.py` — `Provider` enum + `create_agent(provider=, model=, ...)` picks the
    provider subclass via a small registry (the neutral `model` tier no longer identifies
    the provider, so it's passed explicitly).
  - `structured.py` — `model_terminator(Model)`: build a validating terminator straight
    from a Pydantic model (fields → schema, `model_validate` → `Verdict`), with
    `.parse(result)` returning the typed instance.
  - `messages.py` — the neutral message IR: `Message` (with `Message.user()` /
    `Message.assistant()`), `Text`, `ToolResult`. The loop's currency; each provider
    serializes/parses it to its own wire format.
- `examples/` — feature-named runnable examples (`multi_turn.py`, `tools.py`,
  `structured_output.py`, `tools_and_structured_output.py`, `explicit_caching.py`,
  `implicit_caching.py`)
- `tests/` — test suite

## Adding a provider

Subclass `Agent` (see `base.py`), set the `models` map (each `Model` tier → concrete API
id) plus per-tier pricing/thinking budgets, and implement the abstract hooks:
`_endpoint`, `_apply_auth`, `_build_body` (serialize neutral `Message`s + config →
provider request), `_parse_step` (parse a response → neutral assistant `Message` +
thoughts), and `_parse_usage` (plus optional `_resolve_thinking_budget` and the
`_*_owned_cache` hooks). The loop builds nudge/tool-result turns as neutral messages
itself, so there are no `_format_tool_results`/`_nudge_message` hooks. Do **not**
reimplement the ReAct loop — it stays in the base class so every provider shares one code
path. Then add a `Provider` value and one `_REGISTRY` line in `factory.py`. `GeminiAgent`
is the pattern to follow.

## Conventions

- Match the style of surrounding code.
- Keep abstractions thin and readable; avoid hidden control flow.
- Add or update tests in `tests/` alongside changes.
- Comments explain *why*, not *what*; prefer docstrings. No section-divider comments.

## Linting

Ruff (dev group) is the linter and formatter. Run before committing:

```bash
poetry run ruff check .      # lint (add --fix to auto-fix)
poetry run ruff format .     # format
```

Config lives in `[tool.ruff]` in `pyproject.toml`; the target Python version is
inferred from `requires-python`.
