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

Keep `dependencies` in `pyproject.toml` minimal. The only runtime dependency is
`httpx` — a low-level async HTTP client, deliberately used instead of any provider
SDK or agent framework. Providers are talked to over raw HTTP. Any additional runtime
dependency should be justified and, ideally, discussed before being added.

## Layout

- `src/llmka/` — package source
  - `types.py` — provider-agnostic types: `Tool`/`tool()` (typed-async-function →
    JSON-schema tool declaration), `ReasoningEffort`, `StepUsage`, `ToolCall`,
    `TraceEvent`, `AgentResult` (usage/cost aggregation + `format_trace`).
  - `base.py` — `Agent` ABC. Holds the shared ReAct loop (tool dispatch, nudging,
    tracing, terminator handling, usage accounting) and defines the abstract hooks a
    provider must implement.
  - `gemini.py` — `GeminiAgent(Agent)`: the reference provider, implementing the hooks
    over the Generative Language REST API plus explicit-cache helpers
    (`create_cache`/`delete_cache`).
- `tests/` — test suite

## Adding a provider

Subclass `Agent` (see `base.py`) and implement the abstract hooks: `_endpoint`,
`_apply_auth`, `_build_body`, `_parse_step`, `_parse_usage`, `_format_tool_results`,
`_nudge_message` (plus optional `_resolve_thinking_budget` and the `_*_owned_cache`
hooks). Do **not** reimplement the ReAct loop — it stays in the base class so every
provider shares one code path. `GeminiAgent` is the pattern to follow.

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
