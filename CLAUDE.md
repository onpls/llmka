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
  - `gemini.py` — raw-HTTP Gemini ReAct loop (`run`) with explicit-cache helpers
    (`create_cache`/`delete_cache`), tool nudging, and per-step token/cost accounting.
- `tests/` — test suite

## Conventions

- Match the style of surrounding code.
- Keep abstractions thin and readable; avoid hidden control flow.
- Add or update tests in `tests/` alongside changes.
