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
Python standard library and direct provider SDKs/HTTP calls over pulling in a framework.
If a task seems to require one of the above frameworks, stop and flag it rather than
adding the dependency.

Keep `dependencies` in `pyproject.toml` minimal. Any new runtime dependency should be
justified and, ideally, discussed before being added.

## Layout

- `src/llmka/` — package source
- `tests/` — test suite

## Conventions

- Match the style of surrounding code.
- Keep abstractions thin and readable; avoid hidden control flow.
- Add or update tests in `tests/` alongside changes.
