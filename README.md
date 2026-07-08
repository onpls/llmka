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

## Requirements

- Python >= 3.14

## Installation

```bash
pip install llmka
```

## Status

Early development — the public API is not yet stable.

## License

See repository for license details.
