"""Two-tool agent: look up an FX rate, then convert with a calculator.

Run:  GEMINI_API_KEY=... python examples/tools.py "Convert 100 USD to EUR"
      OPENAI_API_KEY=... python examples/tools.py -p openai "100 USD to EUR"
"""

import ast
import asyncio
import operator
from typing import Annotated

from _common import cli_provider
from llmka import (
    Message,
    Model,
    ReasoningEffort,
    Verdict,
    create_agent,
    terminator,
    tool,
)

# Stand-in FX table; a real tool would call an FX API over httpx.
_RATES = {
    ("USD", "EUR"): 0.92,
    ("EUR", "USD"): 1.09,
    ("USD", "GBP"): 0.79,
    ("GBP", "USD"): 1.27,
}

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp):
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError(f"unsupported expression: {ast.dump(node)}")


@tool
async def get_exchange_rate(
    base: Annotated[str, "ISO currency code to convert from, e.g. USD"],
    quote: Annotated[str, "ISO currency code to convert to, e.g. EUR"],
) -> str:
    """Return the exchange rate for 1 unit of base in quote currency."""
    rate = _RATES.get((base.upper(), quote.upper()))
    return str(rate) if rate is not None else f"No rate for {base}->{quote}"


@tool
async def calculate(
    expression: Annotated[str, "Arithmetic expression, e.g. '100 * 0.92'"],
) -> str:
    """Evaluate a basic arithmetic expression (+ - * / ** and unary minus)."""
    try:
        return str(_eval(ast.parse(expression, mode="eval").body))
    except Exception as exc:
        return f"Error: {exc}"


@terminator
async def final_answer(
    answer: Annotated[str, "The result incl. currency code, e.g. '92 EUR'"],
) -> Verdict:
    """Submit the final converted amount for validation."""
    if not any(code in answer for code in ("USD", "EUR", "GBP")):
        return Verdict(False, "Include the target currency code, e.g. '92 EUR'.")
    return Verdict(True)


SYSTEM_PROMPT = (
    "You convert currency. First call get_exchange_rate for the pair, then call "
    "calculate to multiply the amount by that rate, then call final_answer with the "
    "result. Use the tools; do not do the math yourself."
)


async def main() -> None:
    provider, api_key, args = cli_provider()
    query = args[0] if args else "Convert 100 USD to EUR"
    agent = create_agent(
        provider=provider,
        api_key=api_key,
        model=Model.WORKHORSE,
        tools=[get_exchange_rate, calculate],
        terminators=[final_answer],
        system_prompt=SYSTEM_PROMPT,
        prefix_messages=[],
        reasoning_effort=ReasoningEffort.LOW,
        max_steps=15,
        timeout_seconds=90.0,
    )
    result = await agent.run([Message.user(query)])
    print(result.format_trace())
    print(f"\ncost: ${result.cost_usd:.5f}  cache: {result.cache_rate:.0%}")


if __name__ == "__main__":
    asyncio.run(main())
