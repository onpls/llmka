"""Embed text with OpenAI and compare vectors by cosine similarity.

`OpenAIEmbedder` turns a batch of texts into vectors in one call, and reports token
usage and cost on the `EmbeddingResult`. This embeds a few sentences with the SMALL
model and prints the similarity of the two related ones vs. the odd one out.

Run:  OPENAI_API_KEY=... python examples/embeddings.py
"""

import asyncio
import math
import os

from llmka import EmbeddingModel, OpenAIEmbedder

SENTENCES = [
    "The cat sat on the mat.",
    "A kitten rested on the rug.",
    "Quarterly revenue exceeded forecasts.",
]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


async def main() -> None:
    try:
        api_key = os.environ["OPENAI_API_KEY"]
    except KeyError:
        raise SystemExit("set OPENAI_API_KEY to run this example") from None

    embedder = OpenAIEmbedder(
        api_key=api_key,
        model=EmbeddingModel.SMALL,
        dimensions=None,  # model default (1536); pass an int to truncate
        timeout_seconds=30.0,
    )

    result = await embedder.embed(SENTENCES)
    print(f"model: {result.model}")
    print(f"{result.count} vectors of {result.dimensions} dims")
    print(f"tokens: {result.prompt_tokens}  cost: ${result.cost_usd:.6f}\n")

    cat, kitten, revenue = result.vectors
    print(f"cat vs. kitten  (related): {cosine(cat, kitten):.3f}")
    print(f"cat vs. revenue (unrelated): {cosine(cat, revenue):.3f}")


if __name__ == "__main__":
    asyncio.run(main())
