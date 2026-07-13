"""OpenAI embedding client over the embeddings endpoint, using httpx directly.

A standalone client, not an ``Agent``: embeddings are a single POST that returns
vectors, with no loop, tools, or terminators. It mirrors ``OpenAIAgent``'s spec-table
style (neutral tier -> real id + pricing) and shares the agent's HTTP path.
"""

from dataclasses import dataclass

from .http import request_json
from .results import EmbeddingResult, Pricing
from .types import EmbeddingModel

_API_BASE = "https://api.openai.com/v1"


@dataclass(frozen=True)
class _EmbeddingSpec:
    """The id, default vector size, and pricing for one embedding model.

    Only ``pricing.input`` is used — embeddings bill input tokens only (no output, no
    cache). Rates are USD per 1M tokens; verify against the live pricing page.
    """

    id: str
    default_dimensions: int
    pricing: Pricing


_SPECS: dict[EmbeddingModel, _EmbeddingSpec] = {
    EmbeddingModel.LARGE: _EmbeddingSpec(
        "text-embedding-3-large", 3072, Pricing(0.13, 0.0, 0.0)
    ),
    EmbeddingModel.SMALL: _EmbeddingSpec(
        "text-embedding-3-small", 1536, Pricing(0.02, 0.0, 0.0)
    ),
}

# Each model's native (default) vector size — what ``embed`` returns when ``dimensions``
# is None. With the ``dimensions`` argument you can request fewer.
EMBEDDING_DIMENSIONS: dict[EmbeddingModel, int] = {
    model: spec.default_dimensions for model, spec in _SPECS.items()
}


class OpenAIEmbedder:
    """Turns text into vectors via OpenAI's embeddings endpoint.

    ``model`` is a neutral ``EmbeddingModel`` (LARGE/SMALL) mapped to a real id.
    ``dimensions`` truncates the vectors (OpenAI's Matryoshka shortening) — pass None
    for the model default (3072 large, 1536 small). Every argument is required.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: EmbeddingModel,
        dimensions: int | None,
        timeout_seconds: float,
    ) -> None:
        self.api_key = api_key
        self.model = model
        try:
            self._spec = _SPECS[model]
        except KeyError:
            raise ValueError(f"OpenAIEmbedder has no model for {model}") from None
        self.model_id = self._spec.id
        self.dimensions = dimensions
        self.timeout_seconds = timeout_seconds

    @property
    def default_dimensions(self) -> int:
        """The model's native vector size (what ``embed`` returns when unset)."""
        return self._spec.default_dimensions

    @property
    def output_dimensions(self) -> int:
        """Vector size this instance produces: configured ``dimensions`` or default."""
        return self.dimensions or self._spec.default_dimensions

    def _apply_auth(self, request_kwargs: dict) -> None:
        request_kwargs.setdefault("headers", {})["Authorization"] = (
            f"Bearer {self.api_key}"
        )

    def _build_body(self, texts: list[str]) -> dict:
        body: dict = {
            "model": self.model_id,
            "input": texts,
            "encoding_format": "float",
        }
        if self.dimensions is not None:
            body["dimensions"] = self.dimensions
        return body

    async def embed(self, texts: list[str]) -> EmbeddingResult:
        """Embed a batch of texts in one request; vectors come back in input order."""
        if not texts:
            raise ValueError("embed() needs at least one text")
        data = await self._post(self._build_body(texts))
        # The API returns each vector with its input index; order by it to be safe.
        items = sorted(data["data"], key=lambda d: d["index"])
        vectors = [item["embedding"] for item in items]
        prompt_tokens = data.get("usage", {}).get("prompt_tokens", 0)
        return EmbeddingResult(
            vectors=vectors,
            model=self.model_id,
            dimensions=len(vectors[0]),
            prompt_tokens=prompt_tokens,
            cost_usd=self._spec.pricing.usage_cost(prompt_tokens, 0, 0),
        )

    async def embed_one(self, text: str) -> list[float]:
        """Embed a single text and return just its vector."""
        return (await self.embed([text])).vectors[0]

    async def _post(self, body: dict) -> dict:
        """The single network seam (tests override this to script responses)."""
        resp = await request_json(
            "POST",
            f"{_API_BASE}/embeddings",
            apply_auth=self._apply_auth,
            timeout_seconds=self.timeout_seconds,
            json=body,
        )
        return resp.json()
