"""OpenAIEmbedder: model tiers, request shape, parsing, and cost."""

import pytest

from llmka import EMBEDDING_DIMENSIONS, EmbeddingModel
from tests._support import emb_response, make_embedder


def test_tiers_resolve_to_openai_ids():
    large = make_embedder(model=EmbeddingModel.LARGE)
    small = make_embedder(model=EmbeddingModel.SMALL)
    assert large.model_id == "text-embedding-3-large"
    assert small.model_id == "text-embedding-3-small"


def test_unknown_defaults_pricing_and_spec_per_tier():
    large = make_embedder(model=EmbeddingModel.LARGE)
    small = make_embedder(model=EmbeddingModel.SMALL)
    assert large._spec.default_dimensions == 3072
    assert small._spec.default_dimensions == 1536
    assert large._spec.pricing.input == 0.13
    assert small._spec.pricing.input == 0.02


def test_dimensions_mapping_is_public():
    assert EMBEDDING_DIMENSIONS == {
        EmbeddingModel.LARGE: 3072,
        EmbeddingModel.SMALL: 1536,
    }


def test_default_and_output_dimensions():
    large = make_embedder(model=EmbeddingModel.LARGE)
    assert large.default_dimensions == 3072
    assert large.output_dimensions == 3072  # no override -> default

    truncated = make_embedder(model=EmbeddingModel.SMALL, dimensions=256)
    assert truncated.default_dimensions == 1536  # the model's native size
    assert truncated.output_dimensions == 256  # what this instance produces


async def test_request_body_shape_without_dimensions():
    agent = make_embedder(responses=[emb_response([0.1, 0.2])])
    await agent.embed(["hello"])
    body = agent.sent_bodies[0]
    assert body["model"] == "text-embedding-3-small"
    assert body["input"] == ["hello"]
    assert body["encoding_format"] == "float"
    assert "dimensions" not in body  # omitted when None -> model default


async def test_request_body_includes_dimensions_when_set():
    agent = make_embedder(dimensions=256, responses=[emb_response([0.0] * 256)])
    await agent.embed(["hello"])
    assert agent.sent_bodies[0]["dimensions"] == 256


async def test_vectors_returned_in_input_order():
    # Response deliberately out of index order; embed() must sort by index.
    scrambled = {
        "data": [
            {"index": 1, "embedding": [1.0, 1.0]},
            {"index": 0, "embedding": [0.0, 0.0]},
        ],
        "usage": {"prompt_tokens": 4},
    }
    agent = make_embedder(responses=[scrambled])
    r = await agent.embed(["first", "second"])
    assert r.vectors == [[0.0, 0.0], [1.0, 1.0]]
    assert r.count == 2
    assert r.dimensions == 2


async def test_cost_is_input_tokens_times_rate():
    agent = make_embedder(
        model=EmbeddingModel.SMALL,
        responses=[emb_response([0.1], prompt_tokens=1000)],
    )
    r = await agent.embed(["hello"])
    assert r.prompt_tokens == 1000
    assert r.cost_usd == pytest.approx(1000 * 0.02 / 1_000_000)  # $0.00002
    assert r.model == "text-embedding-3-small"


async def test_embed_one_returns_a_single_vector():
    agent = make_embedder(responses=[emb_response([0.5, 0.6, 0.7])])
    vec = await agent.embed_one("hi")
    assert vec == [0.5, 0.6, 0.7]


async def test_empty_input_raises():
    agent = make_embedder(responses=[])
    with pytest.raises(ValueError, match="at least one text"):
        await agent.embed([])
