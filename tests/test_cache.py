"""setup_cache: success, too-small fallback, and expiry enforcement in run()."""

import time

import httpx
import pytest

from llmka import CacheExpiredError, Message, Model
from tests._support import make_agent


async def test_setup_cache_success_reports_tokens_and_cost():
    agent = make_agent(model=Model.CHEAP)  # Gemini 3.x tier: explicit caches allowed

    async def fake_create(system_prompt, tool_declarations, prefix_messages, ttl):
        return "caches/abc", 5000

    agent._create_owned_cache = fake_create
    setup = await agent.setup_cache(ttl_seconds=3600)
    assert setup.cached is True
    assert setup.name == "caches/abc"
    assert setup.tokens == 5000
    # CHEAP storage is $1.00 / 1M tokens / hour → 5000 tokens for 1h.
    assert setup.cost_usd == pytest.approx(0.005)
    assert agent._cache_name == "caches/abc"


async def test_setup_cache_too_small_runs_uncached():
    agent = make_agent(model=Model.CHEAP)
    req = httpx.Request("POST", "https://example.test")
    resp = httpx.Response(400, request=req, text="content too small")

    async def fake_create(*args, **kwargs):
        raise httpx.HTTPStatusError("too small", request=req, response=resp)

    async def fake_count(messages=None):
        return 12

    agent._create_owned_cache = fake_create
    agent.count_tokens = fake_count
    setup = await agent.setup_cache(ttl_seconds=600)
    assert setup.cached is False
    assert setup.tokens == 12
    assert agent._cache_name is None


async def test_setup_cache_on_implicit_only_tier_skips_create():
    agent = make_agent(model=Model.WORKHORSE)  # Gemini 4: no cachedContents

    async def fail_create(*args, **kwargs):
        raise AssertionError("must not create an explicit cache on Gemini 4")

    async def fake_count(messages=None):
        return 5000

    agent._create_owned_cache = fail_create
    agent.count_tokens = fake_count
    setup = await agent.setup_cache(ttl_seconds=600)
    assert setup.cached is False
    assert setup.tokens == 5000
    assert agent._cache_name is None


async def test_create_cache_rejects_implicit_only_tier():
    with pytest.raises(ValueError, match="implicit caching"):
        await make_agent(model=Model.FLAGSHIP).create_cache(system_prompt="x")


async def test_run_raises_when_cache_expired():
    agent = make_agent(responses=[])
    agent._cache_name = "caches/abc"
    agent._cache_expiry = time.monotonic() - 1  # already past its TTL
    with pytest.raises(CacheExpiredError):
        await agent.run([Message.user("hi")])
