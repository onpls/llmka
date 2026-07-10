"""Pricing owns the cost arithmetic (usage and full-TTL cache storage)."""

import pytest

from llmka import Pricing


def test_usage_cost():
    p = Pricing(input=1.5, cached_input=0.15, output=3.5)
    # uncached=800 → (800*1.5 + 200*0.15 + 100*3.5) / 1e6
    assert p.usage_cost(1000, 200, 100) == pytest.approx(0.00158)


def test_usage_cost_bills_cache_writes_at_the_write_rate():
    p = Pricing(input=2.5, cached_input=0.25, output=15.0, cache_write=3.125)
    # 1000 input = 200 cached + 300 written + 500 plain; writes bill at 3.125, not 2.5.
    # (500*2.5 + 200*0.25 + 300*3.125 + 100*15.0) / 1e6
    assert p.usage_cost(1000, 200, 100, 300) == pytest.approx(0.0037375)


def test_cache_setup_cost_bills_full_ttl():
    p = Pricing(input=1.0, cached_input=0.1, output=2.0, cache_storage_per_hour=1.0)
    write, storage = p.cache_setup_cost(10_000, 3600)
    assert write == 0.0
    assert storage == pytest.approx(0.01)  # 10k tokens * 1h
    _, storage_2h = p.cache_setup_cost(10_000, 7200)
    assert storage_2h == pytest.approx(0.02)  # doubling the TTL doubles the cost


def test_cache_write_fee_when_present():
    p = Pricing(input=1.0, cached_input=0.1, output=2.0, cache_write=1.0)
    write, storage = p.cache_setup_cost(1_000_000, 3600)
    assert write == pytest.approx(1.0)
    assert storage == 0.0
