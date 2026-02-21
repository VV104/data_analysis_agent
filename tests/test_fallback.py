"""Tests for fallback mechanisms."""

from __future__ import annotations

import asyncio

import pytest

from app.agent.fallback import CircuitBreaker, FallbackChain


@pytest.mark.asyncio
async def test_fallback_chain_success() -> None:
    """Primary function succeeds; no fallback triggered."""
    chain = FallbackChain(max_retries=3, base_delay=0.01)
    call_count = 0

    async def primary():
        nonlocal call_count
        call_count += 1
        return "success"

    result, fallback_triggered, reason = await chain.execute_with_fallback(primary)
    assert result == "success"
    assert not fallback_triggered
    assert reason is None
    assert call_count == 1


@pytest.mark.asyncio
async def test_fallback_chain_retries_then_succeeds() -> None:
    """Primary fails twice, succeeds on 3rd attempt."""
    chain = FallbackChain(max_retries=3, base_delay=0.01)
    attempt = 0

    async def primary():
        nonlocal attempt
        attempt += 1
        if attempt < 3:
            raise ValueError(f"Attempt {attempt} failed")
        return "recovered"

    result, fallback_triggered, reason = await chain.execute_with_fallback(primary)
    assert result == "recovered"
    assert not fallback_triggered
    assert attempt == 3


@pytest.mark.asyncio
async def test_fallback_chain_uses_fallback_fn() -> None:
    """All primary retries fail; fallback function is used."""
    chain = FallbackChain(max_retries=2, base_delay=0.01)
    fallback_called = False

    async def primary():
        raise RuntimeError("Always fails")

    async def fallback_fn():
        nonlocal fallback_called
        fallback_called = True
        return "fallback_result"

    result, fallback_triggered, reason = await chain.execute_with_fallback(
        primary, fallback_fn=fallback_fn
    )
    assert result == "fallback_result"
    assert fallback_triggered
    assert "primary_failed" in reason
    assert fallback_called


@pytest.mark.asyncio
async def test_fallback_chain_degraded_response() -> None:
    """Both primary and fallback fail; degraded response returned."""
    chain = FallbackChain(max_retries=1, base_delay=0.01)

    async def primary():
        raise RuntimeError("Primary failed")

    async def fallback_fn():
        raise RuntimeError("Fallback also failed")

    degraded = {"answer": "Unable to process at this time"}
    result, fallback_triggered, reason = await chain.execute_with_fallback(
        primary,
        fallback_fn=fallback_fn,
        degraded_response=degraded,
    )
    assert result == degraded
    assert fallback_triggered
    assert "degraded_response" in reason


@pytest.mark.asyncio
async def test_fallback_chain_cache_hit() -> None:
    """Second call with same cache key returns cached result."""
    chain = FallbackChain(max_retries=1, base_delay=0.01)
    call_count = 0

    async def primary():
        nonlocal call_count
        call_count += 1
        return "original_result"

    cache_key = "test-cache-key"

    # First call — populates cache
    result1, fb1, _ = await chain.execute_with_fallback(primary, cache_key=cache_key)
    assert result1 == "original_result"
    assert not fb1

    # Second call — should hit cache
    result2, fb2, reason2 = await chain.execute_with_fallback(primary, cache_key=cache_key)
    assert result2 == "original_result"
    assert fb2  # cache = fallback_triggered=True
    assert reason2 == "cache_hit"
    assert call_count == 1  # primary not called again


@pytest.mark.asyncio
async def test_fallback_chain_exhausted_raises() -> None:
    """All levels exhausted with no degraded response raises RuntimeError."""
    chain = FallbackChain(max_retries=1, base_delay=0.01)

    async def primary():
        raise RuntimeError("Nope")

    with pytest.raises(RuntimeError, match="All fallback levels exhausted"):
        await chain.execute_with_fallback(primary)


def test_circuit_breaker_closed_to_open() -> None:
    """Circuit breaker opens after threshold failures."""
    cb = CircuitBreaker(failure_threshold=3, recovery_timeout=60.0)

    def failing_fn():
        raise ValueError("fail")

    for _ in range(3):
        with pytest.raises(ValueError):
            cb.call(failing_fn)

    assert cb.state == "OPEN"

    with pytest.raises(RuntimeError, match="Circuit breaker is OPEN"):
        cb.call(failing_fn)


def test_circuit_breaker_success_resets() -> None:
    """Successful call resets failure count."""
    cb = CircuitBreaker(failure_threshold=5, recovery_timeout=60.0)

    def failing_fn():
        raise ValueError("fail")

    def success_fn():
        return "ok"

    # Fail twice
    for _ in range(2):
        with pytest.raises(ValueError):
            cb.call(failing_fn)

    assert cb.state == "CLOSED"
    assert cb._failure_count == 2

    # Success resets
    result = cb.call(success_fn)
    assert result == "ok"
    assert cb._failure_count == 0
