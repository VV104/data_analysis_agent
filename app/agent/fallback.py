"""Fallback mechanisms for agent reliability."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable
from functools import wraps
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class FallbackChain:
    """
    Multi-level fallback strategy for agent operations.

    Levels:
      1. Retry with exponential backoff (transient errors)
      2. Downgrade to fallback LLM (rate limits / capability issues)
      3. Return cached result (if available)
      4. Return graceful degraded response (last resort)
    """

    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0,
        backoff_factor: float = 2.0,
    ) -> None:
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.backoff_factor = backoff_factor
        self._cache: dict[str, tuple[Any, float]] = {}
        self._cache_ttl = 3600.0

    def _cache_key(self, query: str) -> str:
        return hashlib.sha256(query.encode()).hexdigest()

    def get_cached(self, query: str) -> Any | None:
        key = self._cache_key(query)
        if key in self._cache:
            result, ts = self._cache[key]
            if time.time() - ts < self._cache_ttl:
                logger.info("Cache HIT for query: %.50s...", query)
                return result
            del self._cache[key]
        return None

    def set_cached(self, query: str, result: Any) -> None:
        self._cache[self._cache_key(query)] = (result, time.time())

    async def execute_with_fallback(
        self,
        primary_fn: Callable[[], Awaitable[T]],
        fallback_fn: Callable[[], Awaitable[T]] | None = None,
        cache_key: str | None = None,
        degraded_response: T | None = None,
    ) -> tuple[T, bool, str | None]:
        """
        Execute function with full fallback chain.

        Returns:
            (result, fallback_triggered, fallback_reason)
        """
        # Check cache first
        if cache_key:
            cached = self.get_cached(cache_key)
            if cached is not None:
                return cached, True, "cache_hit"

        last_error: Exception | None = None

        # Level 1: Retry primary with exponential backoff
        for attempt in range(self.max_retries):
            try:
                result = await primary_fn()
                if cache_key:
                    self.set_cached(cache_key, result)
                return result, False, None
            except Exception as e:
                last_error = e
                delay = self.base_delay * (self.backoff_factor ** attempt)
                logger.warning(
                    "Primary attempt %d/%d failed: %s. Retrying in %.1fs...",
                    attempt + 1, self.max_retries, e, delay,
                )
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(delay)

        logger.error("All primary attempts failed. Error: %s", last_error)

        # Level 2: Try fallback LLM/function
        if fallback_fn is not None:
            try:
                logger.info("Attempting fallback function...")
                result = await fallback_fn()
                if cache_key:
                    self.set_cached(cache_key, result)
                return result, True, f"primary_failed: {last_error}"
            except Exception as e:
                logger.error("Fallback function also failed: %s", e)
                last_error = e

        # Level 3: Return degraded response
        if degraded_response is not None:
            logger.warning("Returning degraded response.")
            return degraded_response, True, f"degraded_response: {last_error}"

        # Level 4: Raise
        raise RuntimeError(f"All fallback levels exhausted. Last error: {last_error}") from last_error


def with_timeout(seconds: float):
    """Decorator to add timeout to async functions."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return await asyncio.wait_for(func(*args, **kwargs), timeout=seconds)
            except asyncio.TimeoutError:
                raise TimeoutError(f"Operation timed out after {seconds}s")
        return wrapper
    return decorator


def retry_sync(
    max_retries: int = 3,
    base_delay: float = 0.5,
    exceptions: tuple[type[Exception], ...] = (Exception,),
) -> Callable:
    """Synchronous retry decorator with exponential backoff."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            delay = base_delay
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    if attempt == max_retries - 1:
                        raise
                    logger.warning("Attempt %d/%d failed: %s. Retrying...", attempt + 1, max_retries, e)
                    time.sleep(delay)
                    delay *= 2
        return wrapper
    return decorator


class CircuitBreaker:
    """
    Circuit breaker pattern to prevent cascading failures.

    States:
      - CLOSED: Normal operation
      - OPEN: Failing, reject calls immediately
      - HALF_OPEN: Testing if service recovered
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        expected_exception: type[Exception] = Exception,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception
        self._failure_count = 0
        self._last_failure_time: float | None = None
        self._state = "CLOSED"

    @property
    def state(self) -> str:
        if self._state == "OPEN":
            if self._last_failure_time and time.time() - self._last_failure_time > self.recovery_timeout:
                self._state = "HALF_OPEN"
                logger.info("Circuit breaker: OPEN -> HALF_OPEN")
        return self._state

    def call(self, func: Callable, *args: Any, **kwargs: Any) -> Any:
        if self.state == "OPEN":
            raise RuntimeError("Circuit breaker is OPEN. Service unavailable.")

        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except self.expected_exception as e:
            self._on_failure()
            raise

    def _on_success(self) -> None:
        self._failure_count = 0
        self._state = "CLOSED"

    def _on_failure(self) -> None:
        self._failure_count += 1
        self._last_failure_time = time.time()
        if self._failure_count >= self.failure_threshold:
            self._state = "OPEN"
            logger.warning(
                "Circuit breaker OPENED after %d failures. Will retry in %.0fs.",
                self._failure_count, self.recovery_timeout,
            )
