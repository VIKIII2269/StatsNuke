"""Reference solutions for exercise A07."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class Transient(Exception):
    pass


class Permanent(Exception):
    pass


def backoff_delay(attempt: int, base: float, cap: float, jitter: float) -> float:
    return min(cap, base * 2 ** (attempt - 1)) + jitter


def call_with_retries(
    fn: Callable[[], Any],
    max_attempts: int,
    base: float,
    cap: float,
    sleep: Callable[[float], None],
    rand: Callable[[], float],
) -> Any:
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Transient:
            if attempt == max_attempts:
                raise
            sleep(backoff_delay(attempt, base, cap, rand() * base))
    raise AssertionError("unreachable")


class IdempotencyStore:
    def __init__(self) -> None:
        self.results: dict[str, Any] = {}

    def execute(self, key: str, fn: Callable[[], Any]) -> Any:
        if key not in self.results:
            self.results[key] = fn()
        return self.results[key]


class TokenBucket:
    def __init__(self, rate: float, capacity: float, clock: Callable[[], float]) -> None:
        self.rate, self.capacity, self.clock = rate, capacity, clock
        self.tokens, self.last = capacity, clock()

    def allow(self, cost: float = 1.0) -> bool:
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
        self.last = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False


def trace_cost(spans: list[dict[str, Any]], prices: dict[str, tuple[float, float]]) -> float:
    total = 0.0
    for s in spans:
        if s.get("kind") == "model":
            p_in, p_out = prices[s["model"]]
            total += (s["input_tokens"] * p_in + s["output_tokens"] * p_out) / 1e6
    return total
