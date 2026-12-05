"""Exercise A07: retries with backoff and jitter, idempotency, a token bucket, and trace costs.

Run: uv run python docs/learn/tracks/agents/exercises/ex07_reliability_engineering.py

Time is injected (sleep / clock functions), so the checks run instantly and deterministically.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from _check import close, run, task


class Transient(Exception):
    """A retryable failure (timeout, 429, 5xx)."""


class Permanent(Exception):
    """A failure that retrying won't fix (400, 404)."""


# ------------------------------------------------------------------ your tasks
def backoff_delay(attempt: int, base: float, cap: float, jitter: float) -> float:
    """Wait before retry `attempt` (1, 2, …): min(cap, base·2^(attempt−1)) + jitter."""
    raise NotImplementedError


def call_with_retries(
    fn: Callable[[], Any],
    max_attempts: int,
    base: float,
    cap: float,
    sleep: Callable[[float], None],
    rand: Callable[[], float],
) -> Any:
    """Call fn; on Transient, sleep backoff_delay(attempt, base, cap, rand()·base) and try again,
    up to max_attempts calls in total, then re-raise the last Transient. Permanent errors
    propagate immediately without retrying."""
    raise NotImplementedError


class IdempotencyStore:
    """Runs each logical operation at most once per key; repeats return the stored result."""

    def __init__(self) -> None:
        self.results: dict[str, Any] = {}

    def execute(self, key: str, fn: Callable[[], Any]) -> Any:
        raise NotImplementedError


class TokenBucket:
    """Capacity `capacity` tokens, refilled at `rate` tokens per second (continuously, from the
    injected clock); allow(cost) takes cost tokens and returns True if enough are available."""

    def __init__(self, rate: float, capacity: float, clock: Callable[[], float]) -> None:
        raise NotImplementedError

    def allow(self, cost: float = 1.0) -> bool:
        raise NotImplementedError


def trace_cost(spans: list[dict[str, Any]], prices: dict[str, tuple[float, float]]) -> float:
    """Sum over spans of kind "model": (input_tokens·price_in + output_tokens·price_out) / 1e6,
    with prices[span["model"]] = (price_in, price_out) per million tokens. Ignore other spans."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
@task("backoff delays")
def _() -> None:
    assert [backoff_delay(n, 1, 30, 0) for n in (1, 2, 3, 6)] == [1, 2, 4, 30]
    close(backoff_delay(3, 0.5, 30, 0.2), 2.2)


@task("retries: transient, permanent, giving up")
def _() -> None:
    slept: list[float] = []
    attempts = {"n": 0}

    def flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise Transient("503")
        return "ok"

    assert call_with_retries(flaky, 5, 1, 30, slept.append, lambda: 0.0) == "ok"
    assert slept == [1, 2]

    def bad() -> str:
        attempts["n"] += 1
        raise Permanent("400")

    attempts["n"] = 0
    try:
        call_with_retries(bad, 5, 1, 30, slept.append, lambda: 0.0)
    except Permanent:
        assert attempts["n"] == 1
    else:
        raise AssertionError("Permanent should propagate")

    def down() -> str:
        attempts["n"] += 1
        raise Transient("timeout")

    attempts["n"] = 0
    slept.clear()
    try:
        call_with_retries(down, 4, 1, 30, slept.append, lambda: 0.5)
    except Transient:
        assert attempts["n"] == 4
        assert slept == [1.5, 2.5, 4.5]
    else:
        raise AssertionError("should give up")


@task("idempotency")
def _() -> None:
    store, sent = IdempotencyStore(), []

    def send() -> str:
        sent.append("email")
        return "msg-1"

    assert store.execute("order-42-confirm", send) == "msg-1"
    assert store.execute("order-42-confirm", send) == "msg-1"
    assert sent == ["email"]


@task("token bucket")
def _() -> None:
    now = {"t": 0.0}
    b = TokenBucket(rate=2.0, capacity=3.0, clock=lambda: now["t"])
    assert [b.allow() for _ in range(4)] == [True, True, True, False]
    now["t"] = 1.0  # two tokens refilled
    assert [b.allow() for _ in range(3)] == [True, True, False]
    now["t"] = 100.0  # refills cap at capacity
    assert [b.allow() for _ in range(4)] == [True, True, True, False]


@task("trace cost")
def _() -> None:
    spans = [
        {"kind": "model", "model": "big", "input_tokens": 20_000, "output_tokens": 1_000},
        {"kind": "tool", "name": "search"},
        {"kind": "model", "model": "small", "input_tokens": 10_000, "output_tokens": 2_000},
    ]
    close(trace_cost(spans, {"big": (3, 15), "small": (1, 5)}), 0.06 + 0.015 + 0.01 + 0.01)


run(globals())
