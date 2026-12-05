"""Exercise A02: token budgets, clearing stale tool results, compaction, and caching costs.

Run: uv run python docs/learn/tracks/agents/exercises/ex02_context.py

Messages are plain dicts {"role": "system" | "user" | "assistant" | "tool", "content": str}.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from _check import close, run, task

Msg = dict[str, str]


# ------------------------------------------------------------------ your tasks
def approx_tokens(text: str) -> int:
    """A rule of thumb: ceil(len(text) / 4)."""
    raise NotImplementedError


def context_tokens(messages: list[Msg]) -> int:
    raise NotImplementedError


def clear_stale_tool_results(messages: list[Msg], keep_last: int) -> list[Msg]:
    """Return a copy where every "tool" message except the last `keep_last` tool messages has its
    content replaced by "[cleared: N tokens]" (N = approx_tokens of the old content)."""
    raise NotImplementedError


def compact(
    messages: list[Msg], budget: int, keep_last: int, summarise: Callable[[list[Msg]], str]
) -> list[Msg]:
    """If context_tokens(messages) <= budget return messages unchanged. Otherwise return
    [the system message (messages[0]), {"role": "user", "content": "Summary so far: " + summary},
    *the last keep_last messages], where summary = summarise(the messages in between)."""
    raise NotImplementedError


def cache_cost_ratio(calls: int, write_mult: float = 1.25, read_mult: float = 0.1) -> float:
    """Cost of a cached prefix over `calls` calls (first call writes, the rest read), as a fraction
    of paying the base price on every call."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
def _history(n_steps: int) -> list[Msg]:
    out: list[Msg] = [{"role": "system", "content": "You are a careful agent." * 4}]
    out.append({"role": "user", "content": "Fix the failing test."})
    for i in range(n_steps):
        out.append({"role": "assistant", "content": f"step {i}: reading file_{i}.py"})
        out.append({"role": "tool", "content": "x" * 4000})
    return out


@task("token counting")
def _() -> None:
    assert approx_tokens("abcd") == 1
    assert approx_tokens("abcde") == 2
    assert context_tokens(_history(2)) == sum(approx_tokens(m["content"]) for m in _history(2))


@task("clear stale tool results")
def _() -> None:
    h = _history(5)
    c = clear_stale_tool_results(h, keep_last=2)
    tools = [m for m in c if m["role"] == "tool"]
    assert [m["content"].startswith("[cleared") for m in tools] == [True, True, True, False, False]
    assert tools[0]["content"] == "[cleared: 1000 tokens]"
    assert h[3]["content"] == "x" * 4000, "don't modify the input"
    assert context_tokens(c) < context_tokens(h) / 2


@task("compaction")
def _() -> None:
    h = _history(10)
    calls: list[int] = []

    def summarise(middle: list[Msg]) -> str:
        calls.append(len(middle))
        return "read 10 files; bug is in parser"

    assert compact(h, budget=10**9, keep_last=4, summarise=summarise) == h
    out = compact(h, budget=5000, keep_last=4, summarise=summarise)
    assert out[0] == h[0]
    assert out[1]["content"] == "Summary so far: read 10 files; bug is in parser"
    assert out[2:] == h[-4:]
    assert calls == [len(h) - 1 - 4]


@task("caching cost")
def _() -> None:
    close(cache_cost_ratio(40), (1.25 + 39 * 0.1) / 40)
    close(cache_cost_ratio(1), 1.25)
    assert cache_cost_ratio(100) < 0.12
    assert math.isclose(cache_cost_ratio(2, 2.0, 0.1), 1.05)


run(globals())
