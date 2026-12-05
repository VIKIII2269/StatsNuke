"""Reference solutions for exercise A02."""

from __future__ import annotations

import math
from collections.abc import Callable

Msg = dict[str, str]


def approx_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def context_tokens(messages: list[Msg]) -> int:
    return sum(approx_tokens(m["content"]) for m in messages)


def clear_stale_tool_results(messages: list[Msg], keep_last: int) -> list[Msg]:
    tool_idx = [i for i, m in enumerate(messages) if m["role"] == "tool"]
    stale = set(tool_idx[: max(0, len(tool_idx) - keep_last)])
    out = []
    for i, m in enumerate(messages):
        if i in stale:
            out.append({**m, "content": f"[cleared: {approx_tokens(m['content'])} tokens]"})
        else:
            out.append(dict(m))
    return out


def compact(
    messages: list[Msg], budget: int, keep_last: int, summarise: Callable[[list[Msg]], str]
) -> list[Msg]:
    if context_tokens(messages) <= budget:
        return messages
    middle = messages[1 : len(messages) - keep_last]
    summary = {"role": "user", "content": "Summary so far: " + summarise(middle)}
    return [messages[0], summary, *messages[len(messages) - keep_last :]]


def cache_cost_ratio(calls: int, write_mult: float = 1.25, read_mult: float = 0.1) -> float:
    return (write_mult + (calls - 1) * read_mult) / calls
