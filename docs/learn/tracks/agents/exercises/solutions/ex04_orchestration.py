"""Reference solutions for exercise A04."""

from __future__ import annotations

import heapq
from functools import cache

Graph = dict[str, tuple[float, list[str]]]


def critical_path(graph: Graph) -> tuple[float, list[str]]:
    @cache
    def best(name: str) -> tuple[float, tuple[str, ...]]:
        dur, deps = graph[name]
        if not deps:
            return dur, (name,)
        prev = max((best(d) for d in deps), key=lambda x: x[0])
        return prev[0] + dur, (*prev[1], name)

    length, chain = max((best(n) for n in graph), key=lambda x: x[0])
    return length, list(chain)


def makespan(graph: Graph, workers: int) -> float:
    done: set[str] = set()
    started: set[str] = set()
    running: list[tuple[float, str]] = []
    t, free = 0.0, workers
    while len(done) < len(graph):
        ready = sorted(
            (n for n in graph if n not in started and all(d in done for d in graph[n][1])),
            key=lambda n: (-graph[n][0], n),
        )
        for n in ready[:free]:
            heapq.heappush(running, (t + graph[n][0], n))
            started.add(n)
            free -= 1
        t, n = heapq.heappop(running)
        done.add(n)
        free += 1
        while running and running[0][0] == t:
            done.add(heapq.heappop(running)[1])
            free += 1
    return t


def total_tokens(orchestrator: int, workers: list[int], synthesis_reads: bool = True) -> int:
    extra = sum(w // 10 for w in workers) if synthesis_reads else 0
    return orchestrator + sum(workers) + extra
