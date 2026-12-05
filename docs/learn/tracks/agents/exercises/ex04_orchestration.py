"""Exercise A04: critical paths, scheduling subagents on limited workers, and token cost.

Run: uv run python docs/learn/tracks/agents/exercises/ex04_orchestration.py

A task graph maps name → (duration, [dependencies]).
"""

from __future__ import annotations

from _check import run, task

Graph = dict[str, tuple[float, list[str]]]

GRAPH: Graph = {
    "A": (3, []),
    "B": (5, []),
    "C": (2, []),
    "D": (4, ["A", "B"]),
    "E": (1, ["D", "C"]),
}


# ------------------------------------------------------------------ your tasks
def critical_path(graph: Graph) -> tuple[float, list[str]]:
    """Length of the longest dependency chain and the chain itself (start to end)."""
    raise NotImplementedError


def makespan(graph: Graph, workers: int) -> float:
    """Simulate list scheduling: time starts at 0; whenever a worker is free, start the ready task
    (all dependencies finished) with the longest duration (ties: alphabetical). Return the time
    when the last task finishes."""
    raise NotImplementedError


def total_tokens(orchestrator: int, workers: list[int], synthesis_reads: bool = True) -> int:
    """Orchestrator tokens + every worker's tokens; if synthesis_reads, the orchestrator also
    re-reads a 10% summary of each worker's tokens (integer division by 10)."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
@task("critical path")
def _() -> None:
    length, chain = critical_path(GRAPH)
    assert length == 10
    assert chain == ["B", "D", "E"]


@task("makespan with limited workers")
def _() -> None:
    assert makespan(GRAPH, 10) == 10  # unlimited: the critical path
    assert makespan(GRAPH, 1) == 15  # one worker: the sum
    assert makespan(GRAPH, 2) == 10
    six = {str(i): (4.0, []) for i in range(6)}
    assert makespan(six, 6) == 4
    assert makespan(six, 4) == 8


@task("token cost doesn't shrink with parallelism")
def _() -> None:
    assert total_tokens(30_000, [40_000] * 5, synthesis_reads=False) == 230_000
    assert total_tokens(30_000, [40_000] * 5) == 250_000


run(globals())
