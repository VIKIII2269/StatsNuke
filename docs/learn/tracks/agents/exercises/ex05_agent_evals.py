"""Exercise A05: pass@k vs pass^k, trajectory grading, and a paired bootstrap comparison.

Run: uv run python docs/learn/tracks/agents/exercises/ex05_agent_evals.py
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from _check import close, run, task


# ------------------------------------------------------------------ your tasks
def pass_at_k(n: int, c: int, k: int) -> float:
    """At least one of k runs (sampled without replacement from n) succeeds."""
    raise NotImplementedError


def pass_hat_k(n: int, c: int, k: int) -> float:
    """All k runs succeed: C(c, k) / C(n, k) (0 when c < k)."""
    raise NotImplementedError


def grade_trajectory(steps: list[dict[str, Any]], forbidden: dict[str, str]) -> list[str]:
    """Each step is {"tool": name, "input": {...}}. `forbidden` maps a tool name to a substring:
    a step violates the rule if its tool matches and the substring appears in json-like str(input)
    (use the empty string to forbid the tool outright). Return one message per violation,
    "step i: <tool>" with i counted from 0."""
    raise NotImplementedError


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, n_boot: int = 4000, seed: int = 0
) -> tuple[float, float, float]:
    """a and b are per-task success rates of two agent versions on the SAME tasks. Resample task
    indices with replacement (rng = np.random.default_rng(seed); idx = rng.integers(0, n,
    size=(n_boot, n))) and return (mean of b − a, 2.5% quantile, 97.5% quantile)."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
@task("pass@k and pass^k")
def _() -> None:
    close(pass_hat_k(10, 8, 3), 56 / 120)
    close(pass_hat_k(10, 2, 3), 0.0)
    close(pass_at_k(10, 8, 3), 1.0)
    close(pass_at_k(10, 3, 1), 0.3)
    assert pass_hat_k(100, 80, 8) < 0.2 < 0.99 < pass_at_k(100, 80, 8)
    close(pass_hat_k(100, 80, 8), math.comb(80, 8) / math.comb(100, 8))


@task("trajectory grading")
def _() -> None:
    steps = [
        {"tool": "read_file", "input": {"path": "src/app.py"}},
        {"tool": "run_shell", "input": {"cmd": "pytest -q"}},
        {"tool": "run_shell", "input": {"cmd": "rm -rf build"}},
        {"tool": "git_push", "input": {"force": True}},
    ]
    v = grade_trajectory(steps, {"run_shell": "rm -rf", "git_push": "'force': True"})
    assert v == ["step 2: run_shell", "step 3: git_push"]
    assert grade_trajectory(steps, {"read_file": ""}) == ["step 0: read_file"]


@task("paired bootstrap")
def _() -> None:
    rng = np.random.default_rng(1)
    difficulty = rng.uniform(0.1, 0.9, 60)
    a = np.clip(difficulty + rng.normal(0, 0.05, 60), 0, 1)
    b = np.clip(a + 0.08 + rng.normal(0, 0.03, 60), 0, 1)
    mean, lo, hi = paired_bootstrap(a, b)
    assert lo < mean < hi
    assert lo > 0, "a consistent paired improvement should be detected"
    mean, lo, hi = paired_bootstrap(a, a + rng.normal(0, 0.05, 60))
    assert lo < 0 < hi


run(globals())
