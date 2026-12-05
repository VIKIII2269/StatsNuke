"""Exercise A03: error compounding, verification with retries, and required reliability.

Run: uv run python docs/learn/tracks/agents/exercises/ex03_reliability.py
"""

from __future__ import annotations

import numpy as np  # noqa: F401  (you will need it for simulate_step)
from _check import close, run, task


# ------------------------------------------------------------------ your tasks
def compound(p: float, n: int) -> float:
    """Probability that n independent steps all succeed."""
    raise NotImplementedError


def step_success(p: float, recall: float, retries: int) -> float:
    """One step: an attempt succeeds with p. A failure is caught with probability `recall` and,
    if retries remain, triggers another attempt; an uncaught failure (or running out of retries)
    fails the step. Return P(step succeeds)."""
    raise NotImplementedError


def simulate_step(p: float, recall: float, retries: int, trials: int, seed: int = 0) -> float:
    """Monte Carlo estimate of step_success with rng = np.random.default_rng(seed)."""
    raise NotImplementedError


def required_p(target: float, n: int) -> float:
    """Per-step reliability needed so that n steps succeed with probability `target`."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
@task("compounding")
def _() -> None:
    close(compound(0.95, 20), 0.95**20)
    close(compound(0.97, 30), 0.401, tol=0.001)


@task("verification with retries")
def _() -> None:
    close(step_success(0.9, 0.9, 1), 1 - 0.019)
    close(step_success(0.9, 0.0, 5), 0.9)  # a checker that catches nothing doesn't help
    close(step_success(0.9, 1.0, 0), 0.9)  # no retries: caught failures still fail
    close(step_success(0.9, 1.0, 2), 1 - 0.1**3)


@task("simulation agrees with the formula")
def _() -> None:
    close(simulate_step(0.8, 0.7, 2, 200_000), step_success(0.8, 0.7, 2), tol=0.005)


@task("required reliability")
def _() -> None:
    close(required_p(0.9, 50), 0.9 ** (1 / 50))
    close(compound(required_p(0.5, 100), 100), 0.5)


run(globals())
