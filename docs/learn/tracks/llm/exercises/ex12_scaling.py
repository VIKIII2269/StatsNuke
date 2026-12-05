"""Exercise L12: compute, the Chinchilla loss, compute-optimal allocation, and fitting power laws.

Run: uv run python docs/learn/tracks/llm/exercises/ex12_scaling.py
"""

from __future__ import annotations

import math

import numpy as np
from _check import close, run, task

# Chinchilla parametric fit as replicated by Besiroglu et al. (2024)
E, A, B, ALPHA, BETA = 1.82, 482.01, 2085.43, 0.3478, 0.3658


# ------------------------------------------------------------------ your tasks
def train_flops(n_params: float, n_tokens: float) -> float:
    """C ≈ 6·N·D."""
    raise NotImplementedError


def chinchilla_loss(n_params: float, n_tokens: float) -> float:
    """E + A/N^α + B/D^β."""
    raise NotImplementedError


def optimal_split(compute: float, n_grid: int = 2000) -> tuple[float, float]:
    """Minimise chinchilla_loss(N, C/(6N)) over N on a log grid from 1e6 to 1e13 parameters
    (np.logspace(6, 13, n_grid)). Return (N*, D*)."""
    raise NotImplementedError


def fit_power_law(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit y = a·x^(−α) by least squares on log y = log a − α log x. Return (a, α)."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
@task("flops")
def _() -> None:
    close(train_flops(7e9, 2e12), 8.4e22)


@task("chinchilla loss")
def _() -> None:
    close(chinchilla_loss(70e9, 1.4e12), E + A / 70e9**ALPHA + B / 1.4e12**BETA)
    assert chinchilla_loss(1e12, 1e15) > E


@task("compute-optimal split")
def _() -> None:
    n, d = optimal_split(1e24)
    close(train_flops(n, d), 1e24, tol=1e20)
    ratio = d / n
    assert 10 < ratio < 40, f"tokens per parameter {ratio:.1f}, expected roughly 20"
    n2, _ = optimal_split(1e26)
    assert 5 < n2 / n < 20, "N* should grow roughly like √C (×10 for 100× compute)"


@task("fit a power law")
def _() -> None:
    rng = np.random.default_rng(0)
    x = np.logspace(1, 6, 40)
    y = 5.0 * x**-0.3 * np.exp(rng.normal(0, 0.01, 40))
    a, alpha = fit_power_law(x, y)
    close([a, alpha], [5.0, 0.3], tol=0.1)
    assert math.isclose(alpha, 0.3, abs_tol=0.01)


run(globals())
