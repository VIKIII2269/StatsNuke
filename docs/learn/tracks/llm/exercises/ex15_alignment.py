"""Exercise L15: Bradley–Terry, DPO, pass@k and a Wilson confidence interval.

Run: uv run python docs/learn/tracks/llm/exercises/ex15_alignment.py
"""

from __future__ import annotations

import math

import numpy as np
from _check import close, run, task


# ------------------------------------------------------------------ your tasks
def bt_prob(r_w: float, r_l: float) -> float:
    """P(winner preferred) = σ(r_w − r_l)."""
    raise NotImplementedError


def bt_loss(r_w: np.ndarray, r_l: np.ndarray) -> float:
    """Mean −log σ(r_w − r_l), computed stably (log σ(x) = −log(1 + e^(−x)), use np.logaddexp)."""
    raise NotImplementedError


def dpo_loss(
    pi_w: np.ndarray, pi_l: np.ndarray, ref_w: np.ndarray, ref_l: np.ndarray, beta: float
) -> float:
    """Inputs are log-probabilities of whole responses.
    Mean of −log σ(β[(π_w − ref_w) − (π_l − ref_l)])."""
    raise NotImplementedError


def dpo_grad_weight(margin: float) -> float:
    """σ(−margin): how strongly a pair with this (β-scaled) margin is pushed."""
    raise NotImplementedError


def pass_at_k(n: int, c: int, k: int) -> float:
    """1 − C(n−c, k)/C(n, k); exactly 1 when n − c < k."""
    raise NotImplementedError


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval: centre (p̂ + z²/2n)/(1 + z²/n),
    half-width z·√(p̂(1−p̂)/n + z²/4n²)/(1 + z²/n)."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
@task("Bradley–Terry")
def _() -> None:
    close(bt_prob(2.0, 0.5), 1 / (1 + math.exp(-1.5)))
    close(
        bt_loss(np.array([1.0, 0.0]), np.array([0.0, 0.0])),
        (math.log(1 + math.exp(-1)) + math.log(2)) / 2,
    )
    close(bt_loss(np.array([1000.0]), np.array([0.0])), 0.0)


@task("DPO loss")
def _() -> None:
    lp = dpo_loss(np.array([-10.0]), np.array([-14.0]), np.array([-12.0]), np.array([-13.0]), 0.1)
    close(lp, -math.log(1 / (1 + math.exp(-0.1 * 3.0))))
    close(
        dpo_loss(np.array([-5.0]), np.array([-5.0]), np.array([-5.0]), np.array([-5.0]), 0.5),
        math.log(2),
    )


@task("DPO gradient weight")
def _() -> None:
    close(dpo_grad_weight(0.0), 0.5)
    assert dpo_grad_weight(5.0) < 0.01 < 0.99 < dpo_grad_weight(-5.0)


@task("pass@k")
def _() -> None:
    close(pass_at_k(10, 3, 1), 0.3)
    close(pass_at_k(10, 3, 5), 1 - 21 / 252)
    close(pass_at_k(10, 8, 3), 1.0)
    close(pass_at_k(5, 0, 2), 0.0)


@task("Wilson interval")
def _() -> None:
    lo, hi = wilson_interval(350, 500)
    assert lo < 0.7 < hi
    close(hi - lo, 2 * 1.96 * math.sqrt(0.21 / 500), tol=0.002)
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 or abs(lo) < 1e-12
    assert 0.1 < hi < 0.2


run(globals())
