"""Exercise L03: momentum, AdamW, a warmup + cosine schedule and gradient clipping.

Run: uv run python docs/learn/tracks/llm/exercises/ex03_optimisers.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from _check import close, run, task


# ------------------------------------------------------------------ a ravine to optimise
def ravine(p: np.ndarray) -> tuple[float, np.ndarray]:
    """f(x, y) = 0.5·(x² + 25·y²): shallow along x, steep along y (condition number 25)."""
    x, y = p
    return 0.5 * (x * x + 25 * y * y), np.array([x, 25 * y])


# ------------------------------------------------------------------ your tasks
@dataclass
class Momentum:
    lr: float
    beta: float = 0.9
    v: np.ndarray | None = None

    def step(self, theta: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """v ← β v + g; θ ← θ − lr·v. Return the new θ (v starts at zeros)."""
        raise NotImplementedError


@dataclass
class AdamW:
    lr: float
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.0
    t: int = 0
    m: np.ndarray | None = None
    v: np.ndarray | None = field(default=None)

    def step(self, theta: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """t += 1; m, v moving averages; bias-correct; θ ← θ − lr·(m̂/(√v̂ + eps) + wd·θ)."""
        raise NotImplementedError


def lr_schedule(step: int, peak: float, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    """Linear warmup from 0 to peak over `warmup` steps (step 0 → 0, step `warmup` → peak), then
    cosine decay to peak·min_ratio at step `total`; constant after that."""
    raise NotImplementedError


def clip_grad_norm(grads: list[np.ndarray], max_norm: float) -> tuple[list[np.ndarray], float]:
    """Global-norm clipping over several arrays. Return (clipped grads, the norm before clipping).
    Scale every array by min(1, max_norm / norm)."""
    raise NotImplementedError


def descend(opt: Momentum | AdamW, start: tuple[float, float], steps: int) -> float:
    """Run `steps` optimiser steps on `ravine` from `start`; return the final loss."""
    theta = np.array(start, dtype=float)
    for _ in range(steps):
        _, g = ravine(theta)
        theta = opt.step(theta, g)
    return ravine(theta)[0]


# ------------------------------------------------------------------ checks
@task("momentum")
def _() -> None:
    opt = Momentum(lr=0.1, beta=0.9)
    th = opt.step(np.array([1.0]), np.array([2.0]))
    close(th, [0.8])
    th = opt.step(th, np.array([2.0]))  # v = 0.9·2 + 2 = 3.8
    close(th, [0.8 - 0.38])


@task("AdamW first step has size lr")
def _() -> None:
    for g in (0.2, 50.0, -3e-4):
        opt = AdamW(lr=0.01)
        th = opt.step(np.array([1.0]), np.array([g]))
        close(abs(1 - th[0]), 0.01, tol=1e-6)


@task("AdamW decoupled weight decay")
def _() -> None:
    opt = AdamW(lr=0.1, weight_decay=0.5)
    th = opt.step(np.array([2.0]), np.array([0.0]))  # zero gradient: only decay acts
    close(th, [2.0 - 0.1 * 0.5 * 2.0])


@task("AdamW converges on the ravine")
def _() -> None:
    loss = descend(AdamW(lr=0.05), (5.0, 1.0), 300)
    assert loss < 1e-3, loss


@task("schedule")
def _() -> None:
    close(lr_schedule(0, 1.0, 100, 1100), 0.0)
    close(lr_schedule(50, 1.0, 100, 1100), 0.5)
    close(lr_schedule(100, 1.0, 100, 1100), 1.0)
    close(lr_schedule(600, 1.0, 100, 1100), 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 0.5)))
    close(lr_schedule(1100, 1.0, 100, 1100), 0.1)
    close(lr_schedule(5000, 1.0, 100, 1100), 0.1)


@task("clip_grad_norm")
def _() -> None:
    g, n = clip_grad_norm([np.array([3.0]), np.array([4.0])], 1.0)
    close(n, 5.0)
    close(np.concatenate(g), [0.6, 0.8])
    g, n = clip_grad_norm([np.array([0.3, 0.4])], 1.0)
    close(g[0], [0.3, 0.4])


run(globals())
