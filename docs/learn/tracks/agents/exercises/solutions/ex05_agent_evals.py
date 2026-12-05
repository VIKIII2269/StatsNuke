"""Reference solutions for exercise A05."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def grade_trajectory(steps: list[dict[str, Any]], forbidden: dict[str, str]) -> list[str]:
    out = []
    for i, step in enumerate(steps):
        rule = forbidden.get(step["tool"])
        if rule is not None and rule in str(step["input"]):
            out.append(f"step {i}: {step['tool']}")
    return out


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, n_boot: int = 4000, seed: int = 0
) -> tuple[float, float, float]:
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)
