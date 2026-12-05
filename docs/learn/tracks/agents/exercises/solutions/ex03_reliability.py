"""Reference solutions for exercise A03."""

from __future__ import annotations

import numpy as np


def compound(p: float, n: int) -> float:
    return p**n


def step_success(p: float, recall: float, retries: int) -> float:
    q = 1 - p
    return p * sum((q * recall) ** i for i in range(retries + 1))


def simulate_step(p: float, recall: float, retries: int, trials: int, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(trials):
        for attempt in range(retries + 1):
            if rng.random() < p:
                wins += 1
                break
            if rng.random() >= recall or attempt == retries:
                break
    return wins / trials


def required_p(target: float, n: int) -> float:
    return float(target ** (1 / n))
