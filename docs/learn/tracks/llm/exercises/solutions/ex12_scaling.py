"""Reference solutions for exercise L12."""

from __future__ import annotations

import numpy as np

E, A, B, ALPHA, BETA = 1.82, 482.01, 2085.43, 0.3478, 0.3658


def train_flops(n_params: float, n_tokens: float) -> float:
    return 6 * n_params * n_tokens


def chinchilla_loss(n_params: float, n_tokens: float) -> float:
    return E + A / n_params**ALPHA + B / n_tokens**BETA


def optimal_split(compute: float, n_grid: int = 2000) -> tuple[float, float]:
    ns = np.logspace(6, 13, n_grid)
    losses = E + A / ns**ALPHA + B / (compute / (6 * ns)) ** BETA
    n = float(ns[np.argmin(losses)])
    return n, compute / (6 * n)


def fit_power_law(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    return float(np.exp(intercept)), float(-slope)
