"""Reference solutions for exercise L15."""

from __future__ import annotations

import math

import numpy as np


def bt_prob(r_w: float, r_l: float) -> float:
    return 1 / (1 + math.exp(-(r_w - r_l)))


def bt_loss(r_w: np.ndarray, r_l: np.ndarray) -> float:
    return float(np.logaddexp(0, -(r_w - r_l)).mean())


def dpo_loss(
    pi_w: np.ndarray, pi_l: np.ndarray, ref_w: np.ndarray, ref_l: np.ndarray, beta: float
) -> float:
    margin = beta * ((pi_w - ref_w) - (pi_l - ref_l))
    return float(np.logaddexp(0, -margin).mean())


def dpo_grad_weight(margin: float) -> float:
    return 1 / (1 + math.exp(margin))


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half
