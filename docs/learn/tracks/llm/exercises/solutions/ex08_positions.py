"""Reference solutions for exercise L08."""

from __future__ import annotations

import numpy as np


def sinusoidal(n_pos: int, d: int) -> np.ndarray:
    pos = np.arange(n_pos)[:, None]
    div = 10000.0 ** (np.arange(0, d, 2) / d)
    pe = np.zeros((n_pos, d))
    pe[:, 0::2] = np.sin(pos / div)
    pe[:, 1::2] = np.cos(pos / div)
    return pe


def rope_angles(n_pos: int, d: int, base: float = 10000.0) -> np.ndarray:
    theta = base ** (-np.arange(0, d, 2) / d)
    return np.arange(n_pos)[:, None] * theta[None, :]


def apply_rope(x: np.ndarray, base: float = 10000.0) -> np.ndarray:
    ang = rope_angles(x.shape[0], x.shape[1], base)
    c, s = np.cos(ang), np.sin(ang)
    a, b = x[:, 0::2], x[:, 1::2]
    out = np.empty_like(x)
    out[:, 0::2] = a * c - b * s
    out[:, 1::2] = a * s + b * c
    return out


def scores(q: np.ndarray, k: np.ndarray) -> np.ndarray:
    return apply_rope(q) @ apply_rope(k).T
