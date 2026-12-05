"""Reference solutions for exercise L14."""

from __future__ import annotations

import numpy as np


def quantize_absmax(w: np.ndarray, bits: int = 8) -> tuple[np.ndarray, float]:
    qmax = 2 ** (bits - 1) - 1
    scale = float(np.abs(w).max() / qmax)
    return np.round(w / scale).astype(int), scale


def dequantize(q: np.ndarray, scale: float | np.ndarray) -> np.ndarray:
    return q * scale


def quantize_groupwise(w: np.ndarray, group: int, bits: int = 8) -> tuple[np.ndarray, np.ndarray]:
    qmax = 2 ** (bits - 1) - 1
    g = w.reshape(-1, group)
    scales = np.abs(g).max(axis=1) / qmax
    q = np.round(g / scales[:, None]).astype(int)
    return q.reshape(w.shape), scales


def lora_merge(W: np.ndarray, A: np.ndarray, B: np.ndarray, alpha: float) -> np.ndarray:
    return W + (alpha / A.shape[0]) * B @ A


def online_softmax_weighted_sum(scores: np.ndarray, values: np.ndarray, tile: int) -> np.ndarray:
    m, l_sum = -np.inf, 0.0
    acc = np.zeros(values.shape[1])
    for i in range(0, len(scores), tile):
        s, v = scores[i : i + tile], values[i : i + tile]
        m_new = max(m, float(s.max()))
        scale = np.exp(m - m_new)
        e = np.exp(s - m_new)
        l_sum = l_sum * scale + e.sum()
        acc = acc * scale + e @ v
        m = m_new
    return acc / l_sum
