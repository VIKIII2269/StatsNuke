"""Reference solutions for exercise L09."""

from __future__ import annotations

import numpy as np


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def causal_mask(T: int) -> np.ndarray:
    return np.where(np.tril(np.ones((T, T), dtype=bool)), 0.0, -np.inf)


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, causal: bool = True) -> np.ndarray:
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])
    if causal:
        scores = scores + causal_mask(q.shape[-2])
    return _softmax(scores) @ v


def split_heads(x: np.ndarray, h: int) -> np.ndarray:
    T, d = x.shape
    return x.reshape(T, h, d // h).transpose(1, 0, 2)


def merge_heads(x: np.ndarray) -> np.ndarray:
    h, T, dh = x.shape
    return x.transpose(1, 0, 2).reshape(T, h * dh)


def multi_head_attention(
    x: np.ndarray, Wq: np.ndarray, Wk: np.ndarray, Wv: np.ndarray, Wo: np.ndarray, h: int
) -> np.ndarray:
    q, k, v = (split_heads(x @ W, h) for W in (Wq, Wk, Wv))
    return merge_heads(attention(q, k, v)) @ Wo
