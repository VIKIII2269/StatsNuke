"""Exercise L09: causal scaled dot-product attention and multi-head attention in NumPy.

Run: uv run python docs/learn/tracks/llm/exercises/ex09_attention.py
"""

from __future__ import annotations

import numpy as np
from _check import close, run, task


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


# ------------------------------------------------------------------ your tasks
def causal_mask(T: int) -> np.ndarray:
    """(T, T) array: 0 where key j ≤ query i, −inf where j > i."""
    raise NotImplementedError


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, causal: bool = True) -> np.ndarray:
    """softmax(q kᵀ / √d_k + mask) v for q, k of shape (..., T, d_k) and v (..., T, d_v).
    Use `_softmax` (it is stable with −inf entries as long as each row has one finite entry)."""
    raise NotImplementedError


def split_heads(x: np.ndarray, h: int) -> np.ndarray:
    """(T, d) → (h, T, d/h): head i gets columns [i·d/h, (i+1)·d/h)."""
    raise NotImplementedError


def merge_heads(x: np.ndarray) -> np.ndarray:
    """(h, T, d_h) → (T, h·d_h), the inverse of split_heads."""
    raise NotImplementedError


def multi_head_attention(
    x: np.ndarray, Wq: np.ndarray, Wk: np.ndarray, Wv: np.ndarray, Wo: np.ndarray, h: int
) -> np.ndarray:
    """Causal multi-head self-attention for x (T, d) with (d, d) weight matrices:
    project, split into h heads, attend per head, merge, then apply Wo."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
rng = np.random.default_rng(0)


@task("causal_mask")
def _() -> None:
    m = causal_mask(3)
    assert m[0, 0] == 0
    assert m[2, 0] == 0
    assert np.isneginf(m[0, 1])
    assert np.isneginf(m[1, 2])


@task("attention on a tiny example")
def _() -> None:
    q = np.array([[1.0, 0.0], [0.0, 1.0]])
    k = np.array([[1.0, 0.0], [0.0, 1.0]])
    v = np.array([[10.0], [20.0]])
    out = attention(q, k, v)
    close(out[0], [10.0])  # position 0 only sees itself
    w = _softmax(np.array([0.0, 1.0]) / np.sqrt(2))
    close(out[1], [w @ np.array([10.0, 20.0])])


@task("future tokens can't change the past")
def _() -> None:
    q, k, v = rng.normal(size=(3, 6, 4))
    out = attention(q, k, v)
    k2, v2 = k.copy(), v.copy()
    k2[4:], v2[4:] = rng.normal(size=(2, 2, 4))
    close(attention(q, k2, v2)[:4], out[:4])


@task("heads split and merge")
def _() -> None:
    x = rng.normal(size=(5, 8))
    s = split_heads(x, 4)
    assert s.shape == (4, 5, 2)
    close(s[1], x[:, 2:4])
    close(merge_heads(s), x)


@task("multi-head attention")
def _() -> None:
    T, d, h = 6, 8, 2
    x = rng.normal(size=(T, d))
    Wq, Wk, Wv, Wo = rng.normal(size=(4, d, d)) / np.sqrt(d)
    out = multi_head_attention(x, Wq, Wk, Wv, Wo, h)
    assert out.shape == (T, d)
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    heads = [
        attention(q[:, i * 4 : (i + 1) * 4], k[:, i * 4 : (i + 1) * 4], v[:, i * 4 : (i + 1) * 4])
        for i in range(h)
    ]
    close(out, np.concatenate(heads, axis=1) @ Wo)


run(globals())
