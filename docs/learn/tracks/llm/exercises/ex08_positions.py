"""Exercise L08: sinusoidal position encodings and rotary embeddings (RoPE).

Run: uv run python docs/learn/tracks/llm/exercises/ex08_positions.py
"""

from __future__ import annotations

import numpy as np
from _check import close, run, task


# ------------------------------------------------------------------ your tasks
def sinusoidal(n_pos: int, d: int) -> np.ndarray:
    """(n_pos, d) with PE[p, 2i] = sin(p / 10000^(2i/d)) and PE[p, 2i+1] = cos(same). d is even."""
    raise NotImplementedError


def rope_angles(n_pos: int, d: int, base: float = 10000.0) -> np.ndarray:
    """(n_pos, d/2) angles: position p times θ_i = base^(−2i/d)."""
    raise NotImplementedError


def apply_rope(x: np.ndarray, base: float = 10000.0) -> np.ndarray:
    """Rotate each consecutive pair (x[:, 2i], x[:, 2i+1]) of x (shape (n_pos, d)) by its angle:
    (a, b) → (a cos φ − b sin φ, a sin φ + b cos φ)."""
    raise NotImplementedError


def scores(q: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Attention scores RoPE(q) @ RoPE(k).T for q, k of shape (n_pos, d)."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
@task("sinusoidal")
def _() -> None:
    pe = sinusoidal(50, 16)
    assert pe.shape == (50, 16)
    close(pe[0], [0, 1] * 8)
    close(pe[7, 4], np.sin(7 / 10000 ** (4 / 16)))
    close(pe[7, 5], np.cos(7 / 10000 ** (4 / 16)))


@task("rope angles")
def _() -> None:
    a = rope_angles(4, 8)
    assert a.shape == (4, 4)
    close(a[3], 3 * 10000.0 ** (-np.arange(0, 8, 2) / 8))


@task("rope keeps lengths (it's a rotation)")
def _() -> None:
    x = np.random.default_rng(0).normal(size=(10, 8))
    close(np.linalg.norm(apply_rope(x), axis=1), np.linalg.norm(x, axis=1))
    close(apply_rope(x)[0], x[0])  # position 0 is not rotated


@task("scores depend only on relative position")
def _() -> None:
    rng = np.random.default_rng(1)
    qv, kv = rng.normal(size=8), rng.normal(size=8)
    q, k = np.tile(qv, (20, 1)), np.tile(kv, (20, 1))  # same content at every position
    s = scores(q, k)
    for offset in (0, 1, 5):
        diag = np.diagonal(s, offset=-offset)  # pairs (m, n) with m − n = offset
        close(diag, np.full_like(diag, diag[0]), tol=1e-9)


run(globals())
