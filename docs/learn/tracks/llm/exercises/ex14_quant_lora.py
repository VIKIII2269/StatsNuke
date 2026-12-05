"""Exercise L14: int8 quantisation (per-tensor and group-wise), LoRA, and the online softmax.

Run: uv run python docs/learn/tracks/llm/exercises/ex14_quant_lora.py
"""

from __future__ import annotations

import numpy as np
from _check import close, run, task


# ------------------------------------------------------------------ your tasks
def quantize_absmax(w: np.ndarray, bits: int = 8) -> tuple[np.ndarray, float]:
    """Symmetric quantisation: qmax = 2^(bits−1) − 1, scale = max|w| / qmax,
    q = round(w / scale) as int. Return (q, scale)."""
    raise NotImplementedError


def dequantize(q: np.ndarray, scale: float | np.ndarray) -> np.ndarray:
    raise NotImplementedError


def quantize_groupwise(w: np.ndarray, group: int, bits: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Split the 1-D w into consecutive groups of `group` (len(w) divisible by group) and quantise
    each with its own absmax scale.
    Return (q with the same shape as w, scales of length n_groups)."""
    raise NotImplementedError


def lora_merge(W: np.ndarray, A: np.ndarray, B: np.ndarray, alpha: float) -> np.ndarray:
    """W + (alpha / r) · B @ A, where r = A.shape[0]."""
    raise NotImplementedError


def online_softmax_weighted_sum(scores: np.ndarray, values: np.ndarray, tile: int) -> np.ndarray:
    """Compute softmax(scores) @ values for one query, reading `scores` (n,) and `values` (n, d)
    in tiles of `tile`, keeping only a running max m, running sum l and running output acc
    (rescaled by exp(m_old − m_new) whenever the max grows). Return acc / l."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
rng = np.random.default_rng(0)


@task("absmax round trip")
def _() -> None:
    q, s = quantize_absmax(np.array([0.5, -1.27, 0.02]))
    close(s, 0.01)
    assert q.tolist() == [50, -127, 2]
    w = rng.normal(size=1000)
    q, s = quantize_absmax(w)
    assert np.abs(dequantize(q, s) - w).max() <= s / 2 + 1e-12


@task("an outlier ruins per-tensor scales; groups fix it")
def _() -> None:
    w = rng.normal(0, 0.02, size=4096)
    w[7] = 4.0  # one outlier
    q, s = quantize_absmax(w, bits=4)
    err_tensor = np.abs(dequantize(q, s) - w)[8:].mean()
    qg, sg = quantize_groupwise(w, 64, bits=4)
    assert qg.shape == w.shape
    assert sg.shape == (64,)
    err_group = np.abs(dequantize(qg, np.repeat(sg, 64)) - w)[64:].mean()
    assert err_group < err_tensor / 5, (err_group, err_tensor)


@task("LoRA merge")
def _() -> None:
    W = rng.normal(size=(6, 5))
    A, B = rng.normal(size=(2, 5)), np.zeros((6, 2))
    close(lora_merge(W, A, B, 16), W)  # B = 0: no change
    B = rng.normal(size=(6, 2))
    close(lora_merge(W, A, B, 16), W + 8 * B @ A)
    x = rng.normal(size=5)
    close(lora_merge(W, A, B, 16) @ x, W @ x + 8 * B @ (A @ x))


@task("online softmax equals the ordinary one")
def _() -> None:
    s = rng.normal(0, 3, size=50)
    v = rng.normal(size=(50, 4))
    p = np.exp(s - s.max())
    p /= p.sum()
    for tile in (1, 7, 50):
        close(online_softmax_weighted_sum(s, v, tile), p @ v, tol=1e-9)


run(globals())
