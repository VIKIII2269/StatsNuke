"""Exercise L10: LayerNorm, RMSNorm, a pre-norm transformer block, and parameter counting.

Run: uv run python docs/learn/tracks/llm/exercises/ex10_transformer.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from _check import close, run, task

# the block uses the reference multi-head attention from L09, so this exercise stands alone
_here = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("_l09", _here / "solutions" / "ex09_attention.py")
assert _spec is not None
assert _spec.loader is not None
_l09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_l09)
multi_head_attention = _l09.multi_head_attention


# ------------------------------------------------------------------ your tasks
def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Normalise each row (last axis) to mean 0, variance 1 (population variance), then γ·x + β."""
    raise NotImplementedError


def rms_norm(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """γ · x / √(mean(x²) + eps) along the last axis."""
    raise NotImplementedError


def block(x: np.ndarray, p: dict[str, np.ndarray], h: int) -> np.ndarray:
    """Pre-norm block with RMSNorm and a ReLU MLP:
    x = x + MHA(rms_norm(x, p["g1"]), p["Wq"], p["Wk"], p["Wv"], p["Wo"], h)
    x = x + relu(rms_norm(x, p["g2"]) @ p["W_up"]) @ p["W_down"]"""
    raise NotImplementedError


def count_params(
    n_layers: int, d: int, vocab: int, d_ff: int | None = None, tied: bool = True
) -> int:
    """Attention 4d² + MLP 2·d·d_ff (d_ff defaults to 4d) + two norm gains (2d) per layer,
    plus the final norm (d), plus the embedding V·d (and another V·d if not tied)."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
rng = np.random.default_rng(0)


@task("layer_norm")
def _() -> None:
    x = rng.normal(3, 2, size=(4, 16))
    y = layer_norm(x, np.ones(16), np.zeros(16))
    close(y.mean(axis=1), np.zeros(4), tol=1e-9)
    close(y.var(axis=1), np.ones(4), tol=1e-4)
    close(layer_norm(x, np.full(16, 2.0), np.full(16, 1.0)), 2 * y + 1)


@task("rms_norm")
def _() -> None:
    close(
        rms_norm(np.array([[3.0, 4.0]]), np.ones(2), eps=0.0),
        [[3 / np.sqrt(12.5), 4 / np.sqrt(12.5)]],
    )


def _params(d: int, d_ff: int) -> dict[str, np.ndarray]:
    s = 1 / np.sqrt(d)
    return {
        "g1": np.ones(d),
        "g2": np.ones(d),
        "Wq": rng.normal(size=(d, d)) * s,
        "Wk": rng.normal(size=(d, d)) * s,
        "Wv": rng.normal(size=(d, d)) * s,
        "Wo": rng.normal(size=(d, d)) * s,
        "W_up": rng.normal(size=(d, d_ff)) * s,
        "W_down": rng.normal(size=(d_ff, d)) / np.sqrt(d_ff),
    }


@task("block")
def _() -> None:
    d, T = 8, 5
    p = _params(d, 32)
    x = rng.normal(size=(T, d))
    out = block(x, p, 2)
    n1 = x / np.sqrt((x**2).mean(1, keepdims=True) + 1e-6)
    x1 = x + multi_head_attention(n1, p["Wq"], p["Wk"], p["Wv"], p["Wo"], 2)
    n2 = x1 / np.sqrt((x1**2).mean(1, keepdims=True) + 1e-6)
    close(out, x1 + np.maximum(0, n2 @ p["W_up"]) @ p["W_down"])


@task("block is causal")
def _() -> None:
    p = _params(8, 32)
    x = rng.normal(size=(6, 8))
    y = x.copy()
    y[5] = rng.normal(size=8)
    close(block(x, p, 2)[:5], block(y, p, 2)[:5])


@task("count_params")
def _() -> None:
    gpt2 = count_params(12, 768, 50257)  # without learned position embeddings
    assert abs(gpt2 - 124_000_000) < 1_500_000, gpt2
    big = count_params(32, 4096, 32000, tied=False)
    assert abs(big - 6.71e9) < 0.02e9, big
    assert count_params(1, 4, 10, d_ff=8) == 4 * 16 + 2 * 4 * 8 + 2 * 4 + 4 + 40


run(globals())
