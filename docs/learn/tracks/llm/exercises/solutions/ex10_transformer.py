"""Reference solutions for exercise L10."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "_l09_sol", Path(__file__).resolve().parent / "ex09_attention.py"
)
assert _spec is not None
assert _spec.loader is not None
_l09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_l09)


def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta


def rms_norm(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return gamma * x / np.sqrt((x**2).mean(axis=-1, keepdims=True) + eps)


def block(x: np.ndarray, p: dict[str, np.ndarray], h: int) -> np.ndarray:
    x = x + _l09.multi_head_attention(rms_norm(x, p["g1"]), p["Wq"], p["Wk"], p["Wv"], p["Wo"], h)
    return x + np.maximum(0.0, rms_norm(x, p["g2"]) @ p["W_up"]) @ p["W_down"]


def count_params(
    n_layers: int, d: int, vocab: int, d_ff: int | None = None, tied: bool = True
) -> int:
    ff = 4 * d if d_ff is None else d_ff
    per_layer = 4 * d * d + 2 * d * ff + 2 * d
    return n_layers * per_layer + d + vocab * d * (1 if tied else 2)
