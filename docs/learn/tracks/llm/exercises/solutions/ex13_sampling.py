"""Reference solutions for exercise L13."""

from __future__ import annotations

import numpy as np


def apply_temperature(logits: np.ndarray, T: float) -> np.ndarray:
    s = logits / T
    e = np.exp(s - s.max())
    return e / e.sum()


def top_k_filter(p: np.ndarray, k: int) -> np.ndarray:
    keep = np.argsort(p)[::-1][:k]
    out = np.zeros_like(p)
    out[keep] = p[keep]
    return out / out.sum()


def top_p_filter(p: np.ndarray, top_p: float) -> np.ndarray:
    order = np.argsort(p)[::-1]
    cum = np.cumsum(p[order])
    n = int(np.searchsorted(cum, top_p - 1e-12) + 1)
    out = np.zeros_like(p)
    out[order[:n]] = p[order[:n]]
    return out / out.sum()


def kv_cache_bytes(
    n_layers: int, n_kv_heads: int, head_dim: int, seq_len: int, batch: int, bytes_per: int = 2
) -> int:
    return 2 * n_layers * n_kv_heads * head_dim * seq_len * batch * bytes_per


def expected_tokens_per_pass(alpha: float, gamma: int) -> float:
    if alpha >= 1:
        return gamma + 1.0
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)


def simulate_speculative(alpha: float, gamma: int, n_passes: int, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    total = 0
    for _ in range(n_passes):
        accepted = 0
        while accepted < gamma and rng.random() < alpha:
            accepted += 1
        total += accepted + 1
    return total / n_passes
