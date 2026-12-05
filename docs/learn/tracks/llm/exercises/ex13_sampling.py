"""Exercise L13: sampling filters, KV-cache sizing and speculative decoding.

Run: uv run python docs/learn/tracks/llm/exercises/ex13_sampling.py
"""

from __future__ import annotations

import numpy as np
from _check import close, run, task


# ------------------------------------------------------------------ your tasks
def apply_temperature(logits: np.ndarray, T: float) -> np.ndarray:
    """Probabilities softmax(logits / T), computed stably."""
    raise NotImplementedError


def top_k_filter(p: np.ndarray, k: int) -> np.ndarray:
    """Zero all but the k largest probabilities, then renormalise."""
    raise NotImplementedError


def top_p_filter(p: np.ndarray, top_p: float) -> np.ndarray:
    """Keep the smallest set of most-likely tokens whose total reaches top_p; renormalise."""
    raise NotImplementedError


def kv_cache_bytes(
    n_layers: int, n_kv_heads: int, head_dim: int, seq_len: int, batch: int, bytes_per: int = 2
) -> int:
    """2 (K and V) × layers × kv heads × head dim × tokens × batch × bytes per element."""
    raise NotImplementedError


def expected_tokens_per_pass(alpha: float, gamma: int) -> float:
    """(1 − α^(γ+1)) / (1 − α); equals γ + 1 when α = 1."""
    raise NotImplementedError


def simulate_speculative(alpha: float, gamma: int, n_passes: int, seed: int = 0) -> float:
    """Each pass: accept draft tokens one by one, each with probability α, stopping at the
    first rejection; the pass yields (accepted + 1) tokens (a correction at the rejection, or a
    bonus token if all γ were accepted). Return the mean tokens per pass.
    Use rng = np.random.default_rng(seed) and rng.random() for each accept test."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
P = np.array([0.5, 0.2, 0.15, 0.1, 0.05])


@task("temperature")
def _() -> None:
    z = np.array([2.0, 1.0, 0.0])
    close(apply_temperature(z, 1.0), np.exp(z) / np.exp(z).sum())
    assert apply_temperature(z, 0.05)[0] > 0.999
    close(apply_temperature(np.array([1e4, 0.0]), 1.0), [1.0, 0.0])


@task("top-k")
def _() -> None:
    close(top_k_filter(P, 2), [0.5 / 0.7, 0.2 / 0.7, 0, 0, 0])
    close(top_k_filter(np.array([0.1, 0.6, 0.3]), 1), [0, 1, 0])


@task("top-p")
def _() -> None:
    close(top_p_filter(P, 0.8), [0.5 / 0.85, 0.2 / 0.85, 0.15 / 0.85, 0, 0])
    close(top_p_filter(P, 0.5), [1, 0, 0, 0, 0])
    close(top_p_filter(np.array([0.2, 0.5, 0.3]), 0.75), [0, 0.5 / 0.8, 0.3 / 0.8])


@task("kv cache size")
def _() -> None:
    assert kv_cache_bytes(32, 32, 128, 1, 1) == 524_288
    assert kv_cache_bytes(32, 8, 128, 8192, 1) == 2**30


@task("speculative decoding: formula and simulation agree")
def _() -> None:
    close(expected_tokens_per_pass(0.8, 4), (1 - 0.8**5) / 0.2)
    close(expected_tokens_per_pass(1.0, 4), 5.0)
    close(simulate_speculative(0.8, 4, 20000), expected_tokens_per_pass(0.8, 4), tol=0.05)


run(globals())
