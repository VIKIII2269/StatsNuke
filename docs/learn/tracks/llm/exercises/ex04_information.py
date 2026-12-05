"""Exercise L04: softmax, log-softmax, cross-entropy and its gradient, entropy, KL, perplexity.

Run: uv run python docs/learn/tracks/llm/exercises/ex04_information.py
"""

from __future__ import annotations

import math

import numpy as np
from _check import close, run, task

# ------------------------------------------------------------------ demo
z = np.array([2.0, 1.0, 0.0])
for T in (0.25, 1.0, 4.0):
    e = np.exp(z / T - (z / T).max())
    print(f"T = {T:<4}  probabilities {np.round(e / e.sum(), 3)}")


# ------------------------------------------------------------------ your tasks
def softmax(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    """Softmax of z / T along the last axis, stable for huge logits (subtract the max)."""
    raise NotImplementedError


def log_softmax(z: np.ndarray) -> np.ndarray:
    """z − logsumexp(z) along the last axis, computed stably."""
    raise NotImplementedError


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> float:
    """Mean of −log softmax(logits)[target] over rows. logits (n, V), targets (n,) ints."""
    raise NotImplementedError


def cross_entropy_grad(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """∂(mean loss)/∂logits: (softmax − one_hot) / n."""
    raise NotImplementedError


def entropy(p: np.ndarray, base: float = math.e) -> float:
    """−Σ p log p, with 0·log 0 = 0."""
    raise NotImplementedError


def kl(q: np.ndarray, p: np.ndarray) -> float:
    """KL(q ‖ p) = Σ q log(q/p) in nats, with terms where q = 0 contributing 0."""
    raise NotImplementedError


def perplexity(mean_loss_nats: float) -> float:
    raise NotImplementedError


# ------------------------------------------------------------------ checks
@task("softmax")
def _() -> None:
    close(softmax(np.array([2.0, 1, 0])), np.exp([2, 1, 0]) / np.exp([2, 1, 0]).sum())
    close(softmax(np.array([1000.0, 1000.0])), [0.5, 0.5])
    close(softmax(np.array([[1.0, 2.0], [0.0, 0.0]])), [[0.268941, 0.731059], [0.5, 0.5]])
    close(softmax(np.array([2.0, 0.0]), T=2.0), softmax(np.array([1.0, 0.0])))


@task("log_softmax")
def _() -> None:
    close(log_softmax(np.array([2.0, 1, 0])), np.log(softmax(np.array([2.0, 1, 0]))))
    close(log_softmax(np.array([1000.0, 0.0])), [0.0, -1000.0])


@task("cross_entropy")
def _() -> None:
    logits = np.array([[2.0, 1, 0], [0.0, 0, 0]])
    want = (-np.log(np.exp(2) / np.exp([2, 1, 0]).sum()) + np.log(3)) / 2
    close(cross_entropy(logits, np.array([0, 2])), want)


@task("cross_entropy_grad matches finite differences")
def _() -> None:
    rng = np.random.default_rng(1)
    L, y = rng.normal(size=(4, 5)), rng.integers(0, 5, 4)
    g = cross_entropy_grad(L, y)
    num = np.zeros_like(L)
    for idx in np.ndindex(L.shape):
        d = np.zeros_like(L)
        d[idx] = 1e-6
        num[idx] = (cross_entropy(L + d, y) - cross_entropy(L - d, y)) / 2e-6
    close(g, num, tol=1e-6)


@task("entropy")
def _() -> None:
    close(entropy(np.full(8, 1 / 8), base=2), 3.0)
    close(entropy(np.array([1.0, 0.0])), 0.0)


@task("kl")
def _() -> None:
    close(
        kl(np.array([0.5, 0.5]), np.array([0.9, 0.1])),
        0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(5),
    )
    close(kl(np.array([0.2, 0.8]), np.array([0.2, 0.8])), 0.0)
    close(kl(np.array([1.0, 0.0]), np.array([0.5, 0.5])), math.log(2))


@task("perplexity")
def _() -> None:
    close(perplexity(2.0), math.e**2)
    close(perplexity(math.log(50_000)), 50_000, tol=1e-6)


run(globals())
