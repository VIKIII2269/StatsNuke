"""Exercise L05: GELU, a two-layer MLP with a hand-written backward pass, and He initialisation.

Run: uv run python docs/learn/tracks/llm/exercises/ex05_mlp.py
"""

from __future__ import annotations

import math

import numpy as np
from _check import close, run, task


# ------------------------------------------------------------------ your tasks
def gelu(x: np.ndarray) -> np.ndarray:
    """The tanh approximation: 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))."""
    raise NotImplementedError


def he_init(fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    """Weights of shape (fan_in, fan_out) from Normal(0, 2/fan_in)."""
    raise NotImplementedError


def mlp_forward(
    x: np.ndarray, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """y = relu(x @ W1 + b1) @ W2 + b2 for a batch x of shape (n, d_in).
    Return y and a cache of what backward needs (e.g. x, the pre-activation, the hidden layer)."""
    raise NotImplementedError


def mlp_backward(
    dy: np.ndarray, cache: dict[str, np.ndarray], W1: np.ndarray, W2: np.ndarray
) -> dict[str, np.ndarray]:
    """Given dy = ∂L/∂y (n, d_out), return gradients {"W1", "b1", "W2", "b2"}."""
    raise NotImplementedError


def fit_sine(steps: int = 3000, hidden: int = 32, lr: float = 0.02, seed: int = 0) -> float:
    """Fit y = sin(x) on x ∈ [−3, 3] (200 evenly spaced points, shape (200, 1)) with the MLP,
    He init, zero biases and plain gradient descent on the mean squared error.
    Return the final MSE."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
@task("gelu")
def _() -> None:
    x = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
    want = 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))
    close(gelu(x), want)
    close(gelu(np.array([1.0])), [0.841192], tol=1e-5)


@task("he_init")
def _() -> None:
    W = he_init(1024, 512, np.random.default_rng(0))
    assert W.shape == (1024, 512)
    close(W.std(), math.sqrt(2 / 1024), tol=5e-4)


def _params(rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    return rng.normal(size=(3, 5)), rng.normal(size=5), rng.normal(size=(5, 2)), rng.normal(size=2)


@task("forward")
def _() -> None:
    W1 = np.array([[1.0, -1.0], [2.0, 1.0]]).T
    y, _ = mlp_forward(
        np.array([[1.0, 2.0]]), W1, np.array([0.0, -3.0]), np.ones((2, 1)), np.zeros(1)
    )
    close(y, [[1.0]])


@task("backward matches finite differences")
def _() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(4, 3))
    W1, b1, W2, b2 = _params(rng)
    target = rng.normal(size=(4, 2))

    def loss(W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray) -> float:
        y, _ = mlp_forward(x, W1, b1, W2, b2)
        return float(((y - target) ** 2).sum() / 2)

    y, cache = mlp_forward(x, W1, b1, W2, b2)
    g = mlp_backward(y - target, cache, W1, W2)
    params = {"W1": W1, "b1": b1, "W2": W2, "b2": b2}
    for name, P in params.items():
        num = np.zeros_like(P)
        for idx in np.ndindex(P.shape):
            old = P[idx]
            P[idx] = old + 1e-6
            up = loss(**params)
            P[idx] = old - 1e-6
            down = loss(**params)
            P[idx] = old
            num[idx] = (up - down) / 2e-6
        close(g[name], num, tol=1e-5)


@task("fit sin(x)")
def _() -> None:
    mse = fit_sine()
    assert mse < 0.01, f"final MSE {mse:.4f} should be below 0.01"


run(globals())
