"""Reference solutions for exercise L05."""

from __future__ import annotations

import math

import numpy as np


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def he_init(fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    return rng.normal(0.0, math.sqrt(2 / fan_in), size=(fan_in, fan_out))


def mlp_forward(
    x: np.ndarray, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    pre = x @ W1 + b1
    h = np.maximum(0.0, pre)
    return h @ W2 + b2, {"x": x, "pre": pre, "h": h}


def mlp_backward(
    dy: np.ndarray, cache: dict[str, np.ndarray], W1: np.ndarray, W2: np.ndarray
) -> dict[str, np.ndarray]:
    dW2 = cache["h"].T @ dy
    db2 = dy.sum(axis=0)
    dh = dy @ W2.T
    dpre = dh * (cache["pre"] > 0)
    return {"W1": cache["x"].T @ dpre, "b1": dpre.sum(axis=0), "W2": dW2, "b2": db2}


def fit_sine(steps: int = 3000, hidden: int = 32, lr: float = 0.02, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    x = np.linspace(-3, 3, 200).reshape(-1, 1)
    y = np.sin(x)
    W1, b1 = he_init(1, hidden, rng), np.zeros(hidden)
    W2, b2 = he_init(hidden, 1, rng), np.zeros(1)
    mse = float("inf")
    for _ in range(steps):
        pred, cache = mlp_forward(x, W1, b1, W2, b2)
        err = pred - y
        mse = float((err**2).mean())
        g = mlp_backward(2 * err / len(x), cache, W1, W2)
        W1 -= lr * g["W1"]
        b1 -= lr * g["b1"]
        W2 -= lr * g["W2"]
        b2 -= lr * g["b2"]
    return mse
