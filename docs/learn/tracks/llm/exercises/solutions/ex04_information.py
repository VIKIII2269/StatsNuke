"""Reference solutions for exercise L04."""

from __future__ import annotations

import math

import numpy as np


def softmax(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    s = z / T
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def log_softmax(z: np.ndarray) -> np.ndarray:
    m = z.max(axis=-1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(axis=-1, keepdims=True))


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> float:
    lp = log_softmax(logits)
    return float(-lp[np.arange(len(targets)), targets].mean())


def cross_entropy_grad(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    g = softmax(logits)
    g[np.arange(len(targets)), targets] -= 1
    return g / len(targets)


def entropy(p: np.ndarray, base: float = math.e) -> float:
    nz = p[p > 0]
    return float(-(nz * np.log(nz)).sum() / math.log(base))


def kl(q: np.ndarray, p: np.ndarray) -> float:
    m = q > 0
    return float((q[m] * np.log(q[m] / p[m])).sum())


def perplexity(mean_loss_nats: float) -> float:
    return math.exp(mean_loss_nats)
