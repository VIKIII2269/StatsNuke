"""Reference solutions for exercise L06."""

from __future__ import annotations

import numpy as np

TEXT = (
    "the cat sat on the mat. the dog sat on the log. the cat saw the dog and the dog saw "
    "the cat. a bird sat on the dog. the mat was flat and the log was not. "
) * 3
HELD_OUT = "the bird saw the fox on the mat. the dog sat. "
VOCAB = sorted(set(TEXT + HELD_OUT))
STOI = {c: i for i, c in enumerate(VOCAB)}


def bigram_counts(text: str) -> np.ndarray:
    c = np.zeros((len(VOCAB), len(VOCAB)))
    for a, b in zip(text, text[1:], strict=False):
        c[STOI[a], STOI[b]] += 1
    return c


def bigram_probs(counts: np.ndarray, alpha: float = 0.0) -> np.ndarray:
    c = counts + alpha
    rows = c.sum(axis=1, keepdims=True)
    uniform = np.full_like(c, 1 / c.shape[1])
    return np.where(rows > 0, c / np.where(rows > 0, rows, 1), uniform)


def nll(probs: np.ndarray, text: str) -> float:
    p = np.array([probs[STOI[a], STOI[b]] for a, b in zip(text, text[1:], strict=False)])
    with np.errstate(divide="ignore"):
        return float(-np.log(p).mean())


def sample(probs: np.ndarray, start: str, n: int, rng: np.random.Generator) -> str:
    out = start
    for _ in range(n):
        out += VOCAB[rng.choice(len(VOCAB), p=probs[STOI[out[-1]]])]
    return out


def train_neural_bigram(text: str, steps: int = 300, lr: float = 20.0) -> tuple[np.ndarray, float]:
    V = len(VOCAB)
    prev = np.array([STOI[c] for c in text[:-1]])
    nxt = np.array([STOI[c] for c in text[1:]])
    W = np.zeros((V, V))
    loss = float("inf")
    for _ in range(steps):
        z = W[prev]
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        loss = float(-np.log(p[np.arange(len(nxt)), nxt]).mean())
        g = p
        g[np.arange(len(nxt)), nxt] -= 1
        gW = np.zeros_like(W)
        np.add.at(gW, prev, g / len(nxt))
        W -= lr * gW
    return W, loss
