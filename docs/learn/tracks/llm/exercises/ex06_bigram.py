"""Exercise L06: a character bigram language model, by counting and by gradient descent.

Run: uv run python docs/learn/tracks/llm/exercises/ex06_bigram.py
"""

from __future__ import annotations

import math

import numpy as np
from _check import close, run, task

TEXT = (
    "the cat sat on the mat. the dog sat on the log. the cat saw the dog and the dog saw "
    "the cat. a bird sat on the dog. the mat was flat and the log was not. "
) * 3
HELD_OUT = "the bird saw the fox on the mat. the dog sat. "
VOCAB = sorted(set(TEXT + HELD_OUT))
STOI = {c: i for i, c in enumerate(VOCAB)}


# ------------------------------------------------------------------ your tasks
def bigram_counts(text: str) -> np.ndarray:
    """V × V matrix: counts[i, j] = times character j follows character i (use STOI)."""
    raise NotImplementedError


def bigram_probs(counts: np.ndarray, alpha: float = 0.0) -> np.ndarray:
    """Row-normalise counts + alpha. Rows with no counts and alpha = 0 should be uniform."""
    raise NotImplementedError


def nll(probs: np.ndarray, text: str) -> float:
    """Mean −ln p(next | previous) over the text's consecutive pairs (inf if any p = 0)."""
    raise NotImplementedError


def sample(probs: np.ndarray, start: str, n: int, rng: np.random.Generator) -> str:
    """Generate n more characters after `start`, each drawn from the row of the previous one."""
    raise NotImplementedError


def train_neural_bigram(text: str, steps: int = 300, lr: float = 20.0) -> tuple[np.ndarray, float]:
    """Logits W (V × V) from zeros; loss = mean cross-entropy of softmax(W[prev])[next].
    Full-batch gradient descent. Return (W, final loss)."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
@task("counts")
def _() -> None:
    c = bigram_counts("abab")
    assert c.shape == (len(VOCAB), len(VOCAB))
    a, b = STOI["a"], STOI["b"]
    assert c[a, b] == 2
    assert c[b, a] == 1
    assert c.sum() == 3


@task("probs and smoothing")
def _() -> None:
    c = np.zeros((3, 3))
    c[0] = [3, 1, 0]
    close(bigram_probs(c)[0], [0.75, 0.25, 0])
    close(bigram_probs(c, alpha=1)[0], [4 / 7, 2 / 7, 1 / 7])
    close(bigram_probs(c)[1], [1 / 3] * 3)


@task("nll: train vs held-out, smoothing helps")
def _() -> None:
    c = bigram_counts(TEXT)
    train = nll(bigram_probs(c), TEXT)
    assert 1.0 < train < 2.0, train
    assert math.isinf(nll(bigram_probs(c), HELD_OUT)), "'fox' has pairs never seen in training"
    assert nll(bigram_probs(c, 0.1), HELD_OUT) < nll(bigram_probs(c, 5.0), HELD_OUT)


@task("sample")
def _() -> None:
    p = bigram_probs(bigram_counts(TEXT), 0.01)
    s = sample(p, "t", 40, np.random.default_rng(0))
    assert len(s) == 41
    assert s[0] == "t"
    assert set(s) <= set(VOCAB)


@task("neural bigram learns the counts")
def _() -> None:
    _W, loss = train_neural_bigram(TEXT)
    counts_loss = nll(bigram_probs(bigram_counts(TEXT)), TEXT)
    assert loss < counts_loss + 0.05, (loss, counts_loss)
    assert loss >= counts_loss - 1e-6  # counts are the maximum-likelihood optimum


run(globals())
