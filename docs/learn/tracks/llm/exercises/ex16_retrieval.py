"""Exercise L16: cosine search, BM25, reciprocal rank fusion, chunking, recall@k and MRR.

Run: uv run python docs/learn/tracks/llm/exercises/ex16_retrieval.py
"""

from __future__ import annotations

import math
import re

import numpy as np
from _check import close, run, task

DOCS = [
    "The Kalman filter updates a Gaussian belief with each noisy observation.",
    "Football teams score goals; a Poisson model counts goals per match.",
    "Error code E-4471 means the disk quota was exceeded.",
    "Attention lets each token gather information from earlier tokens.",
    "A Gaussian belief about team strength is updated after every match.",
    "Tokenizers split text into subword tokens with byte-pair encoding.",
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9-]+", text.lower())


# ------------------------------------------------------------------ your tasks
def cosine_top_k(query: np.ndarray, docs: np.ndarray, k: int) -> list[int]:
    """Indices of the k rows of docs with the highest cosine similarity to query, best first."""
    raise NotImplementedError


def bm25_scores(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """BM25 score of every doc (tokenize both), idf = ln((N − n + 0.5)/(n + 0.5) + 1);
    each query term counted once."""
    raise NotImplementedError


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion: score(doc) = Σ 1/(k + rank), rank starting at 1. Return docs sorted
    by fused score (ties: smaller id first)."""
    raise NotImplementedError


def chunk(tokens: list[str], size: int, overlap: int) -> list[list[str]]:
    """Windows of `size` tokens starting every (size − overlap) tokens;
    the last chunk may be shorter;
    stop once a chunk reaches the end."""
    raise NotImplementedError


def recall_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    raise NotImplementedError


def mrr(all_ranked: list[list[int]], all_relevant: list[set[int]]) -> float:
    """Mean over queries of 1/rank of the first relevant result (0 if none)."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
@task("cosine top-k")
def _() -> None:
    d = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]])
    assert cosine_top_k(np.array([0.6, 0.8]), d, 2) == [2, 1]


@task("BM25 finds exact rare terms")
def _() -> None:
    s = bm25_scores("E-4471 quota", DOCS)
    assert int(np.argmax(s)) == 2
    s = bm25_scores("gaussian belief update", DOCS)
    assert set(np.argsort(s)[::-1][:2]) == {0, 4}
    assert bm25_scores("zebra", DOCS).max() == 0.0


@task("BM25 idf and saturation")
def _() -> None:
    docs = ["kalman kalman kalman", "kalman", "football"]
    s = bm25_scores("kalman", docs, k1=1.5, b=0.0)
    idf = math.log((3 - 2 + 0.5) / (2 + 0.5) + 1)
    close(s[1], idf * 1 * 2.5 / (1 + 1.5))
    close(s[0], idf * 3 * 2.5 / (3 + 1.5))
    assert s[0] < 3 * s[1]  # saturation: 3 mentions < 3× the score


@task("reciprocal rank fusion")
def _() -> None:
    assert rrf([[0, 1, 2], [2, 1, 0]]) == [0, 2, 1]  # 0 and 2 tie (1/61 + 1/63) just above 1
    assert rrf([[3, 1], [1, 3], [1, 2]])[0] == 1


@task("chunking with overlap")
def _() -> None:
    toks = [str(i) for i in range(10)]
    c = chunk(toks, 4, 1)
    assert c == [["0", "1", "2", "3"], ["3", "4", "5", "6"], ["6", "7", "8", "9"]]
    assert chunk(toks, 4, 0)[-1] == ["8", "9"]


@task("recall@k and MRR")
def _() -> None:
    close(recall_at_k([5, 2, 9, 1], {2, 1}, 2), 0.5)
    close(mrr([[4, 1], [7, 8, 2], [0, 3]], [{4}, {2}, {9}]), (1 + 1 / 3 + 0) / 3)


run(globals())
