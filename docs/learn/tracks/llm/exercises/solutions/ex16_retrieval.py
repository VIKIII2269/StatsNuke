"""Reference solutions for exercise L16."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9-]+", text.lower())


def cosine_top_k(query: np.ndarray, docs: np.ndarray, k: int) -> list[int]:
    sims = docs @ query / (np.linalg.norm(docs, axis=1) * np.linalg.norm(query))
    return [int(i) for i in np.argsort(-sims, kind="stable")[:k]]


def bm25_scores(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    toks = [tokenize(d) for d in docs]
    n_docs = len(docs)
    avgdl = sum(len(t) for t in toks) / n_docs
    counts = [Counter(t) for t in toks]
    scores = np.zeros(n_docs)
    for term in set(tokenize(query)):
        n_t = sum(term in c for c in counts)
        idf = math.log((n_docs - n_t + 0.5) / (n_t + 0.5) + 1)
        for i, c in enumerate(counts):
            f = c[term]
            if f:
                scores[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(toks[i]) / avgdl))
    return scores


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            score[doc] = score.get(doc, 0.0) + 1 / (k + rank)
    return sorted(score, key=lambda d: (-score[d], d))


def chunk(tokens: list[str], size: int, overlap: int) -> list[list[str]]:
    out, start = [], 0
    while True:
        out.append(tokens[start : start + size])
        if start + size >= len(tokens):
            return out
        start += size - overlap


def recall_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mrr(all_ranked: list[list[int]], all_relevant: list[set[int]]) -> float:
    total = 0.0
    for ranked, rel in zip(all_ranked, all_relevant, strict=True):
        total += next((1 / r for r, d in enumerate(ranked, 1) if d in rel), 0.0)
    return total / len(all_ranked)
