"""Reference solutions for exercise L07."""

from __future__ import annotations

from collections import Counter
from itertools import pairwise


def pair_counts(ids: list[int]) -> Counter[tuple[int, int]]:
    return Counter(pairwise(ids))


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(text: str, n_merges: int) -> dict[tuple[int, int], int]:
    ids = list(text.encode("utf-8"))
    merges: dict[tuple[int, int], int] = {}
    for k in range(n_merges):
        counts = pair_counts(ids)
        if not counts:
            break
        best = max(counts, key=lambda p: counts[p])
        merges[best] = 256 + k
        ids = merge(ids, best, 256 + k)
    return merges


def encode(text: str, merges: dict[tuple[int, int], int]) -> list[int]:
    ids = list(text.encode("utf-8"))
    while len(ids) > 1:
        counts = pair_counts(ids)
        pair = min(counts, key=lambda p: merges.get(p, 10**9))
        if pair not in merges:
            break
        ids = merge(ids, pair, merges[pair])
    return ids


def decode(ids: list[int], merges: dict[tuple[int, int], int]) -> str:
    vocab = {i: bytes([i]) for i in range(256)}
    for (a, b), new in sorted(merges.items(), key=lambda kv: kv[1]):
        vocab[new] = vocab[a] + vocab[b]
    return b"".join(vocab[i] for i in ids).decode("utf-8")
