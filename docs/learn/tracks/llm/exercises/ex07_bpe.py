"""Exercise L07: byte-pair encoding from scratch, on bytes.

Run: uv run python docs/learn/tracks/llm/exercises/ex07_bpe.py

Tokens are ints. Ids 0–255 are the raw bytes; each merge creates the next id (256, 257, …).
"""

from __future__ import annotations

from collections import Counter

from _check import run, task

CORPUS = "low lower lowest newer newest wider widest " * 20


# ------------------------------------------------------------------ your tasks
def pair_counts(ids: list[int]) -> Counter[tuple[int, int]]:
    """Counts of each adjacent pair (ids[i], ids[i+1])."""
    raise NotImplementedError


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair`, scanning left to right, by new_id."""
    raise NotImplementedError


def train_bpe(text: str, n_merges: int) -> dict[tuple[int, int], int]:
    """Start from text.encode('utf-8'); repeat n_merges times: merge the most frequent pair
    (ties: the pair that comes first in max(counts, key=counts.get) order is fine) into the next id.
    Return the merges in the order learned: {pair: new_id}."""
    raise NotImplementedError


def encode(text: str, merges: dict[tuple[int, int], int]) -> list[int]:
    """Bytes, then apply merges in the order they were learned (lowest new_id first)
    until none applies."""
    raise NotImplementedError


def decode(ids: list[int], merges: dict[tuple[int, int], int]) -> str:
    """Expand every id back to bytes (a merged id is the bytes of its two parts),
    then UTF-8 decode."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
@task("pair_counts")
def _() -> None:
    c = pair_counts([1, 2, 1, 2, 3])
    assert c[(1, 2)] == 2
    assert c[(2, 1)] == 1
    assert c[(2, 3)] == 1


@task("merge without overlaps")
def _() -> None:
    a = ord("a")
    assert merge([a, a, a, ord("b")], (a, a), 256) == [256, a, ord("b")]
    assert merge([1, 2, 3, 1, 2], (1, 2), 300) == [300, 3, 300]


@task("training shortens the corpus")
def _() -> None:
    merges = train_bpe(CORPUS, 20)
    assert len(merges) == 20
    assert sorted(merges.values()) == list(range(256, 276))
    assert len(encode(CORPUS, merges)) < 0.4 * len(CORPUS.encode())


@task("round trip, including unseen text and non-ASCII")
def _() -> None:
    merges = train_bpe(CORPUS, 30)
    for s in ["lowest newer", "completely unseen words!", "naïve café — 你好"]:
        assert decode(encode(s, merges), merges) == s, s


@task("frequent words become single tokens")
def _() -> None:
    merges = train_bpe(CORPUS, 40)
    assert len(encode("lowest", merges)) <= 2


run(globals())
