"""Exercise L01: dot products, cosine, projection, matmul from loops, shapes and FLOPs.

Run: uv run python docs/learn/tracks/llm/exercises/ex01_linear_algebra.py
"""

from __future__ import annotations

import numpy as np
from _check import close, run, task

# ------------------------------------------------------------------ demo
rng = np.random.default_rng(0)
for d in (2, 64, 4096):
    a, b = rng.normal(size=(2, d))
    cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    print(f"d = {d:>4}: cosine of two random vectors {cos:+.3f}  (1/√d = {1 / np.sqrt(d):.3f})")


# ------------------------------------------------------------------ your tasks
def dot(a: list[float], b: list[float]) -> float:
    """Σ aᵢ bᵢ with a plain loop (no numpy). Raise ValueError if lengths differ."""
    raise NotImplementedError


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """a·b / (‖a‖ ‖b‖)."""
    raise NotImplementedError


def project(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The component of a along b: (a·b / ‖b‖²) b."""
    raise NotImplementedError


def matmul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    """C = AB with three nested loops. Raise ValueError if inner dimensions differ."""
    raise NotImplementedError


def matmul_shape(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    """Shape of a @ b for a with ≥ 2 dims and b 2-D (m, p): a's last dim must equal m;
    the result keeps a's leading dims and ends with p. Raise ValueError on mismatch."""
    raise NotImplementedError


def matmul_flops(m: int, n: int, p: int) -> int:
    """FLOPs for an (m × n) @ (n × p) product: one multiply and one add per term."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
@task("dot")
def _() -> None:
    close(dot([3, 1, 2], [1, 4, -1]), 5)
    try:
        dot([1, 2], [1])
    except ValueError:
        return
    raise AssertionError("expected ValueError for different lengths")


@task("cosine")
def _() -> None:
    close(cosine(np.array([3.0, 1]), np.array([1.0, 2])), 5 / np.sqrt(50))
    close(cosine(np.array([1.0, 0]), np.array([0.0, 2])), 0)


@task("project")
def _() -> None:
    close(project(np.array([2.0, 2]), np.array([1.0, 0])), [2, 0])
    close(project(np.array([3.0, 1]), np.array([1.0, 2])), [1, 2])


@task("matmul")
def _() -> None:
    A = rng.normal(size=(3, 4)).tolist()
    B = rng.normal(size=(4, 2)).tolist()
    close(matmul(A, B), np.array(A) @ np.array(B))
    try:
        matmul(A, A)
    except ValueError:
        return
    raise AssertionError("expected ValueError for (3,4)@(3,4)")


@task("matmul_shape")
def _() -> None:
    assert matmul_shape((8, 128, 512), (512, 2048)) == (8, 128, 2048)
    assert matmul_shape((5, 3), (3, 7)) == (5, 7)
    try:
        matmul_shape((5, 3), (4, 7))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


@task("matmul_flops")
def _() -> None:
    assert matmul_flops(64, 256, 128) == 4_194_304
    assert matmul_flops(1, 4096, 4096) == 2 * 4096 * 4096


run(globals())
