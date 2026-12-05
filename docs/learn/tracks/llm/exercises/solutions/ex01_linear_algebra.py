"""Reference solutions for exercise L01."""

from __future__ import annotations

import numpy as np


def dot(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("lengths differ")
    total = 0.0
    for x, y in zip(a, b, strict=True):
        total += x * y
    return total


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def project(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a @ b) / (b @ b) * b


def matmul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    n = len(A[0])
    if n != len(B):
        raise ValueError("inner dimensions differ")
    p = len(B[0])
    return [[sum(row[j] * B[j][k] for j in range(n)) for k in range(p)] for row in A]


def matmul_shape(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    if a[-1] != b[0]:
        raise ValueError(f"{a} @ {b}: {a[-1]} != {b[0]}")
    return (*a[:-1], b[1])


def matmul_flops(m: int, n: int, p: int) -> int:
    return 2 * m * n * p
