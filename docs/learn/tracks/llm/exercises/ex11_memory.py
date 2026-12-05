"""Exercise L11: bf16 rounding, training memory with ZeRO, and training time from FLOPs.

Run: uv run python docs/learn/tracks/llm/exercises/ex11_memory.py
"""

from __future__ import annotations

import numpy as np
from _check import close, run, task

# ------------------------------------------------------------------ demo
x = np.float32(1.0)
print(f"fp32 spacing at 1.0: {np.spacing(x):.3e};  fp16 max: {np.finfo(np.float16).max}")


# ------------------------------------------------------------------ your tasks
def to_bf16(x: np.ndarray) -> np.ndarray:
    """Round float32 values to the nearest bfloat16 (round half to even), returned as float32.
    Hint: view as uint32; bf16 keeps the top 16 bits. Add 0x7FFF + (bit 16 of the value), then
    clear the low 16 bits. (Ignore NaN.)"""
    raise NotImplementedError


def model_state_bytes(n_params: float, zero_stage: int = 0, n_devices: int = 1) -> float:
    """Per-device bytes for mixed-precision Adam: 2 (bf16 weights) + 2 (grads) + 12 (fp32 master,
    m, v) per parameter. ZeRO-1 shards the 12, ZeRO-2 also the grads, ZeRO-3 also the weights,
    each across n_devices."""
    raise NotImplementedError


def training_days(
    n_params: float, n_tokens: float, n_devices: int, peak_flops: float, mfu: float
) -> float:
    """Days to do 6·N·D FLOPs at n_devices × peak × MFU."""
    raise NotImplementedError


# ------------------------------------------------------------------ checks
@task("bf16 rounding")
def _() -> None:
    v = np.array([1.0, 1.0 + 2**-8, 1.0 + 3 * 2**-9, 3.14159, -2.5, 1e-3], dtype=np.float32)
    got = to_bf16(v)
    assert got.dtype == np.float32
    close(got[:3], [1.0, 1.0, 1.0 + 2**-7])  # half-way 1+2⁻⁸ rounds to even (down)
    close(got[3], 3.140625)
    close(got[4], -2.5)
    assert abs(got[5] - 1e-3) / 1e-3 < 2**-8


@task("tiny updates vanish in bf16")
def _() -> None:
    w = np.array([1.0], dtype=np.float32)
    assert to_bf16(w + np.float32(1e-4))[0] == 1.0
    assert (w + np.float32(1e-4))[0] != 1.0  # fp32 keeps it


@task("model state memory")
def _() -> None:
    close(model_state_bytes(13e9), 208e9)
    close(model_state_bytes(13e9, 1, 16), (4 + 12 / 16) * 13e9)
    close(model_state_bytes(13e9, 2, 16), (2 + 14 / 16) * 13e9)
    close(model_state_bytes(13e9, 3, 16), 13e9)


@task("training time")
def _() -> None:
    close(training_days(7e9, 2e12, 1024, 1e15, 0.4), 8.4e22 / (1024 * 1e15 * 0.4) / 86400)


run(globals())
