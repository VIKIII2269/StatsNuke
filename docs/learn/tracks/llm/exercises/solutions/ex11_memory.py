"""Reference solutions for exercise L11."""

from __future__ import annotations

import numpy as np


def to_bf16(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def model_state_bytes(n_params: float, zero_stage: int = 0, n_devices: int = 1) -> float:
    weights, grads, optim = 2.0, 2.0, 12.0
    if zero_stage >= 1:
        optim /= n_devices
    if zero_stage >= 2:
        grads /= n_devices
    if zero_stage >= 3:
        weights /= n_devices
    return n_params * (weights + grads + optim)


def training_days(
    n_params: float, n_tokens: float, n_devices: int, peak_flops: float, mfu: float
) -> float:
    return 6 * n_params * n_tokens / (n_devices * peak_flops * mfu) / 86400
