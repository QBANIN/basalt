"""Shared float32 helpers for the quant_* modules (transcribed from ggml-quants.c @ pin 3cf03257)."""
from __future__ import annotations

import numpy as np

F = np.float32
_EPS = F(1e-15)


def _f16(x) -> np.float32:
    return np.float32(np.float16(x))


def _h2(x):
    """fp16 value as 2 raw bytes (scalar or array)."""
    return np.atleast_1d(np.asarray(x, np.float16)).view(np.uint8).reshape(-1, 2)


def _ni(x):
    """ggml nearest_int: magic-number round (round-half-to-even, float32)."""
    x = np.asarray(x, dtype=np.float32) + F(12582912.0)
    return (x.view(np.int32) & 0x7FFFFF) - 0x400000


def _ni1(x) -> int:
    return int(_ni(np.float32(x)))


def _blocks(x, n):
    a = np.asarray(x, dtype=np.float32)
    if a.size % n:
        raise ValueError(f"length {a.size} is not a multiple of block size {n}")
    return a.reshape(-1, n)


