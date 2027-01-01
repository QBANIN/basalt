"""Legacy quantizers: Q1_0/Q4_0/Q4_1/Q5_0/Q5_1 (ggml-quants.c @ pin 3cf03257)."""
from __future__ import annotations

import numpy as np

from quant_common import F, _EPS, _blocks, _f16, _h2, _ni, _ni1

# ---------------------------------------------------------------- legacy ----
def _signed_max(a):
    """(value with largest |v|, first such) per row, ggml's amax/max scan."""
    idx = np.argmax(np.abs(a), axis=1)
    return a[np.arange(a.shape[0]), idx]


def q1_0(x) -> bytes:
    """Q1_0: fp16 d = mean|x| over 128, one sign bit per value (>= 0 -> 1)."""
    b = _blocks(x, 128)
    out = np.empty((b.shape[0], 18), np.uint8)
    sum_abs = np.zeros(b.shape[0], F)
    for j in range(128):
        sum_abs += np.abs(b[:, j])
    out[:, :2] = _h2(sum_abs / F(128))
    bits = (b >= 0).astype(np.uint8)
    packed = np.zeros((b.shape[0], 16), np.uint8)
    for j in range(128):
        packed[:, j // 8] |= bits[:, j] << np.uint8(j % 8)
    out[:, 2:] = packed
    return out.tobytes()


def _pack_nibble_half(a, b):
    return (a & 15) | ((b & 15) << np.uint8(4))


def q4_0(x) -> bytes:
    """Q4_0: fp16 d = signed-max/-8, codes (int8)(x*id + 8.5) clamped above at 15."""
    b = _blocks(x, 32)
    mx = _signed_max(b)
    d_f = mx / F(-8)
    d = _f16(d_f)
    id_ = np.where(d_f != 0, F(1) / np.where(d_f != 0, d_f, F(1)), F(0))
    v0 = np.minimum((b[:, :16] * id_[:, None] + F(8.5)).astype(np.int32), 15).astype(np.uint8)
    v1 = np.minimum((b[:, 16:] * id_[:, None] + F(8.5)).astype(np.int32), 15).astype(np.uint8)
    out = np.empty((b.shape[0], 18), np.uint8)
    out[:, :2] = _h2(d)
    out[:, 2:] = _pack_nibble_half(v0, v1)
    return out.tobytes()


def q4_1(x) -> bytes:
    """Q4_1: fp16 d = (max-min)/15, m = min; codes (uint8)(x*id - min*id + 0.5)."""
    b = _blocks(x, 32)
    mn, mx = b.min(axis=1), b.max(axis=1)
    d_f = (mx - mn) / F(15)
    d = _f16(d_f)
    id_ = np.where(d_f != 0, F(1) / np.where(d_f != 0, d_f, F(1)), F(0))
    out = np.empty((b.shape[0], 20), np.uint8)
    out[:, :2] = _h2(d)
    out[:, 2:4] = _h2(mn)
    v0 = ((b[:, :16] - mn[:, None]) * id_[:, None] + F(0.5)).astype(np.uint8)
    v1 = ((b[:, 16:] - mn[:, None]) * id_[:, None] + F(0.5)).astype(np.uint8)
    out[:, 4:] = _pack_nibble_half(v0, v1)
    return out.tobytes()


def _q5(x, with_min):
    b = _blocks(x, 32)
    out = np.empty((b.shape[0], 24 if with_min else 22), np.uint8)
    if with_min:
        mn, mx = b.min(axis=1), b.max(axis=1)
        d_f = (mx - mn) / F(31)
        base = mn
    else:
        mx = _signed_max(b)
        d_f = mx / F(-16)
        base = np.zeros(len(b), F)
    d = _f16(d_f)
    id_ = np.where(d_f != 0, F(1) / np.where(d_f != 0, d_f, F(1)), F(0))
    off = F(16.5) if not with_min else F(0.5)
    v0 = ((b[:, :16] - base[:, None]) * id_[:, None] + off).astype(np.uint8)
    v1 = ((b[:, 16:] - base[:, None]) * id_[:, None] + off).astype(np.uint8)
    if not with_min:
        v0 = np.minimum(v0.astype(np.int32), 31).astype(np.uint8)
        v1 = np.minimum(v1.astype(np.int32), 31).astype(np.uint8)
    qh = np.bitwise_or.reduce(((v0 >> 4).astype(np.uint32) << np.arange(16, dtype=np.uint32)[None, :]), axis=1)
    qh |= np.bitwise_or.reduce(((v1 >> 4).astype(np.uint32) << (np.arange(16, dtype=np.uint32)[None, :] + 16)), axis=1)
    if with_min:
        out[:, :2] = _h2(d)
        out[:, 2:4] = _h2(mn)
        out[:, 4:8] = qh.view(np.uint8).reshape(-1, 4)
        out[:, 8:] = _pack_nibble_half(v0, v1)
    else:
        out[:, :2] = _h2(d)
        out[:, 2:6] = qh.view(np.uint8).reshape(-1, 4)
        out[:, 6:] = _pack_nibble_half(v0, v1)
    return out.tobytes()


def q5_0(x) -> bytes:
    return _q5(x, with_min=False)


def q5_1(x) -> bytes:
    return _q5(x, with_min=True)




# Names the quant_new.py family (merged from main) imports via `import *`.
from quant.legacy import dequant_q1_0 as dequantize_q1_0, dequant_q4_0 as dequantize_q4_0, \
    dequant_q4_1 as dequantize_q4_1, dequant_q5_0 as dequantize_q5_0, \
    dequant_q5_1 as dequantize_q5_1
__all__ = [n for n in list(globals()) if not n.startswith('__')]
