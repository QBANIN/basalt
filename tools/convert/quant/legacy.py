"""Legacy 32/128-value blocks — transcribed from ggml/src/ggml-quants.c @ llama.cpp pin 3cf03257."""

from __future__ import annotations

import numpy as np
from .common import _blocks, _f16le, _f32


def q1_0(x: np.ndarray) -> bytes:
    """Q1_0: blocks of 128, fp16 d = mean|x|, one sign bit per value (1 = x >= 0)."""
    b = np.asarray(x, dtype=np.float32).reshape(-1, 128)
    if b.size == 0:
        return b""
    d = (np.abs(b).sum(axis=1, dtype=np.float32) / np.float32(128.0)).astype(np.float16)
    bits = (b >= np.float32(0.0)).astype(np.uint8)
    # byte j holds values 8*j .. 8*j+7, low bit first
    packed = np.zeros((b.shape[0], 16), dtype=np.uint8)
    for j in range(16):
        chunk = bits[:, 8 * j:8 * j + 8]
        packed[:, j] = chunk[:, 0] | (chunk[:, 1] << 1) | (chunk[:, 2] << 2) | (chunk[:, 3] << 3) \
            | (chunk[:, 4] << 4) | (chunk[:, 5] << 5) | (chunk[:, 6] << 6) | (chunk[:, 7] << 7)
    out = np.empty((b.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def _legacy_4bit(x, *, bits, offset):
    """Shared q4_0/q5_0 shape: signed-max scale, (int8)(x*id + offset) clipped."""
    b = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    if b.size == 0:
        return b""
    amax_idx = np.abs(b).argmax(axis=1)
    signed_max = b[np.arange(b.shape[0]), amax_idx]
    d_f = signed_max / _f32(-(1 << (bits - 1)))
    d = d_f.astype(np.float16)
    idv = np.where(d_f != 0, _f32(1.0) / np.where(d_f != 0, d_f, _f32(1.0)), _f32(0.0))
    xi = (b * idv[:, None] + _f32(offset)).astype(np.int32)
    xi = np.minimum(xi, (1 << bits) - 1).astype(np.int8).astype(np.uint8)
    out = np.empty((b.shape[0], 2 + 16), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = xi[:, :16] | (xi[:, 16:] << 4)
    return out.tobytes()


def q4_0(x: np.ndarray) -> bytes:
    """Q4_0: blocks of 32, fp16 d = signed-max/-8, 4-bit codes offset by 8."""
    return _legacy_4bit(x, bits=4, offset=8.5)


def q5_0(x: np.ndarray) -> bytes:
    """Q5_0: blocks of 32, fp16 d = signed-max/-16, 5-bit codes, high bits in qh[4]."""
    b = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    if b.size == 0:
        return b""
    amax_idx = np.abs(b).argmax(axis=1)
    signed_max = b[np.arange(b.shape[0]), amax_idx]
    d_f = signed_max / _f32(-16.0)
    d = d_f.astype(np.float16)
    idv = np.where(d_f != 0, _f32(1.0) / np.where(d_f != 0, d_f, _f32(1.0)), _f32(0.0))
    xi = np.minimum((b * idv[:, None] + _f32(16.5)).astype(np.int32), 31).astype(np.int8).astype(np.uint8)
    out = np.empty((b.shape[0], 22), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 6:22] = (xi[:, :16] & 0xF) | ((xi[:, 16:] & 0xF) << 4)
    # qh bit j = high bit of value j, bit j + 16 = high bit of value 16 + j
    bits = (xi >> 4).astype(np.uint8)
    qh_arr = np.zeros((b.shape[0], 4), dtype=np.uint8)
    for j in range(32):
        qh_arr[:, j >> 3] |= ((bits[:, j] & 1) << (j & 7))
    out[:, 2:6] = qh_arr.reshape(-1, 4)
    return out.tobytes()


def _legacy_1bit(x, *, bits):
    """Shared q4_1/q5_1 shape: min/max scale, codes offset by min."""
    b = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    if b.size == 0:
        return b""
    mn = b.min(axis=1)
    mx = b.max(axis=1)
    d_f = (mx - mn) / _f32((1 << bits) - 1)
    d = d_f.astype(np.float16)
    m = mn.astype(np.float16)
    idv = np.where(d_f != 0, _f32(1.0) / np.where(d_f != 0, d_f, _f32(1.0)), _f32(0.0))
    v = (b - mn[:, None]) * idv[:, None] + _f32(0.5)
    if bits == 4:
        xi = np.minimum(v.astype(np.int32), 15).astype(np.int8).astype(np.uint8)
    else:
        xi = v.astype(np.int32).astype(np.uint8)
    out = np.empty((b.shape[0], 4 + 16), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = m.view(np.uint8).reshape(-1, 2)
    out[:, 4:] = (xi[:, :16] & 0xF) | ((xi[:, 16:] & 0xF) << 4)
    if bits == 5:
        bits_hi = (xi >> 4).astype(np.uint8)
        qh_arr = np.zeros((b.shape[0], 4), dtype=np.uint8)
        for j in range(32):
            qh_arr[:, j >> 3] |= ((bits_hi[:, j] & 1) << (j & 7))
        # qh sits between m and qs in block_q5_1
        out2 = np.empty((b.shape[0], 24), dtype=np.uint8)
        out2[:, :4] = out[:, :4]
        out2[:, 4:8] = qh_arr
        out2[:, 8:] = out[:, 4:]
        return out2.tobytes()
    return out.tobytes()


def q4_1(x: np.ndarray) -> bytes:
    """Q4_1: blocks of 32, fp16 d and m, 4-bit codes."""
    return _legacy_1bit(x, bits=4)


def q5_1(x: np.ndarray) -> bytes:
    """Q5_1: blocks of 32, fp16 d and m, 5-bit codes, high bits in qh[4]."""
    return _legacy_1bit(x, bits=5)


# ---- K-quants --------------------------------------------------------------

def dequant_q1_0(data: bytes) -> np.ndarray:
    b = _blocks(data, 18)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    bits = ((b[:, 2:, None] >> np.arange(8, dtype=np.uint8)[None, None, :]) & 1)
    vals = np.where(bits.astype(bool), d[:, None, None], -d[:, None, None])
    return vals.reshape(-1)


def dequant_q2_0(data: bytes) -> np.ndarray:
    b = _blocks(data, 18)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    codes = ((b[:, 2:, None] >> (np.arange(4, dtype=np.uint8)[None, None, :] * 2)) & 3).astype(np.int32)
    return ((codes - 1).reshape(-1) * np.repeat(d, 64))


def dequant_q4_0(data: bytes) -> np.ndarray:
    b = _blocks(data, 18)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    lo = (b[:, 2:] & 0xF).astype(np.int32) - 8
    hi = (b[:, 2:] >> 4).astype(np.int32) - 8
    out = np.empty((b.shape[0], 32), dtype=np.float32)
    out[:, :16] = lo * d[:, None]
    out[:, 16:] = hi * d[:, None]
    return out.reshape(-1)


def dequant_q4_1(data: bytes) -> np.ndarray:
    b = _blocks(data, 20)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    m = b[:, 2:4].view(np.float16)[:, 0].astype(np.float32)
    lo = (b[:, 4:] & 0xF).astype(np.float32)
    hi = (b[:, 4:] >> 4).astype(np.float32)
    out = np.empty((b.shape[0], 32), dtype=np.float32)
    out[:, :16] = lo * d[:, None] + m[:, None]
    out[:, 16:] = hi * d[:, None] + m[:, None]
    return out.reshape(-1)


def _dequant_q5(x, with_min):
    if with_min:
        b = _blocks(x, 24)
        d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
        m = b[:, 2:4].view(np.float16)[:, 0].astype(np.float32)
        qh = b[:, 4:8].view(np.uint32)[:, 0]
        qs = b[:, 8:]
    else:
        b = _blocks(x, 22)
        d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
        m = np.zeros_like(d)
        qh = b[:, 2:6].view(np.uint32)[:, 0]
        qs = b[:, 6:]
    hi_bit = (((qh[:, None] >> np.arange(32)) & 1) << 4).astype(np.uint8)
    lo = (qs & 0xF) | hi_bit[:, :16]
    hi = (qs >> 4) | hi_bit[:, 16:]
    out = np.empty((b.shape[0], 32), dtype=np.float32)
    if with_min:
        out[:, :16] = lo.astype(np.float32) * d[:, None] + m[:, None]
        out[:, 16:] = hi.astype(np.float32) * d[:, None] + m[:, None]
    else:
        out[:, :16] = (lo.astype(np.int32) - 16) * d[:, None]
        out[:, 16:] = (hi.astype(np.int32) - 16) * d[:, None]
    return out.reshape(-1)


def dequant_q5_0(data: bytes) -> np.ndarray:
    return _dequant_q5(data, with_min=False)


def dequant_q5_1(data: bytes) -> np.ndarray:
    return _dequant_q5(data, with_min=True)
