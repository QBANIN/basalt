"""Ternary quantizers: TQ1_0/TQ2_0 (ggml-quants.c @ pin 3cf03257)."""
from __future__ import annotations

import numpy as np

from quant_common import F, _EPS, _blocks, _f16, _h2, _ni, _ni1

# -------------------------------------------------------------------- TQ ----
def _lround(x):
    x = np.asarray(x, dtype=np.float32)
    return np.sign(x) * np.floor(np.abs(x) + F(0.5))


def tq1_0(x) -> bytes:
    b = _blocks(x, 256)
    out = np.empty((len(b), 54), np.uint8)
    for bi, blk in enumerate(b):
        amax = np.abs(blk).max(); d = _f16(amax)
        id_ = F(1) / amax if amax != 0 else F(0)
        xptr = 0
        # 32-byte groups of 5 trits (160 values)
        for j in range(0, 32, 32):
            for m in range(32):
                q = 0
                for n in range(5):
                    q = (q * 3 + _ni1(_lround(blk[xptr + m + n * 32] * id_)) + 1) & 0xFF
                out[bi, j + m] = ((q * 256 + 242) // 243) & 0xFF
            xptr += 160
        # 16-byte groups of 5 trits (80 values)
        for j in range(32, 48, 16):
            for m in range(16):
                q = 0
                for n in range(5):
                    q = (q * 3 + _ni1(_lround(blk[xptr + m + n * 16] * id_)) + 1) & 0xFF
                out[bi, j + m] = ((q * 256 + 242) // 243) & 0xFF
            xptr += 80
        for j in range(4):
            q = 0
            for m in range(4):
                q = (q * 3 + _ni1(_lround(blk[xptr + j + m * 4] * id_)) + 1) & 0xFF
            q = (q * 3) & 0xFF
            out[bi, 48 + j] = ((q * 256 + 242) // 243) & 0xFF
        out[bi, 52:54] = _h2(amax)
    return out.tobytes()


def dequant_tq1_0(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 54)
    pow3 = [1, 3, 9, 27, 81, 243]
    y = np.empty((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[52:54].view(np.float16)[0]); pos = 0
        for j in range(0, 32, 32):
            for n in range(5):
                for m in range(32):
                    q = (int(blk[j + m]) * pow3[n]) & 0xFF
                    y[bi, pos] = F(((q * 3) >> 8) - 1) * d; pos += 1
        for j in range(32, 48, 16):
            for n in range(5):
                for m in range(16):
                    q = (int(blk[j + m]) * pow3[n]) & 0xFF
                    y[bi, pos] = F(((q * 3) >> 8) - 1) * d; pos += 1
        for n in range(4):
            for j in range(4):
                q = (int(blk[48 + j]) * pow3[n]) & 0xFF
                y[bi, pos] = F(((q * 3) >> 8) - 1) * d; pos += 1
    return y


def tq2_0(x) -> bytes:
    b = _blocks(x, 256)
    out = np.empty((len(b), 66), np.uint8)
    for bi, blk in enumerate(b):
        d = _f16(np.abs(blk).max())
        out[bi, 64:66] = _h2(np.abs(blk).max())
        id_ = F(1) / np.abs(blk).max() if np.abs(blk).max() != 0 else F(0)
        for j in range(0, 64, 32):
            for m in range(32):
                q = 0
                for n in range(4):
                    q += (((_ni1(_lround(blk[j * 4 + m + n * 32] * id_)) + 1) & 3) << (2 * n))
                out[bi, j + m] = q
    return out.tobytes()


def dequant_tq2_0(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 66)
    y = np.empty((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[64:66].view(np.float16)[0]); pos = 0
        for j in range(0, 64, 32):
            for l in range(4):
                for m in range(32):
                    y[bi, pos] = F(((int(blk[j + m]) >> (2 * l)) & 3) - 1) * d; pos += 1
    return y


