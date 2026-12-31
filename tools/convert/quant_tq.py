"""Split from quant_new.py (ggml-quants.c @ pin 3cf03257)."""
import numpy as np
from quant_helpers import *  # noqa: F401,F403
def tq1_0(x):
    b = _blocks(x, 256, "TQ1_0")
    nb = b.shape[0]
    out = np.empty((nb, 54), dtype=np.uint8)
    for i, row in enumerate(b):
        amax = np.abs(row).max()
        d = _f16(amax)
        idv = F(1) / amax if amax else F(0)
        xi = np.clip(np.round(row * idv).astype(np.int32) + 1, 0, 2)  # lroundf
        # first 32 bytes: 5 trits per byte from x[m + n*32], n=0..4
        qs = np.zeros(48, dtype=np.uint8)
        for m in range(32):
            q = 0
            for n in range(5):
                q = q * 3 + int(xi[m + n * 32])
            qs[m] = (q * 256 + 242) // 243
        for m in range(16):
            q = 0
            for n in range(5):
                q = q * 3 + int(xi[160 + m + n * 16])
            qs[32 + m] = (q * 256 + 242) // 243
        qh = np.zeros(4, dtype=np.uint8)
        for j in range(4):
            q = 0
            for m in range(4):
                q = q * 3 + int(xi[240 + j + m * 4])
            q *= 3
            qh[j] = (q * 256 + 242) // 243
        out[i, :48] = qs
        out[i, 48:52] = qh
        out[i, 52:54] = np.array([d], dtype=np.float16).view(np.uint8)
    return out.reshape(-1)


def dequantize_tq1_0(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 54)
    out = np.empty((b.shape[0], 256), dtype=F)
    pow3 = [1, 3, 9, 27, 81]
    for i, blk in enumerate(b):
        d = float(blk[52:54].copy().view(np.float16)[0])
        pos = 0
        for n in range(5):
            for m in range(32):
                q = (int(blk[m]) * pow3[n]) & 0xFF
                out[i, pos] = ((q * 3) >> 8) - 1
                pos += 1
        for n in range(5):
            for m in range(16):
                q = (int(blk[32 + m]) * pow3[n]) & 0xFF
                out[i, pos] = ((q * 3) >> 8) - 1
                pos += 1
        for n in range(4):
            for j in range(4):
                q = (int(blk[48 + j]) * pow3[n]) & 0xFF
                out[i, pos] = ((q * 3) >> 8) - 1
                pos += 1
        out[i] *= d
    return out.reshape(-1)


def tq2_0(x):
    b = _blocks(x, 256, "TQ2_0")
    nb = b.shape[0]
    out = np.empty((nb, 66), dtype=np.uint8)
    for i, row in enumerate(b):
        amax = np.abs(row).max()
        d = _f16(amax)
        idv = F(1) / amax if amax else F(0)
        xi = np.round(row * idv).astype(np.int32) + 1
        qs = np.zeros(64, dtype=np.uint8)
        for m in range(32):
            q = 0
            for n in range(4):
                q |= (int(xi[m + n * 32]) & 3) << (2 * n)
            qs[m] = q
        for m in range(32):
            q = 0
            for n in range(4):
                q |= (int(xi[128 + m + n * 32]) & 3) << (2 * n)
            qs[32 + m] = q
        out[i, :64] = qs
        out[i, 64:66] = np.array([d], dtype=np.float16).view(np.uint8)
    return out.reshape(-1)


def dequantize_tq2_0(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 66)
    out = np.empty((b.shape[0], 256), dtype=F)
    for i, blk in enumerate(b):
        d = float(blk[64:66].copy().view(np.float16)[0])
        pos = 0
        for j in range(0, 64, 32):
            for l in range(4):
                for m in range(32):
                    out[i, pos] = int((int(blk[j + m]) >> (2 * l)) & 3) - 1
                    pos += 1
        out[i] *= d
    return out.reshape(-1)

__all__ = [n for n in list(globals()) if not n.startswith('__')]
