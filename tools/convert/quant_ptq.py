"""Split from quant_new.py (ggml-quants.c @ pin 3cf03257)."""
import numpy as np
from quant_helpers import *  # noqa: F401,F403
def ptq1_0(x):
    b = _blocks(x, 128, "PTQ1_0")
    out = np.zeros((b.shape[0], 28), dtype=np.uint8)
    for i, row in enumerate(b):
        amax = float(np.max(np.abs(np.asarray(row, dtype=F)))) if row.size else 0.0
        d = np.array([F(amax)], dtype=np.float16)
        idv = F(1) / F(amax) if amax else F(0)
        xi = np.clip(np.round(np.asarray(row, dtype=F) * idv).astype(np.int32) + 1, 0, 2)
        j = 0; pos = 0
        out[i, :24] = 0
        for c in (32, 16, 8):
            while j + c <= 24:
                for m in range(c):
                    q = 0
                    for n in range(5):
                        q = q * 3 + int(xi[pos + m + n * c])
                    out[i, j + m] = (q * 256 + 242) // 243
                j += c; pos += 5 * c

        for h in range(2):
            q = 0
            for m in range(4):
                q = q * 3 + int(xi[pos + h + m * 2])
            q *= 3
            out[i, 24 + h] = (q * 256 + 242) // 243
        out[i, 26:28] = d.view(np.uint8)
    return out.reshape(-1)


def dequantize_ptq1_0(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 28)
    out = np.empty((b.shape[0], 128), dtype=F)
    pow3 = [1, 3, 9, 27, 81, 243]
    for i, blk in enumerate(b):
        d = float(blk[26:28].copy().view(np.float16)[0])
        pos = 0; j = 0
        for c in (32, 16, 8):
            while j + c <= 24:
                for n in range(5):
                    for m in range(c):
                        q = (int(blk[j + m]) * pow3[n]) & 0xFF
                        out[i, pos] = ((q * 3) >> 8) - 1
                        pos += 1
                j += c
        for n in range(4):
            for h in range(2):
                q = (int(blk[24 + h]) * pow3[n]) & 0xFF
                out[i, pos] = ((q * 3) >> 8) - 1
                pos += 1
        out[i] *= d
    return out.reshape(-1)

__all__ = [n for n in list(globals()) if not n.startswith('__')]
