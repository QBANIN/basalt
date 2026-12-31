"""Ternary TQ1_0/TQ2_0 — transcribed from ggml/src/ggml-quants.c @ llama.cpp pin 3cf03257."""

from __future__ import annotations

import numpy as np
from .common import _blocks, _f16le


def _pow3_trit(x, idv):
    """lroundf(x * id) + 1 clamped to [0, 2] (lroundf rounds half away)."""
    v = x * idv
    return np.clip(np.copysign(np.floor(np.abs(v) + np.float32(0.5)), v) + 1, 0, 2).astype(np.int32)


def tq1_0(x: np.ndarray) -> bytes:
    """TQ1_0: blocks of 256, ternary values packed 5 per byte (base-3, ceil to byte)."""
    arr = np.asarray(x, dtype=np.float32)
    nb = arr.size // 256
    out = np.zeros((nb, 54), dtype=np.uint8)
    for i in range(nb):
        blk = arr[i * 256:(i + 1) * 256]
        amax = float(np.abs(blk).max()) if blk.size else 0.0
        idv = np.float32(1.0 / amax) if amax else np.float32(0.0)
        out[i, 52:54] = np.asarray(_f16le(amax))
        # 32 bytes: groups of 32 strided by 5
        for m in range(32):
            v = 0
            for n in range(5):
                v = v * 3 + int(_pow3_trit(blk[m + n * 32], idv))
            out[i, m] = ((v * 256 + 242) // 243) & 0xFF
        # 16 bytes: groups of 16 strided by 5
        for m in range(16):
            v = 0
            for n in range(5):
                v = v * 3 + int(_pow3_trit(blk[160 + m + n * 16], idv))
            out[i, 32 + m] = ((v * 256 + 242) // 243) & 0xFF
        # qh: 4 bytes, 4 elements each
        for j in range(4):
            v = 0
            for m in range(4):
                v = v * 3 + int(_pow3_trit(blk[240 + j + m * 4], idv))
            v *= 3
            out[i, 48 + j] = ((v * 256 + 242) // 243) & 0xFF
    return out.tobytes()


def tq2_0(x: np.ndarray) -> bytes:
    """TQ2_0: blocks of 256, ternary values packed 4 per byte (2 bits each)."""
    arr = np.asarray(x, dtype=np.float32)
    nb = arr.size // 256
    out = np.zeros((nb, 66), dtype=np.uint8)
    for i in range(nb):
        blk = arr[i * 256:(i + 1) * 256]
        amax = float(np.abs(blk).max()) if blk.size else 0.0
        idv = np.float32(1.0 / amax) if amax else np.float32(0.0)
        out[i, 64:66] = np.asarray(_f16le(amax))
        for chunk in range(2):
            base = chunk * 128
            for m in range(32):
                q = 0
                for n in range(4):
                    q += (int(_pow3_trit(blk[base + m + n * 32], idv)) & 3) << (2 * n)
                out[i, chunk * 32 + m] = q
    return out.tobytes()

# ---- i-quants ---------------------------------------------------------------
# Grids/maps/neighbours are built exactly as ggml_quantize_init() does
# (iq2xs_init_impl / iq3xs_init_impl): grid entries are packed 2-bit (IQ2/IQ1)
# or 3-bit (IQ3) patterns expanded to signed values 2*l+1; kmap maps a pattern
# to its grid index or -1, and kneighbors lists the nwant nearest distinct
# squared distances. quant_weights=None means all-ones (no imatrix).

try:
    from iq_grids_data import (kgrid_1bit_2048, kgrid_2bit_1024, kgrid_2bit_256,
                               kgrid_2bit_512, kgrid_256, kgrid_512)
except ImportError:  # package-style import
    from tools.convert.iq_grids_data import (kgrid_1bit_2048, kgrid_2bit_1024,  # noqa: F401
                                             kgrid_2bit_256, kgrid_2bit_512,  # noqa: F401
                                             kgrid_256, kgrid_512)  # noqa: F401

def dequant_tq1_0(data: bytes) -> np.ndarray:
    b = _blocks(data, 54)
    d = b[:, 52:54].view(np.float16)[:, 0].astype(np.float32)
    pow3 = [1, 3, 9, 27, 81]
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    pos = 0
    for chunk in (b[:, :32], b[:, 32:48]):
        for n in range(5):
            xi = ((chunk.astype(np.uint16) * np.uint16(pow3[n])).astype(np.uint8).astype(np.uint16) * np.uint16(3) >> np.uint16(8)).astype(np.float32) - 1.0
            out[:, pos:pos + chunk.shape[1]] = xi * d[:, None]
            pos += chunk.shape[1]
    for n in range(4):
        xi = ((b[:, 48:52].astype(np.uint16) * np.uint16(pow3[n])).astype(np.uint8).astype(np.uint16) * np.uint16(3) >> np.uint16(8)).astype(np.float32) - 1.0
        out[:, pos:pos + 4] = xi * d[:, None]
        pos += 4
    return out.reshape(-1)


def dequant_tq2_0(data: bytes) -> np.ndarray:
    b = _blocks(data, 66)
    d = b[:, 64:66].view(np.float16)[:, 0].astype(np.float32)
    qs = b[:, :64].reshape(-1, 2, 32)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    pos = 0
    for chunk in range(2):
        for l in range(4):
            codes = ((qs[:, chunk] >> (2 * l)) & 3).astype(np.float32) - 1.0
            out[:, pos:pos + 32] = codes * d[:, None]
            pos += 32
    return out.reshape(-1)
