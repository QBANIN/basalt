"""Split from quant_new.py (ggml-quants.c @ pin 3cf03257)."""
import numpy as np
from quant_helpers import *  # noqa: F401,F403
from quant_iq_common import *  # noqa: F401,F403
from quant_iq2 import *  # noqa: F401,F403
def _dequant_iq2(data, block, kind):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, block)
    out = np.empty((b.shape[0], 256), dtype=F)
    if kind == "xxs":
        grid = _grid_bytes(IQ2XXS_GRID, 8)
        for i, blk in enumerate(b):
            d = float(blk[:2].copy().view(np.float16)[0])
            pos = 0
            for ib in range(8):
                aux32 = blk[2 + 8 * ib:2 + 8 * ib + 8].copy().view(np.uint32)
                db = d * (0.5 + (int(aux32[1]) >> 28)) * 0.25
                for l in range(4):
                    sgn = KSIGNS_IQ2XS[(int(aux32[1]) >> (7 * l)) & 127]
                    g = grid[int(blk[2 + 8 * ib + l])]
                    for j in range(8):
                        out[i, pos + j] = db * g[j] * (-1 if sgn & KMASK_IQ2XS[j] else 1)
                    pos += 8
    elif kind == "xs":
        grid = _grid_bytes(IQ2XS_GRID, 8)
        for i, blk in enumerate(b):
            d = float(blk[:2].copy().view(np.float16)[0])
            pos = 0
            for ib in range(8):
                sc = blk[66 + ib]
                for half in range(2):
                    db = d * (0.5 + (sc & 0xf if half == 0 else sc >> 4)) * 0.25
                    for l in range(2 * half, 2 * half + 2):
                        word = int.from_bytes(blk[2 + 8 * ib + 2 * l:2 + 8 * ib + 2 * l + 2], 'little')
                        sgn = KSIGNS_IQ2XS[word >> 9]
                        g = grid[word & 511]
                        for j in range(8):
                            out[i, pos + j] = db * g[j] * (-1 if sgn & KMASK_IQ2XS[j] else 1)
                        pos += 8
    else:  # IQ2_S
        grid = _grid_bytes(IQ2S_GRID, 8)
        for i, blk in enumerate(b):
            d = float(blk[:2].copy().view(np.float16)[0])
            pos = 0
            for ib in range(8):
                sc = blk[74 + ib]
                for l in range(4):
                    db = d * (0.5 + ((sc & 0xf) if l < 2 else (sc >> 4))) * 0.25
                    gi = int(blk[2 + 4 * ib + l]) | ((int(blk[66 + ib]) << (8 - 2 * l)) & 0x300)
                    sgn = blk[34 + 4 * ib + l]
                    g = grid[gi & 1023]
                    for j in range(8):
                        out[i, pos + j] = db * g[j] * (-1 if sgn & KMASK_IQ2XS[j] else 1)
                    pos += 8
    return out.reshape(-1)


def dequantize_iq2_xxs(data): return _dequant_iq2(data, 66, "xxs")
def dequantize_iq2_xs(data): return _dequant_iq2(data, 74, "xs")
def dequantize_iq2_s(data): return _dequant_iq2(data, 82, "s")


def iq2_xxs(x):
    pos, idx = _iq2_grid(KGRID_2BIT_256)
    return _iq2_quantize(x, 66, pos, idx, 2, True, F(1e-15), False,
                         lambda row: np.sum(np.asarray(row, dtype=F) ** 2) / F(256))


def iq2_xs(x):
    pos, idx = _iq2_grid(KGRID_2BIT_512)
    return _iq2_quantize(x, 74, pos, idx, 2, True, F(1e-15), True,
                         lambda row: np.sum(np.asarray(row, dtype=F) ** 2) / F(256))


def iq2_s(x, imatrix=False):
    pos, idx = _iq2_grid(KGRID_2BIT_1024)
    return _iq2_quantize(x, 82, pos, idx, 1, False, F(1e-8), True,
                         lambda row: F(2) * np.sum(np.asarray(row, dtype=F) ** 2) / F(256), s_weight=True, imatrix=imatrix)

__all__ = [n for n in list(globals()) if not n.startswith('__')]
