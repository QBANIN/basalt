"""Split from quant_new.py (ggml-quants.c @ pin 3cf03257)."""
import numpy as np
from quant_helpers import *  # noqa: F401,F403
# Quant weights are all 1.0 (llama-quant passes an all-ones vector without an
# imatrix). Grids are built from quant_tables exactly as iq2xs_init_impl /
# iq3xs_init_impl do: a grid point is 8 (IQ2/IQ1) or 4 (IQ3) lanes of
# 2/3-bit codes, stored as int8 position 2*code+1. Neighbour lists keep the
# first `nwant` distinct squared-distance groups, sorted by (dist2, index).

def _grid_pos(codes, lanes, bits):
    arr = np.asarray(codes, dtype=np.int64)
    pos = np.empty((arr.size, lanes), dtype=np.int8)
    for k in range(lanes):
        pos[:, k] = (2 * ((arr >> (bits * k)) & ((1 << bits) - 1)) + 1).astype(np.int8)
    return pos


def _packed_pos(table, lanes):
    """uint64/uint32 tables whose bytes encode grid positions; normalize to 2*l+1.

    IQ3_S bytes already are 2*l+1; IQ3_XXS bytes are 8*l+4 (62 for l=7)."""
    pos = np.array(table, dtype=np.uint64 if lanes == 8 else np.uint32).view(np.uint8).reshape(-1, lanes).astype(np.int16)
    if pos.max() > 16:
        pos = 2 * ((pos - 4) // 8) + 1
    return pos.astype(np.int8)


def _grid_bytes(table, lanes):
    return np.array(table, dtype=np.uint64 if lanes == 8 else np.uint32).view(np.uint8).reshape(-1, lanes)


_NEIGH_CACHE = {}


def _neighbours(pos_grid, u, nwant):
    key = (pos_grid.tobytes(), u, nwant)
    if key in _NEIGH_CACHE:
        return _NEIGH_CACHE[key]
    lanes = pos_grid.shape[1]
    bits = 2 if lanes == 8 else 3
    target = np.array([2 * ((u >> (bits * k)) & ((1 << bits) - 1)) + 1 for k in range(lanes)], dtype=np.int32)
    d2 = ((pos_grid.astype(np.int32) - target) ** 2).sum(axis=1)
    order = sorted(range(len(pos_grid)), key=lambda j: (int(d2[j]), j))
    out, nhave, cur = [], 1, int(d2[order[0]])
    for j in order:
        if int(d2[j]) > cur:
            if nhave == nwant:
                break
            cur = int(d2[j]); nhave += 1
        out.append(j)
    _NEIGH_CACHE[key] = out
    return out


def _code_to_index(pos_grid, lanes, bits, xxs=False):
    m = {}
    for idx, row in enumerate(pos_grid):
        code = 0
        for k, v in enumerate(row):
            # IQ3_XXS grid bytes are 8*l+4 (62 for l=7); others are 2*l+1.
            lane = (int(v) - 4) // 8 if xxs else (int(v) - 1) // 2
            code |= lane << (bits * k)
        m[code] = idx
    return m


def _best_neighbour(neighbours, pos_grid, xval, weight, scale):
    best_d2, best_idx = None, -1
    for idx in neighbours:
        d2 = float(np.sum(np.asarray(weight, dtype=F) * (np.asarray(scale * pos_grid[idx], dtype=F) - np.asarray(xval, dtype=F)) ** 2))
        if best_d2 is None or d2 < best_d2:
            best_d2, best_idx = d2, idx
    return best_idx


def _fold_signs(xb, weight, parity):
    xval = np.abs(np.asarray(xb, dtype=F))
    signs = 0
    for i, v in enumerate(xb):
        if v < 0:
            signs |= 1 << i
    if parity and bin(signs).count("1") % 2:
        imin = int(np.argmin(np.asarray(weight, dtype=F) * np.asarray(xb, dtype=F) ** 2))
        xval[imin] = -xval[imin]
        signs ^= 1 << imin
    return xval, signs


def _pack_code(lanes_vals, bits):
    u = 0
    for k, v in enumerate(lanes_vals):
        u |= int(v) << (bits * k)
    return u

__all__ = [n for n in list(globals()) if not n.startswith('__')]
