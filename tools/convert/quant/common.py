"""Shared helpers — transcribed from ggml/src/ggml-quants.c @ llama.cpp pin 3cf03257."""

from __future__ import annotations

import os

import numpy as np
try:
    from iq_grids_data import (kgrid_1bit_2048, kgrid_2bit_1024, kgrid_2bit_256,
                               kgrid_2bit_512, kgrid_256, kgrid_512)  # noqa: F401
except ImportError:  # package-style import
    from tools.convert.iq_grids_data import (kgrid_1bit_2048, kgrid_2bit_1024,  # noqa: F401
                                             kgrid_2bit_256, kgrid_2bit_512,  # noqa: F401
                                             kgrid_256, kgrid_512)  # noqa: F401


_IQ2_GRIDS = {}



# ---------------------------------------------------------------------------
# Remaining raw block types, transcribed from ggml/src/ggml-quants.c at
# llama.cpp pin 3cf03257f219afbe7334045ff7c6a06ac68c627d
# (quantize_row_*_ref / dequantize_row_*). Tables in iq_grids_data.py come
# from the same pin. All functions take a flat float32 array whose length is
# a multiple of the block size and return bytes.
# ---------------------------------------------------------------------------

def _f16le(x):
    return np.array([np.float16(x)], dtype=np.float16).view(np.uint8)


def _f32(x):
    return np.float32(x)


def _nearest_int(a):
    """ggml nearest_int(): round half away from zero (float32 arithmetic)."""
    a = np.asarray(a, dtype=np.float32)
    return np.copysign(np.floor(np.abs(a) + np.float32(0.5)), a).astype(np.int32)


def _f16_bytes(x):
    return np.asarray(np.float16(x)).view(np.uint8).reshape(-1, 2)


def _get_scale_min_k4(j, scales):
    """get_scale_min_k4(): decode the 6-bit scale/min pair for group j."""
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    return ((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4))


# ---- legacy 32/128-value blocks ------------------------------------------

_KSIGNS_IQ2XS = np.array([0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15, 144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159, 160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175, 48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63, 192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207, 80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95, 96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111, 240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255], dtype=np.uint8)
_KMASK_IQ2XS = np.array([1, 2, 4, 8, 16, 32, 64, 128], dtype=np.uint8)
_IQ1S_DELTA = 0.125


def _build_iq2_grid(kgrid, nwant):
    grid = np.empty((len(kgrid), 8), dtype=np.int8)
    for k, entry in enumerate(kgrid):
        for i in range(8):
            grid[k, i] = 2 * ((entry >> (2 * i)) & 0x3) + 1
    kmap = {}
    for idx, row in enumerate(grid):
        u = 0
        for i in range(8):
            u |= (int(row[i]) - 1) // 2 << (2 * i)
        kmap[u] = idx
    neighbours = {}
    missing = [u for u in range(65536) if u not in kmap]
    if missing:
        pos = np.empty((len(missing), 8), dtype=np.int8)
        for r, u in enumerate(missing):
            for i in range(8):
                pos[r, i] = 2 * ((u >> (2 * i)) & 0x3) + 1
        order = np.argsort(np.arange(len(kgrid)))
        for start in range(0, len(missing), 2048):
            chunk = pos[start:start + 2048]
            d2 = ((chunk[:, None, :].astype(np.int16) - grid[None, :, :].astype(np.int16)) ** 2).sum(axis=2)
            keys = np.lexsort((order[None, :].repeat(len(chunk), axis=0), d2))
            for r, u in enumerate(missing[start:start + 2048]):
                lst = []
                cur = int(d2[r, keys[r, 0]]); have = 1; lst.append(int(keys[r, 0]))
                for c in keys[r, 1:]:
                    if int(d2[r, c]) > cur:
                        if have == nwant:
                            break
                        cur = int(d2[r, c]); have += 1
                    lst.append(int(c))
                neighbours[u] = lst
    return grid, kmap, neighbours


def _build_iq3_grid(kgrid, nwant):
    grid = np.empty((len(kgrid), 4), dtype=np.int8)
    for k, entry in enumerate(kgrid):
        for i in range(4):
            grid[k, i] = 2 * ((entry >> (3 * i)) & 0x7) + 1
    kmap = {}
    for idx, row in enumerate(grid):
        u = 0
        for i in range(4):
            u |= (int(row[i]) - 1) // 2 << (3 * i)
        kmap[u] = idx
    neighbours = {}
    for u in range(4096):
        if u in kmap:
            continue
        pos = np.array([2 * ((u >> (3 * i)) & 0x7) + 1 for i in range(4)], dtype=np.int16)
        d2 = ((grid.astype(np.int16) - pos[None, :]) ** 2).sum(axis=1)
        keys = np.lexsort((np.arange(len(kgrid)), d2))
        lst = []; cur = int(d2[keys[0]]); have = 1; lst.append(int(keys[0]))
        for c in keys[1:]:
            if int(d2[c]) > cur:
                if have == nwant:
                    break
                cur = int(d2[c]); have += 1
            lst.append(int(c))
        neighbours[u] = lst
    return grid, kmap, neighbours


_IQ2_GRIDS = {}
_IQ3_GRIDS = {}


def _grid_cache_dir():
    base = os.environ.get('XDG_CACHE_HOME') or os.path.join(os.path.expanduser('~'), '.cache')
    return os.path.join(base, 'basalt-quant-grids', 'v1')


def _load_cached_grid(path):
    """Load a (grid, kmap, neighbours) triple saved by _save_cached_grid."""
    try:
        z = np.load(path, allow_pickle=True)
        grid = z['grid']
        kmap = {int(u): int(i) for u, i in zip(z['kmap_u'], z['kmap_i'])}
        neighbours = {}
        for u, lst in zip(z['nb_u'], z['nb_list'], strict=True):
            neighbours[int(u)] = [int(v) for v in lst]
        return grid, kmap, neighbours
    except Exception:
        return None


def _save_cached_grid(path, triple):
    try:
        grid, kmap, neighbours = triple
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f'{path}.{os.getpid()}.tmp'
        with open(tmp, 'wb') as fh:  # file handle: np.savez must not append .npz
            np.savez(fh,
                     grid=grid,
                     kmap_u=np.array(sorted(kmap), dtype=np.int32),
                     kmap_i=np.array([kmap[u] for u in sorted(kmap)], dtype=np.int32),
                     nb_u=np.array(sorted(neighbours), dtype=np.int32),
                     nb_list=np.array([neighbours[u] for u in sorted(neighbours)], dtype=object),
                     allow_pickle=True)
        os.replace(tmp, path)
    except Exception:
        pass


def _iq2_grid(name):
    if name not in _IQ2_GRIDS:
        table, nwant = {
            'iq2_xxs': (kgrid_2bit_256, 2), 'iq2_xs': (kgrid_2bit_512, 2),
            'iq1': (kgrid_1bit_2048, 3), 'iq2_s': (kgrid_2bit_1024, 1),
        }[name]
        path = os.path.join(_grid_cache_dir(), f'iq2_{name}.npz')
        _IQ2_GRIDS[name] = _load_cached_grid(path) or _build_iq2_grid(table, nwant)
        if not os.path.exists(path):
            _save_cached_grid(path, _IQ2_GRIDS[name])
    return _IQ2_GRIDS[name]


def _iq3_grid(grid_size):
    if grid_size not in _IQ3_GRIDS:
        path = os.path.join(_grid_cache_dir(), f'iq3_{grid_size}.npz')
        _IQ3_GRIDS[grid_size] = (_load_cached_grid(path) or _build_iq3_grid(
            kgrid_256 if grid_size == 256 else kgrid_512,
            2 if grid_size == 256 else 3))
        if not os.path.exists(path):
            _save_cached_grid(path, _IQ3_GRIDS[grid_size])
    return _IQ3_GRIDS[grid_size]


def _iq2_find_best_neighbour(neighbours, grid, xval, waux, scale, L):
    idxs = np.asarray(neighbours, dtype=np.int64)
    pg = grid[idxs].astype(np.float32)  # (n_neighbours, 8)
    diff = np.float32(scale) * pg - np.float32(xval)[None, :]
    d2 = np.sum(np.float32(waux)[None, :] * diff * diff, axis=1, dtype=np.float32)
    best_idx = int(idxs[int(np.argmin(d2))])
    L[:] = [(int(v) - 1) // 2 for v in grid[best_idx]]
    return best_idx


def _iq3_find_best_neighbour(neighbours, grid, xval, waux, scale, L):
    best_d2 = np.float32(np.inf); best_idx = -1
    for idx in neighbours:
        pg = grid[idx].astype(np.float32)
        d2 = np.float32(0.0)
        for i in range(len(xval)):
            d2 = np.float32(d2 + np.float32(waux[i]) * np.float32(np.float32(np.float32(scale) * np.float32(pg[i]) - np.float32(xval[i])) ** 2))
        if d2 < best_d2:
            best_d2 = d2; best_idx = idx
    L[:] = [(int(v) - 1) // 2 for v in grid[best_idx]]
    return best_idx


def _make_qp_quants(n, nmax, xv, weight):
    """make_qp_quants(): least-squares scale with iscale search and refinement (float32)."""
    f32 = np.float32
    xv = [f32(v) for v in xv]; weight = [f32(w) for w in weight]
    maxv = max(xv)
    if maxv < f32(1e-15):
        return f32(0.0)
    iscale = f32(f32(nmax) / maxv)
    L = [_ni(f32(iscale) * v) for v in xv]
    scale = f32(1.0) / iscale
    best_mse = f32(0.0)
    for i in range(n):
        best_mse = f32(best_mse + f32(weight[i]) * f32(f32(xv[i] - f32(scale) * L[i]) ** 2))
    for is_ in (-4, -3, -2, -1, 1, 2, 3, 4):
        iscale_is = f32(f32(f32(0.1) * is_ + f32(nmax)) / maxv)
        scale_is = f32(1.0) / iscale_is
        mse = f32(0.0)
        for i in range(n):
            mse = f32(mse + f32(weight[i]) * f32(f32(xv[i] - f32(scale_is) * min(nmax, _ni(f32(iscale_is) * xv[i]))) ** 2))
        if mse < best_mse:
            best_mse = mse; iscale = iscale_is
    L = [min(nmax, _ni(f32(iscale) * v)) for v in xv]
    sumlx = f32(0.0); suml2 = f32(0.0)
    for i in range(n):
        sumlx = f32(sumlx + f32(f32(weight[i]) * xv[i]) * L[i])
        suml2 = f32(suml2 + f32(f32(weight[i]) * L[i]) * L[i])
    for _ in range(5):
        changed = 0
        for i in range(n):
            w = weight[i]
            slx = f32(f32(sumlx) - f32(f32(w) * xv[i]) * L[i])
            sl2 = f32(f32(suml2) - f32(f32(w) * L[i]) * L[i])
            if slx > 0 and sl2 > 0:
                new_l = min(nmax, _ni(f32(f32(xv[i]) * sl2) / slx))
                if new_l != L[i]:
                    slx = f32(slx + f32(f32(w) * xv[i]) * new_l)
                    sl2 = f32(sl2 + f32(f32(w) * new_l) * new_l)
                    if f32(f32(slx * slx) * suml2) > f32(f32(sumlx * sumlx) * sl2):
                        L[i] = new_l; sumlx = slx; suml2 = sl2; changed += 1
        if not changed:
            break
    return f32(sumlx / suml2) if suml2 > 0 else f32(0.0)

def _blocks(data, type_size):
    arr = np.frombuffer(data, dtype=np.uint8)
    if arr.size % type_size:
        raise ValueError(f"length {arr.size} is not a multiple of block size {type_size}")
    return arr.reshape(-1, type_size)

def _ni(v):
    """nearest_int(): C magic-number rounding (12582912.f) is round half to even."""
    return int(np.rint(np.float32(v)))


def _abs_with_signs(xb, weight, *, parity_flip):
    """Abs values + sign byte per 8-group; optionally flip one sign for odd parity."""
    xval = np.empty(len(xb), dtype=np.float32)
    signs = []
    for k in range(0, len(xb), 8):
        s = 0; nflip = 0
        for i in range(8):
            if xb[k + i] >= 0:
                xval[k + i] = xb[k + i]
            else:
                xval[k + i] = -xb[k + i]; nflip += 1; s |= 1 << i
        if parity_flip and nflip % 2:
            imin = min(range(8), key=lambda i: np.float32(np.float32(weight[k + i]) * np.float32(xb[k + i])) * np.float32(xb[k + i]))
            xval[k + imin] = -xval[k + imin]
            s ^= 1 << imin
        signs.append(s & 127 if parity_flip else s & 255)
    return xval, signs

