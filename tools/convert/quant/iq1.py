"""IQ1_S/IQ1_M/IQ4_XS — transcribed from ggml/src/ggml-quants.c @ llama.cpp pin 3cf03257."""

from __future__ import annotations

import numpy as np
from quant_codecs import IQ4_NL_TABLE
from .common import _blocks, _IQ1S_DELTA, _f16le, _iq2_grid, _ni


def _iq1_find_best_neighbour2(neighbours, grid, xval, weight, scale, xx, L):
    idxs = np.asarray(neighbours, dtype=np.int64)
    pg = grid[idxs]  # (n_neighbours, 8) int8 grid values
    qvals = np.float32(xx)[(pg.astype(np.int64) - 1) // 2]
    diff = np.float32(scale) * qvals - np.float32(xval)[None, :]
    d2 = np.sum(np.float32(weight)[None, :] * diff * diff, axis=1, dtype=np.float32)
    best_idx = int(idxs[int(np.argmin(d2))])
    if best_idx < 0:
        raise ValueError("no neighbour")
    L[:] = [(int(v) - 1) // 2 for v in grid[best_idx]]
    return best_idx

def _iq1_split_search(xb, weight, *, delta, two_groups):
    """Exhaustive 3-split search over sorted xb (iq1_s / iq1_m). Returns
    (L, scale, shift_or_best_k)."""
    order = np.argsort(xb, kind='stable')
    xs = xb[order]; ws = weight[order]
    cum_wx = np.concatenate([[np.float32(0.0)], np.cumsum((ws * xs).astype(np.float32), dtype=np.float32)])
    cum_w = np.concatenate([[np.float32(0.0)], np.cumsum(ws.astype(np.float32), dtype=np.float32)])
    xp = np.array([-1.0 + delta, delta, 1.0 + delta], dtype=np.float32)
    xm = np.array([-1.0 - delta, -delta, 1.0 - delta], dtype=np.float32)
    n = len(xb)
    best_score = np.float32(-np.inf); scale = np.float32(np.abs(xb).max()); best = None
    for i1 in range(n + 1):
        for i2 in range(i1, n + 1):
            if not two_groups:
                for shift, xx in ((1, xp), (-1, xm)):
                    sumqx = (cum_wx[i1] * xx[0] + (cum_wx[i2] - cum_wx[i1]) * xx[1]
                             + (cum_wx[n] - cum_wx[i2]) * xx[2])
                    sumq2 = (cum_w[i1] * xx[0] ** 2 + (cum_w[i2] - cum_w[i1]) * xx[1] ** 2
                             + (cum_w[n] - cum_w[i2]) * xx[2] ** 2)
                    if sumq2 > 0 and sumqx * sumqx > best_score * sumq2:
                        scale = sumqx / sumq2; best_score = scale * sumqx
                        best = (i1, i2, shift)
            else:
                # 4 combos of (first half, second half) sign patterns; vectorized
                # over the sorted values. `first` marks original indices < n//2.
                first = order < n // 2
                for k in range(4):
                    use_p = (first & (k < 2)) | ((~first) & (k % 2 == 0))
                    xxv = np.where(use_p[:, None], xp[None, :], xm[None, :])
                    gidx = np.clip(np.searchsorted(np.array([i1, i2]), np.arange(n), side='right'), 0, 2)
                    sumqx = np.float32(0.0); sumq2 = np.float32(0.0)
                    for j in range(n):  # sequential float32 accumulation, as in C
                        q = np.float32(xxv[j, gidx[j]])
                        sumqx = np.float32(sumqx + np.float32(np.float32(ws[j]) * q) * np.float32(xs[j]))
                        sumq2 = np.float32(sumq2 + np.float32(np.float32(ws[j]) * q) * q)
                    if sumq2 > 0 and np.float32(sumqx * sumqx) > np.float32(best_score * sumq2):
                        scale = np.float32(sumqx / sumq2); best_score = np.float32(scale * sumqx)
                        best = (i1, i2, k)
    if best is None:
        return None
    i1, i2, shift = best
    L = np.empty(n, dtype=int)
    for j, orig in enumerate(order):
        L[orig] = 0 if j < i1 else (1 if j < i2 else 2)
    if scale < 0:
        L = 2 - L; scale = -scale
        shift = -shift if not two_groups else (3 - shift if shift in (0, 3) else (2 if shift == 1 else 1))
    return L, scale, shift


def iq1_s(x: np.ndarray, quant_weights: np.ndarray | None = None) -> bytes:
    """IQ1_S: 32-value blocks, exhaustive 3-split search on the 2048-entry grid."""
    arr = np.asarray(x, dtype=np.float32)
    grid_arr, kmap, neighbours = _iq2_grid('iq1')
    out_blocks = []
    for start in range(0, arr.size, 256):
        blk = arr[start:start + 256].astype(np.float32)
        qw = None if quant_weights is None else np.asarray(quant_weights, dtype=np.float32)[start:start + 256]
        _sx = np.float32(0.0)
        for _v in blk:
            _sx = np.float32(_sx + np.float32(_v) * np.float32(_v))
        sigma2 = np.float32(np.float32(2.0) * _sx / np.float32(256.0))
        scales = np.zeros(8); shifts = np.zeros(8, dtype=int)
        max_scale = 0.0
        out = np.zeros(50, dtype=np.uint8)
        for ib in range(8):
            xb = blk[32 * ib:32 * ib + 32]
            qwi = np.ones(32) if qw is None else qw[32 * ib:32 * ib + 32]
            weight = qwi * np.sqrt(sigma2 + xb ** 2)
            if float(np.abs(xb).max(initial=0.0)) < 1e-12:
                scales[ib] = 0.0; shifts[ib] = 1
                continue
            res = _iq1_split_search(xb, weight, delta=_IQ1S_DELTA, two_groups=False)
            if res is None:
                scales[ib] = 0.0; shifts[ib] = 1
                continue
            L, scale, shift = res
            xx = np.array([-1.0 + _IQ1S_DELTA, _IQ1S_DELTA, 1.0 + _IQ1S_DELTA]) if shift == 1 \
                else np.array([-1.0 - _IQ1S_DELTA, -_IQ1S_DELTA, 1.0 - _IQ1S_DELTA])
            all_on_grid = True
            indices = []
            for k in range(4):
                u = sum(int(L[8 * k + j]) << (2 * j) for j in range(8))
                if u in kmap:
                    gi = kmap[u]
                else:
                    all_on_grid = False
                    gi = _iq1_find_best_neighbour2(neighbours[u], grid_arr, xb[8 * k:8 * k + 8],
                                                   weight[8 * k:8 * k + 8], scale, xx, L[8 * k:8 * k + 8])
                indices.append(gi)
            if not all_on_grid:
                sumqx = sumq2 = 0.0
                for k, gi in enumerate(indices):
                    for j in range(8):
                        q = xx[(int(grid_arr[gi, j]) - 1) // 2]
                        sumqx += weight[8 * k + j] * q * xb[8 * k + j]
                        sumq2 += weight[8 * k + j] * q * q
                if sumqx > 0 and sumq2 > 0:
                    scale = sumqx / sumq2
            h = 0
            for k, gi in enumerate(indices):
                out[2 + 4 * ib + k] = gi & 255
                h |= (gi >> 8) << (3 * k)
            out[34 + 2 * ib:34 + 2 * ib + 2] = np.array([np.uint16(h)], dtype=np.uint16).view(np.uint8)
            scales[ib] = scale; shifts[ib] = shift
            max_scale = max(max_scale, scale)
        if max_scale:
            d = np.float32(max_scale) / np.float32(15.0)
            out[0:2] = np.asarray(_f16le(d * 1.125))
            for ib in range(8):
                l = max(0, min(7, _ni(np.float32(np.float32(0.5) * (np.float32(1.0) / np.float32(d) * np.float32(scales[ib]) - np.float32(1.0))))))
                if shifts[ib] == -1:
                    l |= 8
                out[34 + 2 * ib:34 + 2 * ib + 2] = np.array(
                    [np.uint16(int.from_bytes(out[34 + 2 * ib:34 + 2 * ib + 2], 'little')) | np.uint16(l << 12)],
                    dtype=np.uint16).view(np.uint8)
        out_blocks.append(out)
    return np.concatenate(out_blocks).tobytes() if out_blocks else b""


def iq1_m(x: np.ndarray, quant_weights: np.ndarray | None = None) -> bytes:
    """IQ1_M: 16-value blocks, 4-combo 3-split search on the 2048-entry grid."""
    arr = np.asarray(x, dtype=np.float32)
    grid_arr, kmap, neighbours = _iq2_grid('iq1')
    masks = [0x00, 0x80, 0x08, 0x88]
    out_blocks = []
    for start in range(0, arr.size, 256):
        blk = arr[start:start + 256].astype(np.float32)
        qw = None if quant_weights is None else np.asarray(quant_weights, dtype=np.float32)[start:start + 256]
        _sx = np.float32(0.0)
        for _v in blk:
            _sx = np.float32(_sx + np.float32(_v) * np.float32(_v))
        sigma2 = np.float32(np.float32(2.0) * _sx / np.float32(256.0))
        scales = np.zeros(16); shifts = np.zeros(16, dtype=int)
        max_scale = 0.0
        out = np.zeros(56, dtype=np.uint8)
        for ib in range(16):
            xb = blk[16 * ib:16 * ib + 16]
            if qw is not None:
                qwi = qw[16 * ib:16 * ib + 16]
                weight = np.float32(qwi) * np.sqrt(sigma2 + xb ** 2)
            else:
                weight = (xb * xb).astype(np.float32)
            if float(np.abs(xb).max(initial=0.0)) < 1e-7:
                scales[ib] = 0.0; shifts[ib] = 0
                out[2 * ib:2 * ib + 2] = 1
                continue
            res = _iq1_split_search(xb, weight, delta=0.125, two_groups=True)
            if res is None:
                scales[ib] = 0.0; shifts[ib] = 0
                out[2 * ib:2 * ib + 2] = 1
                continue
            L, scale, best_k = res
            indices = []
            all_on_grid = True
            for k in range(2):
                xx = np.array([-0.875, 0.125, 1.125]) if ((k == 0 and best_k < 2) or (k > 0 and best_k % 2 == 0)) \
                    else np.array([-1.125, -0.125, 0.875])
                u = sum(int(L[8 * k + j]) << (2 * j) for j in range(8))
                if u in kmap:
                    gi = kmap[u]
                else:
                    all_on_grid = False
                    gi = _iq1_find_best_neighbour2(neighbours[u], grid_arr, xb[8 * k:8 * k + 8],
                                                   weight[8 * k:8 * k + 8], scale, xx, L[8 * k:8 * k + 8])
                indices.append(gi)
            if not all_on_grid:
                _sqx = np.float32(0.0); _sq2 = np.float32(0.0)
                for k in range(2):
                    xx = np.array([-0.875, 0.125, 1.125]) if ((k == 0 and best_k < 2) or (k > 0 and best_k % 2 == 0)) \
                        else np.array([-1.125, -0.125, 0.875])
                    for j in range(8):
                        q = np.float32(xx[(int(grid_arr[indices[k], j]) - 1) // 2])
                        _sqx = np.float32(_sqx + np.float32(np.float32(weight[8 * k + j]) * q) * np.float32(xb[8 * k + j]))
                        _sq2 = np.float32(_sq2 + np.float32(np.float32(weight[8 * k + j]) * q) * q)
                if _sqx > 0 and _sq2 > 0:
                    scale = np.float32(_sqx / _sq2)
            out[2 * ib] = indices[0] & 255
            out[2 * ib + 1] = indices[1] & 255
            out[32 + ib] = ((indices[0] >> 8) | ((indices[1] >> 8) << 4)) & 0xFF
            scales[ib] = scale; shifts[ib] = best_k
            max_scale = max(max_scale, scale)
        if max_scale:
            d = np.float32(max_scale) / np.float32(15.0)
            sc = out[48:56].view(np.uint16)
            sumqx_f = np.float32(0.0); sumq2_f = np.float32(0.0)
            for ib in range(16):
                l = max(0, min(7, _ni(np.float32(np.float32(0.5) * (np.float32(1.0) / np.float32(d) * np.float32(scales[ib]) - np.float32(1.0))))))
                sc[ib // 4] |= np.uint16(l << (3 * (ib % 4)))
                out[32 + ib] |= masks[shifts[ib]]
                xb = blk[16 * ib:16 * ib + 16]
                weight = (xb * xb).astype(np.float32) if qw is None else qw[16 * ib:16 * ib + 16] * np.sqrt(sigma2 + xb ** 2)
                for k in range(2):
                    xx = np.array([-0.875, 0.125, 1.125]) if ((k == 0 and shifts[ib] < 2) or (k > 0 and shifts[ib] % 2 == 0)) \
                        else np.array([-1.125, -0.125, 0.875])
                    pg_idx = int(out[2 * ib + k]) + ((int(out[32 + ib]) << (8 - 4 * k)) & 0x700)
                    for j in range(8):
                        q = np.float32(xx[(int(grid_arr[pg_idx, j]) - 1) // 2]) * np.float32(2 * l + 1)
                        sumqx_f = np.float32(sumqx_f + np.float32(np.float32(weight[8 * k + j]) * q) * np.float32(xb[8 * k + j]))
                        sumq2_f = np.float32(sumq2_f + np.float32(np.float32(weight[8 * k + j]) * q) * q)
            if sumq2_f > 0:
                d = np.float32(sumqx_f / sumq2_f)
            s_u16 = np.float16(np.float32(d) * np.float32(1.1125)).view(np.uint16)
            sc[0] |= np.uint16((s_u16 & np.uint16(0x000F)) << np.uint16(12))
            sc[1] |= np.uint16((s_u16 & np.uint16(0x00F0)) << np.uint16(8))
            sc[2] |= np.uint16((s_u16 & np.uint16(0x0F00)) << np.uint16(4))
            sc[3] |= np.uint16(s_u16 & np.uint16(0xF000))
            out[48:56] = sc.view(np.uint8).reshape(8)
        out_blocks.append(out)
    return np.concatenate(out_blocks).tobytes() if out_blocks else b""


def _best_index_int8(values, x):
    """best_index_int8(): binary search for the nearest sorted int8 value."""
    if x <= values[0]:
        return 0
    if x >= values[-1]:
        return len(values) - 1
    lo, hi = 0, len(values) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if x < values[mid]:
            hi = mid
        else:
            lo = mid
    return lo if (x - values[lo]) < (values[hi] - x) else hi


def _iq4_nl_impl(super_block, block_size, xv, quant_weights, ntry):
    """quantize_row_iq4_nl_impl() with kvalues_iq4nl. Returns (d, scales_h,
    scales_l, L) or (scale, None, None, L) for a single block."""
    xv = [float(v) for v in xv]
    values = IQ4_NL_TABLE
    sigma2 = sum(v * v for v in xv) * (2.0 / super_block)
    L = [0] * super_block
    scales = []
    max_scale = 0.0; amax_scale = 0.0
    for ib in range(super_block // block_size):
        xb = xv[ib * block_size:(ib + 1) * block_size]
        if quant_weights is not None:
            weight = [quant_weights[ib * block_size + j] * np.sqrt(sigma2 + xb[j] ** 2) for j in range(block_size)]
        else:
            weight = [v * v for v in xb]
        amax = 0.0; mx = 0.0
        for v in xb:
            if abs(v) > amax:
                amax = abs(v); mx = v
        if amax < 1e-15:
            scales.append(0.0)
            continue
        d = -mx / float(values[0]) if ntry > 0 else mx / float(values[0])
        idv = 1.0 / d
        sumqx = sumq2 = 0.0
        for j in range(block_size):
            l = _best_index_int8(values, idv * xb[j])
            L[ib * block_size + j] = l
            q = float(values[l])
            sumqx += weight[j] * q * xb[j]; sumq2 += weight[j] * q * q
        d = sumqx / sumq2 if sumq2 > 0 else 0.0
        best = d * sumqx
        for itry in range(-ntry, ntry + 1):
            idv = (itry + float(values[0])) / mx
            sumqx = sumq2 = 0.0
            for j in range(block_size):
                l = _best_index_int8(values, idv * xb[j])
                q = float(values[l])
                sumqx += weight[j] * q * xb[j]; sumq2 += weight[j] * q * q
            if sumq2 > 0 and sumqx * sumqx > best * sumq2:
                d = sumqx / sumq2; best = d * sumqx
        scales.append(d)
        if abs(d) > amax_scale:
            amax_scale = abs(d); max_scale = d
    if super_block // block_size > 1:
        nb = super_block // block_size
        scales_h = np.zeros((nb + 7) // 8, dtype=np.uint16)
        scales_l = np.zeros(nb // 2, dtype=np.uint8)
        d = -max_scale / 32.0
        idv = 1.0 / d if d else 0.0
        for ib in range(nb):
            l = max(-32, min(31, _ni(idv * scales[ib])))
            dl = d * l
            idl = 1.0 / dl if dl else 0.0
            for j in range(block_size):
                L[ib * block_size + j] = _best_index_int8(values, idl * xv[ib * block_size + j])
            l += 32
            if ib % 2 == 0:
                scales_l[ib // 2] = l & 0xF
            else:
                scales_l[ib // 2] |= (l & 0xF) << 4
            scales_h[ib // 8] |= np.uint16((l >> 4) << (2 * (ib % 8)))
        return d, scales_h, scales_l, L
    scale = scales[0] if scales else 0.0
    if ntry > 0:
        idv = 1.0 / scale if scale else 0.0
        for j in range(super_block):
            L[j] = _best_index_int8(values, idv * xv[j])
    return scale, None, None, L


def iq4_xs(x: np.ndarray, quant_weights: np.ndarray | None = None) -> bytes:
    """IQ4_XS: blocks of 256 via quantize_row_iq4_nl_impl(256, 32, ntry 7)."""
    arr = np.asarray(x, dtype=np.float32)
    qw = None if quant_weights is None else np.asarray(quant_weights, dtype=np.float64)
    out_blocks = []
    for start in range(0, arr.size, 256):
        d, scales_h, scales_l, L = _iq4_nl_impl(256, 32, arr[start:start + 256],
                                                None if qw is None else qw[start:start + 256], 7)
        out = np.zeros(136, dtype=np.uint8)
        out[0:2] = np.asarray(_f16le(d))
        out[2:4] = np.array([np.uint16(scales_h[0])], dtype=np.uint16).view(np.uint8)
        out[4:8] = scales_l
        for i in range(8):
            for j in range(16):
                out[8 + 16 * i + j] = L[32 * i + j] | (L[32 * i + 16 + j] << 4)
        out_blocks.append(out)
    return np.concatenate(out_blocks).tobytes() if out_blocks else b""

# ---- dequantizers (dequantize_row_*) ----------------------------------------

def dequant_iq1_s(data: bytes) -> np.ndarray:
    from iq_grids_data import iq1s_grid
    grid = np.array(iq1s_grid, dtype=np.float32)
    b = _blocks(data, 50)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    qs = b[:, 2:34]
    qh = b[:, 34:50].view(np.uint16).reshape(-1, 8)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for ib in range(8):
        dl = d * (np.float32(2.0) * ((qh[:, ib] >> np.uint16(12)) & np.uint16(7)).astype(np.float32) + np.float32(1.0))
        delta = np.where((qh[:, ib] & np.uint16(0x8000)).astype(bool), np.float32(-_IQ1S_DELTA), np.float32(_IQ1S_DELTA))
        for l in range(4):
            gi = qs[:, 4 * ib + l].astype(int) | (((qh[:, ib] >> np.uint16(3 * l)) & np.uint16(7)).astype(int) << 8)
            out[:, 32 * ib + 8 * l:32 * ib + 8 * l + 8] = dl[:, None] * (grid[gi].astype(np.float32) + delta[:, None])
    return out.reshape(-1)


def dequant_iq1_m(data: bytes) -> np.ndarray:
    from iq_grids_data import iq1s_grid
    grid = np.array(iq1s_grid, dtype=np.float32)
    b = _blocks(data, 56)
    sc16 = b[:, 48:56].view(np.uint16).reshape(-1, 4)
    packed = ((sc16[:, 0] >> np.uint16(12)) | ((sc16[:, 1] >> np.uint16(8)) & np.uint16(0xF0))
              | ((sc16[:, 2] >> np.uint16(4)) & np.uint16(0xF00)) | (sc16[:, 3] & np.uint16(0xF000)))
    d = packed.view(np.float16).astype(np.float32)
    qs = b[:, :32]; qh = b[:, 32:48]
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for ib in range(8):
        dl1 = d * (np.float32(2.0) * ((sc16[:, ib // 2] >> np.uint16(6 * (ib % 2))) & np.uint16(7)).astype(np.float32) + np.float32(1.0))
        dl2 = d * (np.float32(2.0) * ((sc16[:, ib // 2] >> np.uint16(6 * (ib % 2) + 3)) & np.uint16(7)).astype(np.float32) + np.float32(1.0))
        idx = [qs[:, 4 * ib].astype(int) | ((qh[:, 2 * ib].astype(int) << 8) & 0x700),
               qs[:, 4 * ib + 1].astype(int) | ((qh[:, 2 * ib].astype(int) << 4) & 0x700),
               qs[:, 4 * ib + 2].astype(int) | ((qh[:, 2 * ib + 1].astype(int) << 8) & 0x700),
               qs[:, 4 * ib + 3].astype(int) | ((qh[:, 2 * ib + 1].astype(int) << 4) & 0x700)]
        deltas = [np.where((qh[:, 2 * ib] & np.uint8(0x08)).astype(bool), np.float32(-_IQ1S_DELTA), np.float32(_IQ1S_DELTA)),
                  np.where((qh[:, 2 * ib] & np.uint8(0x80)).astype(bool), np.float32(-_IQ1S_DELTA), np.float32(_IQ1S_DELTA)),
                  np.where((qh[:, 2 * ib + 1] & np.uint8(0x08)).astype(bool), np.float32(-_IQ1S_DELTA), np.float32(_IQ1S_DELTA)),
                  np.where((qh[:, 2 * ib + 1] & np.uint8(0x80)).astype(bool), np.float32(-_IQ1S_DELTA), np.float32(_IQ1S_DELTA))]
        for l in range(2):
            out[:, 32 * ib + 8 * l:32 * ib + 8 * l + 8] = dl1[:, None] * (grid[idx[l]].astype(np.float32) + deltas[l][:, None])
        for l in range(2, 4):
            out[:, 32 * ib + 8 * l:32 * ib + 8 * l + 8] = dl2[:, None] * (grid[idx[l]].astype(np.float32) + deltas[l][:, None])
    return out.reshape(-1)


def dequant_iq4_nl(data: bytes) -> np.ndarray:
    b = _blocks(data, 18)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    out = np.empty((b.shape[0], 32), dtype=np.float32)
    out[:, :16] = IQ4_NL_TABLE[b[:, 2:] & 0xF].astype(np.float32) * d[:, None]
    out[:, 16:] = IQ4_NL_TABLE[b[:, 2:] >> 4].astype(np.float32) * d[:, None]
    return out.reshape(-1)


def dequant_iq4_xs(data: bytes) -> np.ndarray:
    b = _blocks(data, 136)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    scales_h = b[:, 2:4].view(np.uint16)[:, 0]
    scales_l = b[:, 4:8]
    qs = b[:, 8:]
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for ib in range(8):
        ls = ((scales_l[:, ib // 2] >> np.uint8(4 * (ib % 2))) & np.uint8(0xF)).astype(int) \
            | (((scales_h >> np.uint16(2 * ib)) & np.uint16(3)).astype(int) << 4)
        dl = d * (ls.astype(np.float32) - np.float32(32.0))
        out[:, 32 * ib:32 * ib + 16] = IQ4_NL_TABLE[qs[:, 16 * ib:16 * ib + 16] & 0xF].astype(np.float32) * dl[:, None]
        out[:, 32 * ib + 16:32 * ib + 32] = IQ4_NL_TABLE[qs[:, 16 * ib:16 * ib + 16] >> 4].astype(np.float32) * dl[:, None]
    return out.reshape(-1)


# BLOCK_INFO: name -> (ggml_type id, block_size, type_size), from ggml-common.h
# at the pin.
