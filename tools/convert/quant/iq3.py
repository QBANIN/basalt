"""IQ3_XXS/IQ3_S — transcribed from ggml/src/ggml-quants.c @ llama.cpp pin 3cf03257."""

from __future__ import annotations

import numpy as np
from .common import (_blocks, _KSIGNS_IQ2XS, _KMASK_IQ2XS, _abs_with_signs, _f16le, _iq3_find_best_neighbour,
                     _iq3_grid, _ni)


def iq3_xxs(x: np.ndarray, quant_weights: np.ndarray | None = None) -> bytes:
    """IQ3_XXS: 32-value sub-blocks, 4-value groups on the 256-entry 3-bit grid."""
    return _iq3_quant(x, quant_weights, grid_size=256, kind='xxs')


def iq3_s(x: np.ndarray, quant_weights: np.ndarray | None = None) -> bytes:
    """IQ3_S: 32-value sub-blocks, 4-value groups on the 512-entry 3-bit grid,
    no parity flip, d stored with 1.033 fudge."""
    return _iq3_quant(x, quant_weights, grid_size=512, kind='s')


def _iq3_quant(x, quant_weights, *, grid_size, kind):
    arr = np.asarray(x, dtype=np.float32)
    grid_arr, kmap, neighbours = _iq3_grid(grid_size)
    kMaxQ = 8
    out_blocks = []
    for start in range(0, arr.size, 256):
        blk = arr[start:start + 256].astype(np.float32)
        qw = None if quant_weights is None else np.asarray(quant_weights, dtype=np.float32)[start:start + 256]
        _sx = np.float32(0.0)
        for _v in blk:
            _sx = np.float32(_sx + np.float32(_v) * np.float32(_v))
        sigma2 = np.float32(np.float32(2.0) * _sx / np.float32(256.0))
        scales = np.zeros(8)
        max_scale = 0.0
        packed = []  # (grid_indices[8], signs uint32, scale)
        for ib in range(8):
            xb = blk[32 * ib:32 * ib + 32]
            qwi = np.ones(32, dtype=np.float32) if qw is None else qw[32 * ib:32 * ib + 32]
            weight = qwi * np.sqrt(sigma2 + xb ** 2) if qw is not None else xb ** 2
            waux = np.sqrt(weight)
            xval, block_signs = _abs_with_signs(xb, weight, parity_flip=(kind == 'xxs'))
            if float(xval.max(initial=0.0)) < 1e-15:
                scales[ib] = 0.0
                packed.append((np.zeros(8, dtype=int), 0, 0.0))
                continue
            L = np.zeros(32, dtype=int)
            scale = np.float32(xval.max()) / np.float32(2 * kMaxQ - 1)
            best = 0.0
            is_on_grid = [True] * 8
            step, rng = (0.2, range(-15, 16)) if kind == 'xxs' else (0.2, range(-9, 10))
            for is_ in rng:
                idv = np.float32((np.float32(2 * kMaxQ - 1) + np.float32(is_) * np.float32(step)) / np.float32(xval.max()))
                this_scale = np.float32(1.0) / idv
                Laux = np.zeros(32, dtype=int)
                aux_on = [True] * 8
                for k in range(8):
                    for i in range(4):
                        Laux[4 * k + i] = max(0, min(kMaxQ - 1, _ni(np.float32(np.float32(0.5) * (np.float32(idv) * xval[4 * k + i] - np.float32(1.0))))))
                    u = sum(int(Laux[4 * k + i]) << (3 * i) for i in range(4))
                    if u in kmap:
                        _iq3_find_best_neighbour([kmap[u]], grid_arr, xval[4 * k:4 * k + 4], waux[4 * k:4 * k + 4], this_scale, Laux[4 * k:4 * k + 4])
                    else:
                        aux_on[k] = False
                        _iq3_find_best_neighbour(neighbours[u], grid_arr, xval[4 * k:4 * k + 4], waux[4 * k:4 * k + 4], this_scale, Laux[4 * k:4 * k + 4])
                sumqx = np.float32(0.0); sumq2 = np.float32(0.0)
                for i in range(32):
                    sumqx = np.float32(sumqx + np.float32(np.float32(weight[i]) * np.float32(xval[i])) * np.float32(2 * Laux[i] + 1))
                    sumq2 = np.float32(sumq2 + np.float32(np.float32(weight[i]) * np.float32(2 * Laux[i] + 1)) * np.float32(2 * Laux[i] + 1))
                if sumq2 > 0 and np.float32(sumqx * sumqx) > np.float32(best * sumq2):
                    scale = np.float32(sumqx / sumq2); best = np.float32(scale * sumqx)
                    L = Laux.copy(); is_on_grid = list(aux_on)
            n_off = sum(1 for v in is_on_grid if not v)
            if n_off > 0 and scale > 0:
                idv = np.float32(1.0) / np.float32(scale)
                for k in range(8):
                    if kind == 's' or not is_on_grid[k]:
                        for i in range(4):
                            L[4 * k + i] = max(0, min(kMaxQ - 1, _ni(np.float32(np.float32(0.5) * (np.float32(idv) * xval[4 * k + i] - np.float32(1.0))))))
                        u = sum(int(L[4 * k + i]) << (3 * i) for i in range(4))
                        if u not in kmap:
                            _iq3_find_best_neighbour(neighbours[u], grid_arr, xval[4 * k:4 * k + 4], waux[4 * k:4 * k + 4], scale, L[4 * k:4 * k + 4])
                sumqx = np.float32(0.0); sumq2 = np.float32(0.0)
                for i in range(32):
                    sumqx = np.float32(sumqx + np.float32(np.float32(weight[i]) * np.float32(xval[i])) * np.float32(2 * L[i] + 1))
                    sumq2 = np.float32(sumq2 + np.float32(np.float32(weight[i]) * np.float32(2 * L[i] + 1)) * np.float32(2 * L[i] + 1))
                if sumq2 > 0:
                    scale = np.float32(sumqx / sumq2)
            if scale < 0:
                scale = -scale
                block_signs = [((~s) & 127) if kind == 'xxs' else (~s) & 0xFF for s in block_signs]
            grid_indices = []
            for k in range(8):
                u = sum(int(L[4 * k + i]) << (3 * i) for i in range(4))
                grid_indices.append(kmap[u])
            if kind == 'xxs':
                signs32 = block_signs[0] | (block_signs[1] << 7) | (block_signs[2] << 14) | (block_signs[3] << 21)
            else:
                signs32 = list(block_signs)
            packed.append((np.array(grid_indices, dtype=int), signs32, scale))
            scales[ib] = scale
            max_scale = max(max_scale, scale)
        if not max_scale:
            out_blocks.append(np.zeros(98 if kind == 'xxs' else 110, dtype=np.uint8))
            continue
        d = np.float32(max_scale) / np.float32(31.0)
        if kind == 'xxs':
            out = np.zeros(98, dtype=np.uint8)
            for ib, (grid_indices, signs32, _scale) in enumerate(packed):
                out[2 + 8 * ib:2 + 8 * ib + 8] = grid_indices.astype(np.uint8)
                int(signs32).to_bytes(4, 'little')
                out[66 + 4 * ib:66 + 4 * ib + 4] = np.array([np.uint32(signs32)], dtype=np.uint32).view(np.uint8)
            for ib in range(8):
                l = max(0, min(15, _ni(np.float32(np.float32(0.5) * (np.float32(1.0) / np.float32(d) * np.float32(scales[ib]) - np.float32(1.0))))))
                out[66 + 4 * ib:66 + 4 * ib + 4] = np.array(
                    [int.from_bytes(out[66 + 4 * ib:66 + 4 * ib + 4], 'little') | (l << 28)], dtype=np.uint32).view(np.uint8)
            out[0:2] = np.asarray(_f16le(d * 1.0125))
        else:
            out = np.zeros(110, dtype=np.uint8)
            for ib, (grid_indices, signs32, _scale) in enumerate(packed):
                for k, gi in enumerate(grid_indices):
                    out[2 + 8 * ib + k] = gi & 255
                    out[2 + 64 + (ib * 8 + k) // 8] |= ((gi >> 8) << ((ib * 8 + k) % 8))
                out[74 + 4 * ib:74 + 4 * ib + 4] = np.array(signs32, dtype=np.uint8)
            out[0:2] = np.asarray(_f16le(d * 1.033))
            for ib in range(0, 8, 2):
                l1 = max(0, min(15, _ni(0.5 * ((1.0 / d) * scales[ib] - 1))))
                l2 = max(0, min(15, _ni(0.5 * ((1.0 / d) * scales[ib + 1] - 1))))
                out[106 + ib // 2] = l1 | (l2 << 4)
        out_blocks.append(out)
    return np.concatenate(out_blocks).tobytes() if out_blocks else b""

def _dequant_iq3_generic(data, *, type_size, grid_table, kind):
    b = _blocks(data, type_size)
    grid = np.array(grid_table, dtype=np.float32)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    if kind == 'xxs':
        qs = b[:, 2:66]
        ss = b[:, 66:98].view(np.uint32).reshape(-1, 8)
        for ib32 in range(8):
            db = d * (np.float32(0.5) + (ss[:, ib32] >> np.uint32(28)).astype(np.float32)) * np.float32(0.5)
            for l in range(4):
                signs = _KSIGNS_IQ2XS[((ss[:, ib32] >> np.uint32(7 * l)) & np.uint32(127)).astype(int)]
                g1 = grid[qs[:, 8 * ib32 + 2 * l]].astype(np.float32)
                g2 = grid[qs[:, 8 * ib32 + 2 * l + 1]].astype(np.float32)
                out[:, 32 * ib32 + 8 * l:32 * ib32 + 8 * l + 4] = db[:, None] * g1 * np.where((signs[:, None] & _KMASK_IQ2XS[None, :4]).astype(bool), np.float32(-1.0), np.float32(1.0))
                out[:, 32 * ib32 + 8 * l + 4:32 * ib32 + 8 * l + 8] = db[:, None] * g2 * np.where((signs[:, None] & _KMASK_IQ2XS[None, 4:]).astype(bool), np.float32(-1.0), np.float32(1.0))
    else:
        qs = b[:, 2:66]; qh = b[:, 66:74]; signs = b[:, 74:106]; scales = b[:, 106:110]
        for ib32 in range(0, 8, 2):
            db1 = d * (np.float32(1.0) + np.float32(2.0) * (scales[:, ib32 // 2] & 15).astype(np.float32))
            db2 = d * (np.float32(1.0) + np.float32(2.0) * (scales[:, ib32 // 2] >> 4).astype(np.float32))
            for l in range(4):
                g1 = grid[qs[:, 8 * ib32 + 2 * l].astype(int) | ((qh[:, ib32].astype(int) << (8 - 2 * l)) & 256)].astype(np.float32)
                g2 = grid[qs[:, 8 * ib32 + 2 * l + 1].astype(int) | ((qh[:, ib32].astype(int) << (7 - 2 * l)) & 256)].astype(np.float32)
                mask = (signs[:, 4 * ib32 + l][:, None] & _KMASK_IQ2XS[None, :4]).astype(bool)
                out[:, 32 * ib32 + 8 * l:32 * ib32 + 8 * l + 4] = db1[:, None] * g1 * np.where(mask, np.float32(-1.0), np.float32(1.0))
                mask2 = (signs[:, 4 * ib32 + l][:, None] & _KMASK_IQ2XS[None, 4:]).astype(bool)
                out[:, 32 * ib32 + 8 * l + 4:32 * ib32 + 8 * l + 8] = db1[:, None] * g2 * np.where(mask2, np.float32(-1.0), np.float32(1.0))
            for l in range(4):
                g1 = grid[qs[:, 8 * ib32 + 8 + 2 * l].astype(int) | ((qh[:, ib32 + 1].astype(int) << (8 - 2 * l)) & 256)].astype(np.float32)
                g2 = grid[qs[:, 8 * ib32 + 8 + 2 * l + 1].astype(int) | ((qh[:, ib32 + 1].astype(int) << (7 - 2 * l)) & 256)].astype(np.float32)
                mask = (signs[:, 4 * ib32 + 4 + l][:, None] & _KMASK_IQ2XS[None, :4]).astype(bool)
                out[:, 32 * ib32 + 32 + 8 * l:32 * ib32 + 32 + 8 * l + 4] = db2[:, None] * g1 * np.where(mask, np.float32(-1.0), np.float32(1.0))
                mask2 = (signs[:, 4 * ib32 + 4 + l][:, None] & _KMASK_IQ2XS[None, 4:]).astype(bool)
                out[:, 32 * ib32 + 32 + 8 * l + 4:32 * ib32 + 32 + 8 * l + 8] = db2[:, None] * g2 * np.where(mask2, np.float32(-1.0), np.float32(1.0))
    return out.reshape(-1)


def dequant_iq3_xxs(data: bytes) -> np.ndarray:
    from iq_grids_data import iq3xxs_grid
    return _dequant_iq3_generic(data, type_size=98, grid_table=iq3xxs_grid, kind='xxs')


def dequant_iq3_s(data: bytes) -> np.ndarray:
    from iq_grids_data import iq3s_grid
    return _dequant_iq3_generic(data, type_size=110, grid_table=iq3s_grid, kind='s')
