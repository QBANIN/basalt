"""IQ2_XXS/IQ2_XS/IQ2_S — transcribed from ggml/src/ggml-quants.c @ llama.cpp pin 3cf03257."""

from __future__ import annotations

import numpy as np
from .common import (_KSIGNS_IQ2XS, _KMASK_IQ2XS, _abs_with_signs, _blocks, _f16le,
                     _iq2_find_best_neighbour, _iq2_grid, _make_qp_quants, _ni)



def iq2_xxs(x: np.ndarray, quant_weights: np.ndarray | None = None) -> bytes:
    """IQ2_XXS: 32-value sub-blocks, make_qp_quants seed, search -6..6 step 0.1."""
    return _iq2_quant(x, quant_weights, sub=32, grid='iq2_xxs', search=range(-6, 7),
                      seed='qp', parity_flip=True, kind='xxs')


def iq2_xs(x: np.ndarray, quant_weights: np.ndarray | None = None) -> bytes:
    """IQ2_XS: 16-value sub-blocks, max/(2*kMaxQ-1) seed, search -9..9 step 0.1."""
    return _iq2_quant(x, quant_weights, sub=16, grid='iq2_xs', search=range(-9, 10),
                      seed='max', parity_flip=True, kind='xs')


def iq2_s(x: np.ndarray, quant_weights: np.ndarray | None = None) -> bytes:
    """IQ2_S: 16-value sub-blocks, no parity flip, d stored with 0.9875 fudge."""
    return _iq2_quant(x, quant_weights, sub=16, grid='iq2_s', search=range(-9, 10),
                      seed='max', parity_flip=False, kind='s')


def _iq2_quant(x, quant_weights, *, sub, grid, search, seed, parity_flip, kind):
    arr = np.asarray(x, dtype=np.float32)
    grid_arr, kmap, neighbours = _iq2_grid(grid)
    kMaxQ = 3
    out_blocks = []
    for start in range(0, arr.size, 256):
        blk = arr[start:start + 256].astype(np.float64)
        qw = None if quant_weights is None else np.asarray(quant_weights, dtype=np.float64)[start:start + 256]
        sumx2 = float(np.sum(blk ** 2))
        sigma2 = sumx2 / 256.0 if kind != 's' else 2.0 * sumx2 / 256.0
        scales = np.zeros(256 // sub)
        max_scale = 0.0
        packed = []
        for ib in range(256 // sub):
            xb = blk[ib * sub:(ib + 1) * sub]
            qwi = np.ones(sub) if qw is None else qw[ib * sub:(ib + 1) * sub]
            if kind == 's':
                weight = 0.25 * sigma2 + xb ** 2 if qw is None else qwi * np.sqrt(sigma2 + xb ** 2)
            else:
                weight = qwi * np.sqrt(sigma2 + xb ** 2)
            waux = np.sqrt(weight)
            xval, block_signs = _abs_with_signs(xb, weight, parity_flip=parity_flip)
            if float(xval.max(initial=0.0)) < (1e-8 if kind == 's' else 1e-15):
                scales[ib] = 0.0
                packed.append((np.zeros(sub, dtype=int), block_signs, 0.0))
                continue
            L = np.zeros(sub, dtype=int)
            if seed == 'qp':
                scale = _make_qp_quants(sub, kMaxQ + 1, xval, weight)
                eff_max = scale * kMaxQ
                if eff_max <= 0:
                    scales[ib] = 0.0
                    packed.append((np.zeros(sub, dtype=int), block_signs, 0.0))
                    continue
                denom = eff_max
            else:
                scale = float(xval.max()) / (2 * kMaxQ - 1)
                denom = float(xval.max())
            best = 0.0
            is_on_grid = [True] * (sub // 8)
            for is_ in search:
                idv = (2 * kMaxQ - 1 + is_ * 0.1) / denom
                this_scale = 1.0 / idv
                Laux = np.zeros(sub, dtype=int)
                aux_on = [True] * (sub // 8)
                for k in range(sub // 8):
                    for i in range(8):
                        Laux[8 * k + i] = max(0, min(kMaxQ - 1, _ni(0.5 * (idv * xval[8 * k + i] - 1))))
                    u = sum(int(Laux[8 * k + i]) << (2 * i) for i in range(8))
                    if u in kmap:
                        _iq2_find_best_neighbour([kmap[u]], grid_arr, xval[8 * k:8 * k + 8], waux[8 * k:8 * k + 8], this_scale, Laux[8 * k:8 * k + 8])
                    else:
                        aux_on[k] = False
                        _iq2_find_best_neighbour(neighbours[u], grid_arr, xval[8 * k:8 * k + 8], waux[8 * k:8 * k + 8], this_scale, Laux[8 * k:8 * k + 8])
                sumqx = sum(float(waux[i] ** 2) * xval[i] * (2 * Laux[i] + 1) for i in range(sub))
                sumq2 = sum(float(waux[i] ** 2) * (2 * Laux[i] + 1) ** 2 for i in range(sub))
                if sumq2 > 0 and sumqx * sumqx > best * sumq2:
                    scale = sumqx / sumq2; best = scale * sumqx
                    L = Laux.copy(); is_on_grid = list(aux_on)
            n_off = sum(1 for v in is_on_grid if not v)
            if n_off > 0 and scale > 0:
                idv = 1.0 / scale
                for k in range(sub // 8):
                    if is_on_grid[k]:
                        continue
                    for i in range(8):
                        L[8 * k + i] = max(0, min(kMaxQ - 1, _ni(0.5 * (idv * xval[8 * k + i] - 1))))
                    u = sum(int(L[8 * k + i]) << (2 * i) for i in range(8))
                    if u not in kmap:
                        _iq2_find_best_neighbour(neighbours[u], grid_arr, xval[8 * k:8 * k + 8], waux[8 * k:8 * k + 8], scale, L[8 * k:8 * k + 8])
                sumqx = sum(float(waux[i] ** 2) * xval[i] * (2 * L[i] + 1) for i in range(sub))
                sumq2 = sum(float(waux[i] ** 2) * (2 * L[i] + 1) ** 2 for i in range(sub))
                if sumq2 > 0:
                    scale = sumqx / sumq2
            if scale < 0:
                scale = -scale
                block_signs = [(~s) & (127 if parity_flip else 255) for s in block_signs]
            packed.append((L, block_signs, scale))
            scales[ib] = scale
            max_scale = max(max_scale, scale)
        if not max_scale:
            out_blocks.append(np.zeros(66 if kind == 'xxs' else 74 if kind == 'xs' else 82, dtype=np.uint8))
            continue
        d = max_scale / 31.0
        out = np.zeros(66 if kind == 'xxs' else 74 if kind == 'xs' else 82, dtype=np.uint8)
        if kind == 'xxs':
            q2 = np.zeros(16, dtype=np.uint32)
            for ib, (L, block_signs, _scale) in enumerate(packed):
                if _scale == 0.0:
                    continue
                for k in range(4):
                    u = sum(int(L[8 * k + i]) << (2 * i) for i in range(8))
                    q2[2 * ib] |= np.uint32(kmap[u]) << np.uint32(8 * k)
                    q2[2 * ib + 1] |= np.uint32(block_signs[k]) << np.uint32(7 * k)
            for ib in range(8):
                l = max(0, min(15, _ni(0.5 * ((1.0 / d) * scales[ib] - 1))))
                q2[2 * ib + 1] |= np.uint32(l) << np.uint32(28)
            out[2:66] = q2.view(np.uint8)
        elif kind == 'xs':
            q2 = np.zeros(32, dtype=np.uint16)
            for ib, (L, block_signs, _scale) in enumerate(packed):
                if _scale == 0.0:
                    continue
                for k in range(2):
                    u = sum(int(L[8 * k + i]) << (2 * i) for i in range(8))
                    q2[2 * ib + k] = kmap[u] | (block_signs[k] << 9)
            for ib in range(16):
                l = max(0, min(15, _ni(0.5 * ((1.0 / d) * scales[ib] - 1))))
                if ib % 2 == 0:
                    out[66 + ib // 2] = l
                else:
                    out[66 + ib // 2] |= l << 4
            out[2:66] = q2.view(np.uint8)
        else:  # iq2_s
            for ib, (L, block_signs, _scale) in enumerate(packed):
                if _scale == 0.0:
                    continue
                for k in range(2):
                    i8 = 2 * ib + k
                    u = sum(int(L[8 * k + i]) << (2 * i) for i in range(8))
                    gi = kmap[u]
                    out[2 + i8] = gi & 255
                    out[2 + 64 + i8 // 4] |= ((gi >> 8) << (2 * (i8 % 4)))
                    out[2 + 32 + i8] = block_signs[k] & 0xFF
            for ib in range(16):
                l = max(0, min(15, _ni(0.5 * ((1.0 / d) * scales[ib] - 1))))
                if ib % 2 == 0:
                    out[74 + ib // 2] = l
                else:
                    out[74 + ib // 2] |= l << 4
            out[0:2] = _f16le(d * 0.9875)
        out[0:2] = np.asarray(_f16le(d))
        out_blocks.append(out)
    return np.concatenate(out_blocks).tobytes() if out_blocks else b""

def _dequant_iq2_xxs(data):
    b = _blocks(data, 66)
    grid = np.array([[2 * ((kgrid_2bit_256[k] >> (2 * i)) & 3) + 1 for i in range(8)] for k in range(256)],
                    dtype=np.int8)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    qs32 = b[:, 2:].view(np.uint32).reshape(-1, 8, 4)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for ib32 in range(8):
        aux = qs32[:, ib32]
        db = d * (0.5 + ((aux[:, 1] >> np.uint32(28)).astype(np.float32))) * np.float32(0.25)
        for l in range(4):
            idx = np.ascontiguousarray(aux[:, 0]).view(np.uint8).reshape(-1, 4)[:, l]
            signs = _KSIGNS_IQ2XS[((aux[:, 1] >> np.uint32(7 * l)) & np.uint32(127)).astype(int)]
            vals = grid[idx].astype(np.float32) * np.where((signs[:, None] & _KMASK_IQ2XS[None, :]).astype(bool), -1.0, 1.0)
            out[:, 32 * ib32 + 8 * l:32 * ib32 + 8 * l + 8] = db[:, None] * vals
    return out.reshape(-1)


def dequant_iq2_xxs(data: bytes) -> np.ndarray:
    from iq_grids_data import iq2xxs_grid
    b = _blocks(data, 66)
    grid = np.array(iq2xxs_grid, dtype=np.float32)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    qs32 = b[:, 2:66].reshape(-1, 8, 8).view(np.uint32)[:, :, :4]
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for ib32 in range(8):
        aux = qs32[:, ib32]
        db = d * (np.float32(0.5) + (aux[:, 1] >> np.uint32(28)).astype(np.float32)) * np.float32(0.25)
        for l in range(4):
            idx = np.ascontiguousarray(aux[:, 0]).view(np.uint8).reshape(-1, 4)[:, l]
            signs = _KSIGNS_IQ2XS[((aux[:, 1] >> np.uint32(7 * l)) & np.uint32(127)).astype(int)]
            vals = grid[idx].astype(np.float32) * np.where((signs[:, None] & _KMASK_IQ2XS[None, :]).astype(bool), np.float32(-1.0), np.float32(1.0))
            out[:, 32 * ib32 + 8 * l:32 * ib32 + 8 * l + 8] = db[:, None] * vals
    return out.reshape(-1)


def _dequant_iq2_generic(data, *, type_size, grid_table, with_signs, grid_bits, scale_offset):
    from iq_grids_data import iq2xs_grid, iq2s_grid
    grid = np.array(iq2xs_grid if grid_bits == 512 else iq2s_grid, dtype=np.float32)
    b = _blocks(data, type_size)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    if with_signs:  # iq2_s: d, qs[64] (indices[32] + signs[32]), qh[8], scales[8]
        qs = b[:, 2:34]; signs = b[:, 34:66]; qh = b[:, 66:74]; scales = b[:, 74:82]
        for ib32 in range(8):
            db = [d * (np.float32(0.5) + (scales[:, ib32] & 15).astype(np.float32)) * np.float32(0.25),
                  d * (np.float32(0.5) + (scales[:, ib32] >> 4).astype(np.float32)) * np.float32(0.25)]
            for l in range(4):
                gi = qs[:, 4 * ib32 + l].astype(int) | ((qh[:, ib32].astype(int) << (8 - 2 * l)) & 0x300)
                sgn = _KSIGNS_IQ2XS[np.minimum(signs[:, 4 * ib32 + l].astype(int), 127)] if False else None
                vals = grid[gi].astype(np.float32)
                # signs byte is raw (0..255); dequant uses ksigns_iq2xs[signs[l] & 127]? C: signs[l] & kmask
                mask = (signs[:, 4 * ib32 + l][:, None] & _KMASK_IQ2XS[None, :]).astype(bool)
                out[:, 32 * ib32 + 8 * l:32 * ib32 + 8 * l + 8] = db[l // 2][:, None] * vals * np.where(mask, np.float32(-1.0), np.float32(1.0))
    else:  # iq2_xs: d(2) qs[32] uint16, scales[8]
        qs16 = b[:, 2:66].view(np.uint16).reshape(-1, 32)
        scales = b[:, 66:74]
        for ib32 in range(8):
            db = [d * (np.float32(0.5) + (scales[:, ib32] & 15).astype(np.float32)) * np.float32(0.25),
                  d * (np.float32(0.5) + (scales[:, ib32] >> 4).astype(np.float32)) * np.float32(0.25)]
            for l in range(4):
                gi = (qs16[:, 4 * ib32 + l] & np.uint16(511)).astype(int)
                signs = _KSIGNS_IQ2XS[(qs16[:, 4 * ib32 + l] >> np.uint16(9)).astype(int)]
                vals = grid[gi].astype(np.float32) * np.where((signs[:, None] & _KMASK_IQ2XS[None, :]).astype(bool), np.float32(-1.0), np.float32(1.0))
                out[:, 32 * ib32 + 8 * l:32 * ib32 + 8 * l + 8] = db[l // 2][:, None] * vals
    return out.reshape(-1)


def dequant_iq2_xs(data: bytes) -> np.ndarray:
    return _dequant_iq2_generic(data, type_size=74, grid_table=None, with_signs=False, grid_bits=512, scale_offset=66)


def dequant_iq2_s(data: bytes) -> np.ndarray:
    return _dequant_iq2_generic(data, type_size=82, grid_table=None, with_signs=True, grid_bits=1024, scale_offset=106)
