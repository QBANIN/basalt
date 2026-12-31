"""Split from quant_new.py (ggml-quants.c @ pin 3cf03257)."""
import numpy as np
from quant_helpers import *  # noqa: F401,F403
from quant_iq_common import *  # noqa: F401,F403
def _iq3_subblock(xb, weight, pos_grid, code_index, nwant, parity, candidates, step, eps, refine_all):
    size = len(xb)
    waux = np.sqrt(np.asarray(weight, dtype=F))
    xval = np.zeros(size, dtype=F)
    signs = []
    for k in range(size // 8):
        xv, s = _fold_signs(xb[8 * k:8 * k + 8], weight[8 * k:8 * k + 8], parity)
        xval[8 * k:8 * k + 8] = xv
        signs.append(s & 127 if parity else s)
    mx = float(np.max(xval)) if size else 0.0
    if eps and mx < eps:
        return F(0), [0] * size, signs
    if not mx:
        return F(0), [0] * size, signs
    L = [0] * size
    best = F(0)
    scale = F(mx) / F(15)
    is_on_grid = [True] * (size // 4)
    for is_ in range(-candidates, candidates + 1):
        idv = F(15 + is_ * step) / F(mx)
        this_scale = F(1) / idv
        Laux = [0] * size
        on_grid_aux = [True] * (size // 4)
        for k in range(size // 4):
            for i in range(4):
                Laux[4 * k + i] = int(_clamp(int(_nearest(F(0.5) * (idv * xval[4 * k + i] - F(1)))), 0, 7))
            gi = code_index.get(_pack_code(Laux[4 * k:4 * k + 4], 3))
            if gi is None:
                on_grid_aux[k] = False
                gi = _best_neighbour(_neighbours(pos_grid, _pack_code(Laux[4 * k:4 * k + 4], 3), nwant),
                                     pos_grid, xval[4 * k:4 * k + 4], waux[4 * k:4 * k + 4], this_scale)
                Laux[4 * k:4 * k + 4] = [(int(pos_grid[gi, i]) - 1) // 2 for i in range(4)]
        sumqx = sumq2 = F(0)
        for i in range(size):
            q = F(2 * Laux[i] + 1)
            sumqx += weight[i] * xval[i] * q; sumq2 += weight[i] * q * q
        if sumq2 > 0 and sumqx * sumqx > best * sumq2:
            scale = sumqx / sumq2; best = scale * sumqx
            L = Laux.copy(); is_on_grid = on_grid_aux.copy()
    if any(not g for g in is_on_grid) and scale > 0:
        idv = F(1) / F(scale)
        for k in range(size // 4):
            if is_on_grid[k] and not refine_all:
                continue
            for i in range(4):
                L[4 * k + i] = int(_clamp(int(_nearest(F(0.5) * (idv * xval[4 * k + i] - F(1)))), 0, 7))
            gi = code_index.get(_pack_code(L[4 * k:4 * k + 4], 3))
            if gi is None:
                gi = _best_neighbour(_neighbours(pos_grid, _pack_code(L[4 * k:4 * k + 4], 3), nwant),
                                     pos_grid, xval[4 * k:4 * k + 4], waux[4 * k:4 * k + 4], scale)
                L[4 * k:4 * k + 4] = [(int(pos_grid[gi, i]) - 1) // 2 for i in range(4)]
        sumqx = sumq2 = F(0)
        for i in range(size):
            q = F(2 * L[i] + 1)
            sumqx += weight[i] * xval[i] * q; sumq2 += weight[i] * q * q
        if sumq2 > 0:
            scale = sumqx / sumq2
    if scale < 0:
        scale = -scale
        signs = [(~s) & 127 if parity else (~s) & 255 for s in signs]
    return scale, L, signs


def iq3_xxs(x):
    b = _blocks(x, 256, "IQ3_XXS")
    pos_grid = _packed_pos(IQ3XXS_GRID, 4)
    code_index = _code_to_index(pos_grid, 4, 3)
    out = np.zeros((b.shape[0], 98), dtype=np.uint8)
    for i, row in enumerate(b):
        qs = np.zeros(96, dtype=np.uint8)
        scales_and_signs = np.zeros(8, dtype=np.uint32)
        scales = []
        sigma2 = F(2) * F(np.sum(np.asarray(row, dtype=F) ** 2)) / F(256)
        for ib in range(8):
            xb = row[32 * ib:32 * ib + 32]
            w = np.sqrt(sigma2 + np.asarray(xb, dtype=F) ** 2)
            sc, L, signs = _iq3_subblock(xb, w, pos_grid, code_index, 2, True, 15, F(0.2), F(1e-8), False)
            scales.append(sc)
            for k in range(8):
                qs[8 * ib + k] = code_index.get(_pack_code(L[4 * k:4 * k + 4], 3), 0)
            scales_and_signs[ib] = signs[0] | (signs[1] << 7) | (signs[2] << 14) | (signs[3] << 21)
        max_scale = max(scales) if scales else F(0)
        if not max_scale:
            continue
        d = F(max_scale) / F(31)
        out[i, :2] = np.array([d * F(1.0125)], dtype=np.float16).view(np.uint8)
        idv = F(1) / d
        for ib, sc in enumerate(scales):
            scales_and_signs[ib] |= np.uint32(int(_clamp(int(_nearest(F(0.5) * (idv * F(sc) - F(1)))), 0, 15))) << np.uint32(28)
        out[i, 2:66] = qs[:64]
        out[i, 66:] = scales_and_signs.view(np.uint8)
    return out.reshape(-1)


def iq3_s(x):
    b = _blocks(x, 256, "IQ3_S")
    pos_grid = _packed_pos(IQ3S_GRID, 4)
    code_index = _code_to_index(pos_grid, 4, 3)
    out = np.zeros((b.shape[0], 110), dtype=np.uint8)
    for i, row in enumerate(b):
        qs = np.zeros(64, dtype=np.uint8)
        qh = np.zeros(8, dtype=np.uint8)
        signs = np.zeros(32, dtype=np.uint8)
        sc_arr = np.zeros(4, dtype=np.uint8)
        scales = []
        sigma2 = F(2) * F(np.sum(np.asarray(row, dtype=F) ** 2)) / F(256)
        for ib in range(8):
            xb = row[32 * ib:32 * ib + 32]
            sc, L, sgn = _iq3_subblock(xb, np.sqrt(sigma2 + np.asarray(xb, dtype=F) ** 2), pos_grid, code_index, 3, False, 9, F(0.2), F(0), True)
            scales.append(sc)
            for k in range(8):
                gi = code_index.get(_pack_code(L[4 * k:4 * k + 4], 3), 0)
                qs[8 * ib + k] = gi & 255
                qh[ib] |= ((gi >> 8) << k)
            signs[4 * ib:4 * ib + 4] = sgn
        max_scale = max(scales) if scales else F(0)
        if not max_scale:
            continue
        d = F(max_scale) / F(31)
        out[i, :2] = np.array([d * F(1.033)], dtype=np.float16).view(np.uint8)
        idv = F(1) / d
        for ib in range(0, 8, 2):
            l1 = int(_clamp(int(_nearest(F(0.5) * (idv * F(scales[ib]) - F(1)))), 0, 15))
            l2 = int(_clamp(int(_nearest(F(0.5) * (idv * F(scales[ib + 1]) - F(1)))), 0, 15))
            sc_arr[ib // 2] = l1 | (l2 << 4)
        out[i, 2:66] = qs
        out[i, 66:74] = qh
        out[i, 74:106] = signs
        out[i, 106:] = sc_arr
    return out.reshape(-1)


def dequantize_iq3_xxs(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 98)
    grid = _grid_bytes(IQ3XXS_GRID, 4)
    out = np.empty((b.shape[0], 256), dtype=F)
    for i, blk in enumerate(b):
        d = float(blk[:2].copy().view(np.float16)[0])
        pos = 0
        for ib in range(8):
            aux = int.from_bytes(blk[2 + 64 + 4 * ib:2 + 64 + 4 * ib + 4], "little")
            db = d * (0.5 + ((aux >> 28) & 15)) * 0.5
            for l in range(4):
                sgn = KSIGNS_IQ2XS[(aux >> (7 * l)) & 127]
                g1, g2 = grid[blk[2 + 8 * ib + 2 * l]], grid[blk[2 + 8 * ib + 2 * l + 1]]
                for j in range(4):
                    out[i, pos + j] = db * g1[j] * (-1 if sgn & KMASK_IQ2XS[j] else 1)
                    out[i, pos + j + 4] = db * g2[j] * (-1 if sgn & KMASK_IQ2XS[j + 4] else 1)
                pos += 8
    return out.reshape(-1)


def dequantize_iq3_s(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 110)
    grid = _grid_bytes(IQ3S_GRID, 4)
    out = np.empty((b.shape[0], 256), dtype=F)
    for i, blk in enumerate(b):
        d = float(blk[:2].copy().view(np.float16)[0])
        qs, qh, signs = blk[2:66], blk[66:74], blk[74:106]
        pos = 0
        for ib2 in range(4):
            ib = 2 * ib2
            sc = blk[106 + ib2]
            for half, db in enumerate((d * (1 + 2 * (sc & 0xf)), d * (1 + 2 * (sc >> 4)))):
                for l in range(4):
                    qbase = 8 * (ib + half) + 2 * l
                    sgn = signs[4 * (ib + half) + l]
                    g1 = grid[int(qs[qbase]) | ((int(qh[ib + half]) << (8 - 2 * l)) & 256)]
                    g2 = grid[int(qs[qbase + 1]) | ((int(qh[ib + half]) << (7 - 2 * l)) & 256)]
                    for j in range(4):
                        out[i, pos + j] = db * g1[j] * (-1 if sgn & KMASK_IQ2XS[j] else 1)
                        out[i, pos + j + 4] = db * g2[j] * (-1 if sgn & KMASK_IQ2XS[j + 4] else 1)
                    pos += 8
    return out.reshape(-1)

__all__ = [n for n in list(globals()) if not n.startswith('__')]
