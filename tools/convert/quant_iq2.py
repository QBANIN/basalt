"""Split from quant_new.py (ggml-quants.c @ pin 3cf03257)."""
import numpy as np
from quant_helpers import *  # noqa: F401,F403
from quant_iq_common import *  # noqa: F401,F403
def _iq2_subblock(xb, weight, pos_grid, code_index, nwant, candidates, parity, eps, refine):
    """xb/weight: one 32 (IQ2_XXS) or 16 (IQ2_XS/IQ2_S) values. Returns (scale, L list, signs list)."""
    size = len(xb)
    waux = np.sqrt(np.asarray(weight, dtype=F))
    xval = np.zeros(size, dtype=F)
    signs = []
    for k in range(size // 8):
        xv, s = _fold_signs(xb[8 * k:8 * k + 8], weight[8 * k:8 * k + 8], parity)
        xval[8 * k:8 * k + 8] = xv
        signs.append(s & 127 if parity else s)
    mx = float(np.max(xval)) if size else 0.0
    if mx < eps:
        return F(0), [0] * size, signs
    L = [0] * size
    if size == 32 and not refine:  # IQ2_XXS: initial grid from make_qp_quants
        scale, Lqp = _make_qp_quants(xval, 4, weight)
        L = [int(v) for v in Lqp]
        eff_max = float(scale) * 3
        if eff_max <= 0:
            return F(0), [0] * size, signs
        best = F(0)
        for is_ in range(-6, 7):
            idv = F(5 + is_ * 0.1) / F(eff_max)
            this_scale = F(1) / idv
            Laux = [0] * size
            for k in range(size // 8):
                for i in range(8):
                    Laux[8 * k + i] = int(_clamp(int(_nearest(F(0.5) * (idv * xval[8 * k + i] - F(1)))), 0, 2))
                gi = code_index.get(_pack_code(Laux[8 * k:8 * k + 8], 2))
                if gi is None:
                    gi = _best_neighbour(_neighbours(pos_grid, _pack_code(Laux[8 * k:8 * k + 8], 2), nwant),
                                         pos_grid, xval[8 * k:8 * k + 8], waux[8 * k:8 * k + 8], this_scale)
                    Laux[8 * k:8 * k + 8] = [(int(pos_grid[gi, i]) - 1) // 2 for i in range(8)]
            sumqx = sumq2 = F(0)
            for i in range(size):
                q = F(2 * Laux[i] + 1)
                sumqx += weight[i] * xval[i] * q; sumq2 += weight[i] * q * q
            if sumq2 > 0 and sumqx * sumqx > best * sumq2:
                scale = sumqx / sumq2; best = scale * sumqx; L = Laux.copy()
        if scale > 0:
            idv = F(1) / F(scale)
            for k in range(size // 8):
                for i in range(8):
                    L[8 * k + i] = int(_clamp(int(_nearest(F(0.5) * (idv * xval[8 * k + i] - F(1)))), 0, 2))
                gi = code_index.get(_pack_code(L[8 * k:8 * k + 8], 2))
                if gi is None:
                    gi = _best_neighbour(_neighbours(pos_grid, _pack_code(L[8 * k:8 * k + 8], 2), nwant),
                                         pos_grid, xval[8 * k:8 * k + 8], waux[8 * k:8 * k + 8], scale)
                    L[8 * k:8 * k + 8] = [(int(pos_grid[gi, i]) - 1) // 2 for i in range(8)]
            sumqx = sumq2 = F(0)
            for i in range(size):
                q = F(2 * L[i] + 1)
                sumqx += weight[i] * xval[i] * q; sumq2 += weight[i] * q * q
            if sumq2 > 0:
                scale = sumqx / sumq2
    else:  # IQ2_XS / IQ2_S: scale search over 19 candidates, then on-grid refinement
        scale = F(mx) / F(5)
        best = F(0)
        is_on_grid = [True] * (size // 8)
        for is_ in range(-9, 10):
            idv = F(5 + is_ * 0.1) / F(mx)
            this_scale = F(1) / idv
            Laux = [0] * size
            on_grid_aux = [True] * (size // 8)
            for k in range(size // 8):
                for i in range(8):
                    Laux[8 * k + i] = int(_clamp(int(_nearest(F(0.5) * (idv * xval[8 * k + i] - F(1)))), 0, 2))
                gi = code_index.get(_pack_code(Laux[8 * k:8 * k + 8], 2))
                if gi is None:
                    on_grid_aux[k] = False
                    gi = _best_neighbour(_neighbours(pos_grid, _pack_code(Laux[8 * k:8 * k + 8], 2), nwant),
                                         pos_grid, xval[8 * k:8 * k + 8], waux[8 * k:8 * k + 8], this_scale)
                    Laux[8 * k:8 * k + 8] = [(int(pos_grid[gi, i]) - 1) // 2 for i in range(8)]
            sumqx = sumq2 = F(0)
            for i in range(size):
                q = F(2 * Laux[i] + 1)
                sumqx += weight[i] * xval[i] * q; sumq2 += weight[i] * q * q
            if sumq2 > 0 and sumqx * sumqx > best * sumq2:
                scale = sumqx / sumq2; best = scale * sumqx
                L = Laux.copy(); is_on_grid = on_grid_aux.copy()
        if any(not g for g in is_on_grid) and scale > 0:
            idv = F(1) / F(scale)
            for k in range(size // 8):
                if is_on_grid[k]:
                    continue
                for i in range(8):
                    L[8 * k + i] = int(_clamp(int(_nearest(F(0.5) * (idv * xval[8 * k + i] - F(1)))), 0, 2))
                gi = code_index.get(_pack_code(L[8 * k:8 * k + 8], 2))
                if gi is None:
                    gi = _best_neighbour(_neighbours(pos_grid, _pack_code(L[8 * k:8 * k + 8], 2), nwant),
                                         pos_grid, xval[8 * k:8 * k + 8], waux[8 * k:8 * k + 8], scale)
                    L[8 * k:8 * k + 8] = [(int(pos_grid[gi, i]) - 1) // 2 for i in range(8)]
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


def _iq2_quantize(x, block, pos_grid, code_index, nwant, parity, eps, refine, sigma2_fn, s_weight=False, imatrix=False):
    b = _blocks(x, 256, "IQ2")
    out = np.zeros((b.shape[0], block), dtype=np.uint8)
    for i, row in enumerate(b):
        sigma2 = sigma2_fn(row)
        scales = []
        if block == 66:  # IQ2_XXS: uint32 q2 array, 4 groups of 8 per 32
            q2 = np.zeros(16, dtype=np.uint32)
            for ib in range(8):
                xb = row[32 * ib:32 * ib + 32]
                w = np.sqrt(F(sigma2) + np.asarray(xb, dtype=F) ** 2)
                sc, L, signs = _iq2_subblock(xb, w, pos_grid, code_index, nwant, None, parity, eps, refine)
                scales.append(sc)
                for k in range(4):
                    gi = code_index.get(_pack_code(L[8 * k:8 * k + 8], 2), 0)
                    q2[2 * ib] |= np.uint32(gi) << np.uint32(8 * k)
                    q2[2 * ib + 1] |= np.uint32(signs[k]) << np.uint32(7 * k)
            max_scale = max(scales) if scales else F(0)
            if not max_scale:
                continue
            d = F(max_scale) / F(31)
            out[i, :2] = np.array([d], dtype=np.float16).view(np.uint8)
            idv = F(1) / d
            for ib, sc in enumerate(scales):
                q2[2 * ib + 1] |= np.uint32(int(_clamp(int(_nearest(F(0.5) * (idv * F(sc) - F(1)))), 0, 15))) << np.uint32(28)
            out[i, 2:] = q2.view(np.uint8)
        elif block == 74:  # IQ2_XS: uint16 q2 array + packed 4-bit scales
            q2 = np.zeros(32, dtype=np.uint16)
            sc_arr = np.zeros(8, dtype=np.uint8)
            for ib in range(16):
                xb = row[16 * ib:16 * ib + 16]
                w = np.sqrt(F(sigma2) + np.asarray(xb, dtype=F) ** 2)
                sc, L, signs = _iq2_subblock(xb, w, pos_grid, code_index, nwant, None, parity, eps, refine)
                scales.append(sc)
                for k in range(2):
                    gi = code_index.get(_pack_code(L[8 * k:8 * k + 8], 2), 0)
                    q2[2 * ib + k] = gi | (signs[k] << 9)
            max_scale = max(scales) if scales else F(0)
            if not max_scale:
                continue
            d = F(max_scale) / F(31)
            out[i, :2] = np.array([d], dtype=np.float16).view(np.uint8)
            idv = F(1) / d
            for ib, sc in enumerate(scales):
                l = int(_clamp(int(_nearest(F(0.5) * (idv * F(sc) - F(1)))), 0, 15))
                if ib % 2 == 0:
                    sc_arr[ib // 2] = l
                else:
                    sc_arr[ib // 2] |= l << 4
            out[i, 2:66] = q2.view(np.uint8)
            out[i, 66:] = sc_arr
        else:  # IQ2_S (82): qs[64] low byte + qh bits, signs in qs[32:], scales packed
            qs = np.zeros(64, dtype=np.uint8)
            qh = np.zeros(8, dtype=np.uint8)
            sc_arr = np.zeros(8, dtype=np.uint8)
            for ib in range(16):
                xb = row[16 * ib:16 * ib + 16]
                w = (np.sqrt(F(sigma2) + np.asarray(xb, dtype=F) ** 2) if imatrix else F(0.25) * F(sigma2) + np.asarray(xb, dtype=F) ** 2) if s_weight else np.sqrt(F(sigma2) + np.asarray(xb, dtype=F) ** 2)
                sc, L, signs = _iq2_subblock(xb, w, pos_grid, code_index, nwant, None, parity, eps, refine)
                scales.append(sc)
                for k in range(2):
                    gi = code_index.get(_pack_code(L[8 * k:8 * k + 8], 2), 0)
                    i8 = 2 * ib + k
                    qs[i8] = gi & 255
                    qh[i8 // 4] |= ((gi >> 8) << (2 * (i8 % 4)))
                    qs[32 + i8] = signs[k]
            max_scale = max(scales) if scales else F(0)
            if not max_scale:
                continue
            d = F(max_scale) / F(31)
            out[i, :2] = np.array([d * F(0.9875)], dtype=np.float16).view(np.uint8)
            idv = F(1) / d
            for ib, sc in enumerate(scales):
                l = int(_clamp(int(_nearest(F(0.5) * (idv * F(sc) - F(1)))), 0, 15))
                if ib % 2 == 0:
                    sc_arr[ib // 2] = l
                else:
                    sc_arr[ib // 2] |= l << 4
            out[i, 2:66] = qs
            out[i, 66:74] = qh
            out[i, 74:] = sc_arr
    return out.reshape(-1)


def _iq2_grid(codes):
    pos = _grid_pos(codes, 8, 2)
    return pos, _code_to_index(pos, 8, 2)

__all__ = [n for n in list(globals()) if not n.startswith('__')]
