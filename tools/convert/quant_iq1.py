"""Split from quant_new.py (ggml-quants.c @ pin 3cf03257)."""
import numpy as np
from quant_helpers import *  # noqa: F401,F403
from quant_iq_common import *  # noqa: F401,F403
def _iq1_neighbour(neighbours, pos_grid, xb, weight, scale, xg):
    best_score, best_idx = None, -1
    for idx in neighbours:
        d2 = 0.0
        for j in range(8):
            q = xg[(int(pos_grid[idx, j]) - 1) // 2]
            d2 += float(weight[j]) * (float(scale) * q - float(xb[j])) ** 2
        if best_score is None or d2 < best_score:
            best_score, best_idx = d2, idx
    return best_idx


def _iq1_sort(xb, weight):
    order = np.argsort(np.asarray(xb, dtype=F), kind="stable")
    sumx = np.zeros(len(xb) + 1, dtype=F); sumw = np.zeros(len(xb) + 1, dtype=F)
    for j, idx in enumerate(order):
        sumx[j + 1] = sumx[j] + weight[idx] * xb[idx]
        sumw[j + 1] = sumw[j] + weight[idx]
    return order, sumx, sumw


def iq1_s(x):
    b = _blocks(x, 256, "IQ1_S")
    pos_grid = _grid_pos(KGRID_1BIT_2048, 8, 2)
    code_index = _code_to_index(pos_grid, 8, 2)
    xp = np.array([-1 + 0.125, 0.125, 1 + 0.125], dtype=F)
    xm = np.array([-1 - 0.125, -0.125, 1 - 0.125], dtype=F)
    out = np.zeros((b.shape[0], 50), dtype=np.uint8)
    for i, row in enumerate(b):
        sigma2 = F(2) * np.sum(np.asarray(row, dtype=F) ** 2) / F(256)
        qs = np.zeros(32, dtype=np.uint8); qh = np.zeros(8, dtype=np.uint16)
        scales, shifts = [], []
        for ib in range(8):
            xb = np.asarray(row[32 * ib:32 * ib + 32], dtype=F)
            weight = np.sqrt(F(sigma2) + xb ** 2)
            if float(np.max(np.abs(xb))) < 1e-12:
                scales.append(F(0)); shifts.append(1); continue
            order, sumx, sumw = _iq1_sort(xb, weight)
            best_score, scale, besti1, besti2, best_shift = -1e30, float(np.max(np.abs(xb))), -1, -1, 0
            for i1 in range(33):
                for i2 in range(i1, 33):
                    for xx, sh in ((xp, 1), (xm, -1)):
                        sqx = sumx[i1] * xx[0] + (sumx[i2] - sumx[i1]) * xx[1] + (sumx[32] - sumx[i2]) * xx[2]
                        sq2 = sumw[i1] * xx[0] ** 2 + (sumw[i2] - sumw[i1]) * xx[1] ** 2 + (sumw[32] - sumw[i2]) * xx[2] ** 2
                        if sq2 > 0 and sqx * sqx > best_score * sq2:
                            scale, best_score, besti1, besti2, best_shift = sqx / sq2, (sqx / sq2) * sqx, i1, i2, sh
            if besti1 < 0 or best_shift == 0:
                scales.append(F(0)); shifts.append(1); continue
            L = [0] * 32
            for j in range(besti1): L[int(order[j])] = 0
            for j in range(besti1, besti2): L[int(order[j])] = 1
            for j in range(besti2, 32): L[int(order[j])] = 2
            if scale < 0:
                L = [2 - v for v in L]; scale = -scale; best_shift = -best_shift
            xx = xp if best_shift == 1 else xm
            index, all_on_grid = [], True
            for k in range(4):
                u = _pack_code(L[8 * k:8 * k + 8], 2)
                gi = code_index.get(u)
                if gi is None:
                    all_on_grid = False
                    gi = _iq1_neighbour(_neighbours(pos_grid, u, 3), pos_grid, xb[8 * k:8 * k + 8], weight[8 * k:8 * k + 8], scale, xx)
                    L[8 * k:8 * k + 8] = [(int(pos_grid[gi, j]) - 1) // 2 for j in range(8)]
                index.append(gi)
            if not all_on_grid:
                sqx = sq2 = F(0)
                for k, gi in enumerate(index):
                    for j in range(8):
                        q = xx[(int(pos_grid[gi, j]) - 1) // 2]
                        sqx += weight[8 * k + j] * q * xb[8 * k + j]; sq2 += weight[8 * k + j] * q * q
                if sqx > 0 and sq2 > 0:
                    scale = sqx / sq2
            h = 0
            for k, gi in enumerate(index):
                qs[4 * ib + k] = gi & 255
                h |= (gi >> 8) << (3 * k)
            qh[ib] = h
            scales.append(F(scale)); shifts.append(best_shift)
        max_scale = max(scales) if scales else F(0)
        if not max_scale:
            continue
        d = F(max_scale) / F(15)
        out[i, :2] = np.array([d * F(1.125)], dtype=np.float16).view(np.uint8)
        idv = F(1) / d
        for ib, sc in enumerate(scales):
            l = int(_clamp(int(_nearest(F(0.5) * (idv * F(sc) - F(1)))), 0, 7))
            if shifts[ib] == -1:
                l |= 8
            qh[ib] |= np.uint16(l) << np.uint16(12)
        out[i, 2:34] = qs
        out[i, 34:] = qh.view(np.uint8)
    return out.reshape(-1)


def iq1_m(x):
    b = _blocks(x, 256, "IQ1_M")
    pos_grid = _grid_pos(KGRID_1BIT_2048, 8, 2)
    code_index = _code_to_index(pos_grid, 8, 2)
    xp = np.array([-1 + 0.125, 0.125, 1 + 0.125], dtype=F)
    xm = np.array([-1 - 0.125, -0.125, 1 - 0.125], dtype=F)
    masks = (0x00, 0x80, 0x08, 0x88)
    out = np.zeros((b.shape[0], 56), dtype=np.uint8)
    for i, row in enumerate(b):
        qs = np.zeros(32, dtype=np.uint8); qh = np.zeros(16, dtype=np.uint8)
        sc = np.zeros(4, dtype=np.uint16)
        scales, shifts = [], []
        sigma2 = F(2) * F(np.sum(np.asarray(row, dtype=F) ** 2)) / F(256)
        for ib in range(16):
            xb = np.asarray(row[16 * ib:16 * ib + 16], dtype=F)
            weight = np.sqrt(sigma2 + xb ** 2)
            if float(np.max(np.abs(xb))) < 1e-7:
                scales.append(F(0)); shifts.append(0); continue
            order, sumx, sumw = _iq1_sort(xb, weight)
            best_score, scale, besti1, besti2, best_k = -1e30, float(np.max(np.abs(xb))), -1, -1, -1
            # sumqx/sumq2 per combo k: first half uses xp if k<2 else xm; second half xp if k even else xm
            def _xx(k, half):
                return xp if (half == 0 and k < 2) or (half == 1 and k % 2 == 0) else xm
            for i1 in range(17):
                for i2 in range(i1, 17):
                    sqx = np.zeros(4, dtype=F); sq2 = np.zeros(4, dtype=F)
                    for seg, (a, z) in enumerate(((0, i1), (i1, i2), (i2, 16))):
                        for j in range(a, z):
                            idx = int(order[j]); half = 0 if idx < 8 else 1
                            for k in range(4):
                                q = _xx(k, half)[seg]
                                sqx[k] += weight[idx] * q * xb[idx]; sq2[k] += weight[idx] * q * q
                    for k in range(4):
                        if sq2[k] > 0 and sqx[k] * sqx[k] > best_score * sq2[k]:
                            scale, best_score, besti1, besti2, best_k = sqx[k] / sq2[k], (sqx[k] / sq2[k]) * sqx[k], i1, i2, k
            if besti1 < 0:
                scales.append(F(0)); shifts.append(0); continue
            L = [0] * 16
            for j in range(besti1): L[int(order[j])] = 0
            for j in range(besti1, besti2): L[int(order[j])] = 1
            for j in range(besti2, 16): L[int(order[j])] = 2
            if scale < 0:
                L = [2 - v for v in L]; scale = -scale
                best_k = (3, 2, 1, 0)[best_k]
            index, all_on_grid = [], True
            for k in range(2):
                xx = _xx(best_k, k)
                u = _pack_code(L[8 * k:8 * k + 8], 2)
                gi = code_index.get(u)
                if gi is None:
                    all_on_grid = False
                    gi = _iq1_neighbour(_neighbours(pos_grid, u, 3), pos_grid, xb[8 * k:8 * k + 8], weight[8 * k:8 * k + 8], scale, xx)
                    L[8 * k:8 * k + 8] = [(int(pos_grid[gi, j]) - 1) // 2 for j in range(8)]
                index.append(gi)
            if not all_on_grid:
                sqx = sq2 = F(0)
                for k, gi in enumerate(index):
                    xx = _xx(best_k, k)
                    for j in range(8):
                        q = xx[(int(pos_grid[gi, j]) - 1) // 2]
                        sqx += weight[8 * k + j] * q * xb[8 * k + j]; sq2 += weight[8 * k + j] * q * q
                if sqx > 0 and sq2 > 0:
                    scale = sqx / sq2
            qs[2 * ib] = index[0] & 255; qs[2 * ib + 1] = index[1] & 255
            qh[ib] = (index[0] >> 8) | ((index[1] >> 8) << 4)
            scales.append(F(scale)); shifts.append(best_k)
        max_scale = max(scales) if scales else F(0)
        if not max_scale:
            continue
        d = F(max_scale) / F(15); idv = F(1) / d
        sqx_f = sq2_f = F(0)
        for ib in range(16):
            l = int(_clamp(int(_nearest(F(0.5) * (idv * F(scales[ib]) - F(1)))), 0, 7))
            sc[ib // 4] |= np.uint16(l) << np.uint16(3 * (ib % 4))
            qh[ib] |= masks[shifts[ib]]
            xb = np.asarray(row[16 * ib:16 * ib + 16], dtype=F); weight = np.sqrt(sigma2 + xb ** 2)
            for k in range(2):
                xx = _xx(shifts[ib], k)
                gi = int(qs[2 * ib + k]) + ((int(qh[ib]) << (8 - 4 * k)) & 0x700)
                for j in range(8):
                    q = xx[(int(pos_grid[gi, j]) - 1) // 2] * F(2 * l + 1)
                    sqx_f += weight[8 * k + j] * q * xb[8 * k + j]; sq2_f += weight[8 * k + j] * q * q
        if sq2_f > 0:
            d = sqx_f / sq2_f
        s16 = np.array([d * F(1.1125)], dtype=np.float16).view(np.uint16)[0]
        sc[0] |= np.uint16(s16 & 0x000f) << np.uint16(12)
        sc[1] |= np.uint16(s16 & 0x00f0) << np.uint16(8)
        sc[2] |= np.uint16(s16 & 0x0f00) << np.uint16(4)
        sc[3] |= np.uint16(s16 & 0xf000)
        out[i, :32] = qs; out[i, 32:48] = qh; out[i, 48:] = sc.view(np.uint8)
    return out.reshape(-1)


def dequantize_iq1_s(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 50)
    grid = _grid_bytes(IQ1S_GRID, 8).astype(np.int8)
    out = np.empty((b.shape[0], 256), dtype=F)
    for i, blk in enumerate(b):
        d = float(blk[:2].copy().view(np.float16)[0])
        qh = blk[34:].copy().view(np.uint16)
        pos = 0
        for ib in range(8):
            dl = d * (2 * ((int(qh[ib]) >> 12) & 7) + 1)
            delta = -0.125 if int(qh[ib]) & 0x8000 else 0.125
            for l in range(4):
                gi = int(blk[2 + 4 * ib + l]) | (((int(qh[ib]) >> (3 * l)) & 7) << 8)
                out[i, pos:pos + 8] = dl * (grid[gi].astype(F) + delta)
                pos += 8
    return out.reshape(-1)


def dequantize_iq1_m(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 56)
    grid = _grid_bytes(IQ1S_GRID, 8).astype(np.int8)
    out = np.empty((b.shape[0], 256), dtype=F)
    for i, blk in enumerate(b):
        sc = blk[48:].copy().view(np.uint16)
        u16 = (int(sc[0]) >> 12) | ((int(sc[1]) >> 8) & 0x00f0) | ((int(sc[2]) >> 4) & 0x0f00) | (int(sc[3]) & 0xf000)
        d = float(np.array([u16], dtype=np.uint16).view(np.float16)[0])
        pos = 0
        for ib in range(8):
            dl1 = d * (2 * ((int(sc[ib // 2]) >> (6 * (ib % 2))) & 0x7) + 1)
            dl2 = d * (2 * ((int(sc[ib // 2]) >> (6 * (ib % 2) + 3)) & 0x7) + 1)
            qh0, qh1 = int(blk[32 + 2 * ib]), int(blk[33 + 2 * ib])
            base = 4 * ib
            idx = [int(blk[base]) | ((qh0 << 8) & 0x700), int(blk[base + 1]) | ((qh0 << 4) & 0x700),
                   int(blk[base + 2]) | ((qh1 << 8) & 0x700), int(blk[base + 3]) | ((qh1 << 4) & 0x700)]
            delta = [(-0.125 if qh0 & 0x08 else 0.125), (-0.125 if qh0 & 0x80 else 0.125),
                     (-0.125 if qh1 & 0x08 else 0.125), (-0.125 if qh1 & 0x80 else 0.125)]
            for l in range(2):
                out[i, pos:pos + 8] = dl1 * (grid[idx[l]].astype(F) + delta[l]); pos += 8
            for l in range(2, 4):
                out[i, pos:pos + 8] = dl2 * (grid[idx[l]].astype(F) + delta[l]); pos += 8
    return out.reshape(-1)

__all__ = [n for n in list(globals()) if not n.startswith('__')]
