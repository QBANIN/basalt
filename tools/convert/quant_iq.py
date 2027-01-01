"""I-quants: IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_XS (ggml-quants.c @ pin 3cf03257)."""
from __future__ import annotations

import numpy as np

from quant_common import F, _EPS, _blocks, _f16, _h2, _ni, _ni1
from quant_k import _make_qp
from quant_tables import (iq1s_grid, iq2s_grid, iq2xs_grid, iq2xxs_grid, iq3s_grid,
                          iq3xxs_grid, kgrid_1bit_2048, kgrid_2bit_1024, kgrid_2bit_256,
                          kgrid_2bit_512, kgrid_256, kgrid_512, ksigns_iq2xs,
                          kvalues_iq4nl)

# ------------------------------------------------------- grid init (IQ) ----
def _iq_grid(kgrid, nwant, bits):
    """Rebuild iq2xs_init_impl / iq3xs_init_impl: (grid int8 (gs, n), map, neighbours)."""
    gs = len(kgrid); n = 8 if bits == 2 else 4
    grid = np.empty((gs, n), np.int8)
    for k in range(gs):
        for i in range(n):
            grid[k, i] = 2 * ((int(kgrid[k]) >> (bits * i)) & ((1 << bits) - 1)) + 1
    msize = 1 << (bits * n)
    mp = np.full(msize, -1, np.int32)
    for i, row in enumerate(grid):
        idx = 0
        for k, v in enumerate(row):
            idx |= (int((v - 1) // 2) << (bits * k))
        mp[idx] = i
    missing = np.nonzero(mp < 0)[0]
    pos = np.empty((len(missing), n), np.int16)
    for k in range(n):
        pos[:, k] = 2 * ((missing >> (bits * k)) & ((1 << bits) - 1)) + 1
    flat = np.empty(len(missing) + 1, np.uint16) if False else None
    neigh = {}
    for s in range(0, len(missing), 1024):
        chunk = pos[s:s + 1024]
        d2 = ((chunk[:, None, :] - grid[None, :, :].astype(np.int16)) ** 2).sum(axis=2)
        order = np.lexsort((np.tile(np.arange(gs), (len(chunk), 1)), d2))
        for ci, mi in enumerate(missing[s:s + 1024]):
            lst = []
            seen = 0; cur = None
            for gi in order[ci]:
                if cur is None or d2[ci, gi] != cur:
                    if seen == nwant:
                        break
                    seen += 1; cur = d2[ci, gi]
                lst.append(int(gi))
            neigh[int(mi)] = lst
    # offsets in the flat neighbours array (first entry of each list is the count)
    offsets = {}; counter = 0
    for i in range(msize):
        if mp[i] >= 0:
            offsets[i] = -1
        else:
            offsets[i] = counter; counter += 1 + len(neigh[i])
    flat_arr = np.empty(counter, np.uint16)
    for i, off in offsets.items():
        if off < 0:
            continue
        lst = neigh[i]
        flat_arr[off] = len(lst)
        flat_arr[off + 1:off + 1 + len(lst)] = lst
        mp[i] = -(off + 1)
    return grid, mp, flat_arr


_IQ2_CACHE = {}
def _iq2_data(kgrid, nwant):
    key = (id(kgrid), nwant)
    if key not in _IQ2_CACHE:
        _IQ2_CACHE[key] = _iq_grid(kgrid, nwant, 2)
    return _IQ2_CACHE[key]


_IQ3_CACHE = {}
def _iq3_data(kgrid, nwant):
    key = (id(kgrid), nwant)
    if key not in _IQ3_CACHE:
        _IQ3_CACHE[key] = _iq_grid(kgrid, nwant, 3)
    return _IQ3_CACHE[key]


def _best_neighbour(neighbours, grid, xval, waux, scale):
    best_d2 = F(np.finfo(np.float32).max); best = -1
    for j in range(1, neighbours[0] + 1):
        pg = grid[neighbours[j]]
        d2 = F(0)
        for i in range(len(pg)):
            diff = scale * F(int(pg[i])) - xval[i]
            d2 += waux[i] * diff * diff
        if d2 < best_d2:
            best_d2, best = d2, int(neighbours[j])
    return best, ((grid[best] - 1) // 2).astype(np.int8)


def _neighbours_for(mp, flat, u):
    start = -int(mp[u]) - 1
    return tuple(int(v) for v in flat[start:start + 1 + int(flat[start])])


def _pack_u(L, bits):
    u = 0
    for i, v in enumerate(L):
        u |= int(v) << (bits * i)
    return u


def _sign_flip_parity(xb, weight):
    xval = np.abs(xb).astype(np.float32).copy(); signs = 0; nflip = 0
    for i in range(8):
        if xb[i] < 0:
            signs |= 1 << i; nflip += 1
    if nflip % 2:
        imin = min(range(8), key=lambda i: (weight[i] * xb[i] * xb[i], i))
        xval[imin] = -xval[imin]; signs ^= 1 << imin
    return xval, signs & 127


def _iq_search(xb, weight, grid, mp, flat, bits, nsub, is_lo, is_hi, is_step, base,
               max_eps, parity, requant_skip, use_qp_first, waux=None, subsize=8):
    """Generic IQ sub-block search (32 or 16 values). -> (scale, L, signs list)."""
    if waux is None:
        waux = np.sqrt(weight)
    xval = np.empty(len(xb), np.float32); signs = []
    for k in range(len(xb) // 8):
        if parity:
            xv, s = _sign_flip_parity(xb[8 * k:8 * k + 8], weight[8 * k:8 * k + 8])
        else:
            xv = np.abs(xb[8 * k:8 * k + 8]).astype(np.float32)
            s = 0
            for i in range(8):
                if xb[8 * k + i] < 0:
                    s |= 1 << i
        xval[8 * k:8 * k + 8] = xv; signs.append((s & 127) if parity else (s & 0xFF))
    mx = xval[0]
    for v in xval[1:]:
        mx = max(mx, v)
    L = np.zeros(len(xb), np.int8)
    if mx == 0 or (max_eps is not None and mx < max_eps):
        return F(0), L, signs
    if use_qp_first:
        scale, _ = _make_qp(xval, 4, weight)
        eff_max = scale * F(3)
        if eff_max <= 0:
            return F(0), L, signs
        denom = eff_max
    else:
        scale = mx / F(2 * (3 if bits == 2 else 8) - 1); denom = mx
    best = F(0) if not use_qp_first else F(-1e30)
    is_on_grid = [True] * nsub; is_on_grid_aux = [True] * nsub; Laux = np.zeros(len(xb), np.int8)
    for is_ in range(is_lo, is_hi + 1):
        id_ = (F(base) + F(is_step) * is_) / denom
        this_scale = F(1) / id_
        for k in range(nsub):
            on_grid = True
            for i in range(subsize):
                l = min(2 if bits == 2 else 7, max(0, _ni1(F(0.5) * (id_ * xval[subsize * k + i] - F(1)))))
                # l is recomputed into u below; store temporarily
                Laux[subsize * k + i] = l
            u = _pack_u(Laux[subsize * k:subsize * k + subsize], bits)
            gi = int(mp[u])
            if gi < 0:
                on_grid = False
                gi, Laux[subsize * k:subsize * k + subsize] = _best_neighbour(
                    _neighbours_for(mp, flat, u), grid, xval[subsize * k:subsize * k + subsize], waux[subsize * k:subsize * k + subsize], this_scale)
            else:
                Laux[subsize * k:subsize * k + subsize] = ((grid[gi] - 1) // 2).astype(np.int8)
            is_on_grid_aux[k] = on_grid
        sumqx = F(0); sumq2 = F(0)
        for i in range(len(xb)):
            q = F(2 * int(Laux[i]) + 1)
            sumqx += weight[i] * q * xval[i]; sumq2 += weight[i] * q * q
        if sumq2 > 0 and sumqx * sumqx > best * sumq2:
            scale, best = sumqx / sumq2, (sumqx / sumq2) * sumqx; L = Laux.copy()
            is_on_grid = is_on_grid_aux[:]
    if (not requant_skip or any(not g for g in is_on_grid)) and scale > 0:
        id_ = F(1) / scale
        for k in range(nsub):
            if requant_skip and is_on_grid[k]:
                continue
            for i in range(subsize):
                L[subsize * k + i] = min(2 if bits == 2 else 7, max(0, _ni1(F(0.5) * (id_ * xval[subsize * k + i] - F(1)))))
            u = _pack_u(L[subsize * k:subsize * k + subsize], bits); gi = int(mp[u])
            if gi < 0:
                _, L[subsize * k:subsize * k + subsize] = _best_neighbour(
                    _neighbours_for(mp, flat, u), grid, xval[subsize * k:subsize * k + subsize], waux[subsize * k:subsize * k + subsize], scale)
            else:
                L[subsize * k:subsize * k + subsize] = ((grid[gi] - 1) // 2).astype(np.int8)
        sumqx = F(0); sumq2 = F(0)
        for i in range(len(xb)):
            q = F(2 * int(L[i]) + 1)
            sumqx += weight[i] * q * xval[i]; sumq2 += weight[i] * q * q
        if sumq2 > 0:
            scale = sumqx / sumq2
    if scale < 0:
        signs = [((~s) & 0xFF) if not parity else ((~s) & 127) for s in signs]; scale = -scale
    return scale, L, signs


def _iq2_xxs_impl(x, weights=None):
    grid, mp, flat = _iq2_data(kgrid_2bit_256, 2)
    b = _blocks(x, 256)
    out = np.zeros((len(b), 66), np.uint8)
    for bi, blk in enumerate(b):
        qw = None if weights is None else _blocks(weights, 256)[bi]
        sumx2 = F(0)
        for v in blk:
            sumx2 += v * v
        sigma2 = sumx2 / F(256)
        q2 = np.zeros(16, np.uint32); scales = np.zeros(8, F); max_scale = F(0)
        for ib in range(8):
            xb = blk[32 * ib:32 * ib + 32]
            if qw is not None:
                w = np.array([qw[32 * ib + i] * np.sqrt(sigma2 + xb[i] * xb[i]) for i in range(32)], np.float32)
            else:
                w = np.array([np.sqrt(sigma2 + xb[i] * xb[i]) for i in range(32)], np.float32)
            scale, L, signs = _iq_search(xb, w, grid, mp, flat, 2, 4, -6, 6, 0.1, 5,
                                         1e-15, True, False, True)
            scales[ib] = scale; max_scale = max(max_scale, scale)
            if scale == 0:
                continue
            for k in range(4):
                q2[2 * ib] |= int(mp[_pack_u(L[8 * k:8 * k + 8], 2)]) << (8 * k)
                q2[2 * ib + 1] |= signs[k] << (7 * k)
        if not max_scale:
            continue
        out[bi, :2] = _h2(max_scale / F(31))
        id_ = F(1) / (max_scale / F(31))
        for ib in range(8):
            l = min(15, max(0, _ni1(F(0.5) * (id_ * scales[ib] - F(1)))))
            q2[2 * ib + 1] |= l << 28
        out[bi, 2:66] = q2.view(np.uint8).reshape(-1)
    return out.tobytes()


def _iq2_xs_impl(x, weights=None):
    grid, mp, flat = _iq2_data(kgrid_2bit_512, 2)
    b = _blocks(x, 256)
    out = np.zeros((len(b), 74), np.uint8)
    for bi, blk in enumerate(b):
        qw = None if weights is None else _blocks(weights, 256)[bi]
        sumx2 = F(0)
        for v in blk:
            sumx2 += v * v
        sigma2 = sumx2 / F(256)
        q2 = np.zeros(32, np.uint16); scales = np.zeros(16, F); max_scale = F(0)
        for ib in range(16):
            xb = blk[16 * ib:16 * ib + 16]
            if qw is not None:
                w = np.array([qw[16 * ib + i] * np.sqrt(sigma2 + xb[i] * xb[i]) for i in range(16)], np.float32)
            else:
                w = np.array([np.sqrt(sigma2 + xb[i] * xb[i]) for i in range(16)], np.float32)
            scale, L, signs = _iq_search(xb, w, grid, mp, flat, 2, 2, -9, 9, 0.1, 5,
                                         1e-15, True, True, False)
            scales[ib] = scale; max_scale = max(max_scale, scale)
            if scale == 0:
                continue
            for k in range(2):
                q2[2 * ib + k] = int(mp[_pack_u(L[8 * k:8 * k + 8], 2)]) | (signs[k] << 9)
        if not max_scale:
            continue
        out[bi, :2] = _h2(max_scale / F(31))
        id_ = F(1) / (max_scale / F(31))
        for ib in range(16):
            l = min(15, max(0, _ni1(F(0.5) * (id_ * scales[ib] - F(1)))))
            if ib % 2 == 0:
                out[bi, 66 + ib // 2] = l
            else:
                out[bi, 66 + ib // 2] |= l << 4
        out[bi, 2:66] = q2.view(np.uint8).reshape(-1)
    return out.tobytes()


def _iq2_s_impl(x, weights=None):
    grid, mp, flat = _iq2_data(kgrid_2bit_1024, 1)
    b = _blocks(x, 256)
    out = np.zeros((len(b), 82), np.uint8)
    for bi, blk in enumerate(b):
        qw = None if weights is None else _blocks(weights, 256)[bi]
        sumx2 = F(0)
        for v in blk:
            sumx2 += v * v
        sigma2 = F(2) * sumx2 / F(256)
        q2 = np.zeros(64, np.uint8); qh = np.zeros(8, np.uint8)
        scales = np.zeros(16, F); max_scale = F(0)
        for ib in range(16):
            xb = blk[16 * ib:16 * ib + 16]
            if qw is not None:
                w = np.array([qw[16 * ib + i] * np.sqrt(sigma2 + xb[i] * xb[i]) for i in range(16)], np.float32)
            else:
                w = np.array([F(0.25) * sigma2 + xb[i] * xb[i] for i in range(16)], np.float32)
            scale, L, signs = _iq_search(xb, w, grid, mp, flat, 2, 2, -9, 9, 0.1, 5,
                                         1e-8, False, True, False)
            scales[ib] = scale; max_scale = max(max_scale, scale)
            if scale == 0:
                continue
            for k in range(2):
                gi = int(mp[_pack_u(L[8 * k:8 * k + 8], 2)]); i8 = 2 * ib + k
                q2[i8] = gi & 0xFF; qh[i8 // 4] |= ((gi >> 8) << (2 * (i8 % 4)))
                q2[32 + i8] = signs[k] & 0xFF
        if not max_scale:
            continue
        out[bi, :2] = _h2(max_scale / F(31) * F(0.9875))
        id_ = F(1) / (max_scale / F(31))
        for ib in range(16):
            l = min(15, max(0, _ni1(F(0.5) * (id_ * scales[ib] - F(1)))))
            if ib % 2 == 0:
                out[bi, 74 + ib // 2] = l
            else:
                out[bi, 74 + ib // 2] |= l << 4
        out[bi, 2:66] = q2; out[bi, 66:74] = qh
    return out.tobytes()


def _iq3_xxs_impl(x, weights=None):
    grid, mp, flat = _iq3_data(kgrid_256, 2)
    b = _blocks(x, 256)
    out = np.zeros((len(b), 98), np.uint8)
    for bi, blk in enumerate(b):
        qw = None if weights is None else _blocks(weights, 256)[bi]
        sumx2 = F(0)
        for v in blk:
            sumx2 += v * v
        sigma2 = F(2) * sumx2 / F(256)
        q3 = np.zeros(96, np.uint8); scales = np.zeros(8, F); max_scale = F(0)
        for ib in range(8):
            xb = blk[32 * ib:32 * ib + 32]
            if qw is not None:
                w = np.array([qw[32 * ib + i] * np.sqrt(sigma2 + xb[i] * xb[i]) for i in range(32)], np.float32)
            else:
                w = xb * xb
            scale, L, signs = _iq_search(xb, w, grid, mp, flat, 3, 8, -15, 15, 0.2, 15,
                                         1e-8, True, True, False, subsize=4)
            scales[ib] = scale; max_scale = max(max_scale, scale)
            if scale == 0:
                continue
            for k in range(8):
                q3[8 * ib + k] = int(mp[_pack_u(L[4 * k:4 * k + 4], 3)])
            q3v = np.frombuffer(q3[64:].tobytes(), np.uint32).copy()
            for l in range(4):
                q3v[ib] |= np.uint32(signs[l]) << np.uint32(7 * l)
            q3[64:] = q3v.view(np.uint8).reshape(-1)
        if not max_scale:
            continue
        out[bi, :2] = _h2(max_scale / F(31) * F(1.0125))
        id_ = F(1) / (max_scale / F(31))
        q3v = np.frombuffer(q3[64:].tobytes(), np.uint32).copy()
        for ib in range(8):
            l = min(15, max(0, _ni1(F(0.5) * (id_ * scales[ib] - F(1)))))
            q3v[ib] |= l << 28
        out[bi, 2:] = np.frombuffer(q3[:64].tobytes() + q3v.view(np.uint8).tobytes(), np.uint8)
    return out.tobytes()


def _iq3_s_impl(x, weights=None):
    grid, mp, flat = _iq3_data(kgrid_512, 3)
    b = _blocks(x, 256)
    out = np.zeros((len(b), 110), np.uint8)
    for bi, blk in enumerate(b):
        qw = None if weights is None else _blocks(weights, 256)[bi]
        sumx2 = F(0)
        for v in blk:
            sumx2 += v * v
        sigma2 = F(2) * sumx2 / F(256)
        qs = np.zeros(64, np.uint8); qh = np.zeros(8, np.uint8)
        signs = np.zeros(32, np.uint8); scales = np.zeros(8, F); max_scale = F(0)
        for ib in range(8):
            xb = blk[32 * ib:32 * ib + 32]
            if qw is not None:
                w = np.array([qw[32 * ib + i] * np.sqrt(sigma2 + xb[i] * xb[i]) for i in range(32)], np.float32)
            else:
                w = xb * xb
            scale, L, sgn = _iq_search(xb, w, grid, mp, flat, 3, 8, -9, 9, 0.2, 15,
                                       None, False, False, False, subsize=4)
            scales[ib] = scale; max_scale = max(max_scale, scale)
            if scale == 0:
                continue
            for k in range(8):
                gi = int(mp[_pack_u(L[4 * k:4 * k + 4], 3)])
                qs[8 * ib + k] = gi & 0xFF
                qh[ib] |= ((gi >> 8) << k)
            for k in range(4):
                signs[4 * ib + k] = sgn[k] & 0xFF
        if not max_scale:
            continue
        out[bi, :2] = _h2(max_scale / F(31) * F(1.033))
        id_ = F(1) / (max_scale / F(31))
        for ib in range(0, 8, 2):
            l1 = min(15, max(0, _ni1(F(0.5) * (id_ * scales[ib] - F(1)))))
            l2 = min(15, max(0, _ni1(F(0.5) * (id_ * scales[ib + 1] - F(1)))))
            out[bi, 106 + ib // 2] = l1 | (l2 << 4)
        out[bi, 2:66] = qs; out[bi, 66:74] = qh; out[bi, 74:106] = signs
    return out.tobytes()


def _iq1_find_best(neighbours, grid, xval, weight, scale, xx, ngrid):
    """iq1_find_best_neighbour2 (fallback full scan if no neighbour fits)."""
    best_d2 = F(np.finfo(np.float32).max); best = -1
    for j in range(1, neighbours[0] + 1):
        pg = grid[neighbours[j]]
        d2 = F(0)
        for i in range(8):
            q = xx[(int(pg[i]) - 1) // 2]
            diff = scale * q - xval[i]
            d2 += weight[i] * diff * diff
        if d2 < best_d2:
            best_d2, best = d2, int(neighbours[j])
    if best < 0:
        for gi in range(ngrid):
            pg = grid[gi]
            d2 = F(0)
            for i in range(8):
                q = xx[(int(pg[i]) - 1) // 2]
                diff = scale * q - xval[i]
                d2 += weight[i] * diff * diff
            if d2 < best_d2:
                best_d2, best = d2, gi
    return best


def _iq1_s_impl(x, weights=None):
    grid, mp, flat = _iq2_data(kgrid_1bit_2048, 3)
    b = _blocks(x, 256)
    out = np.zeros((len(b), 50), np.uint8)
    xp = np.array([-1 + 0.125, 0.125, 1 + 0.125], np.float32)
    xm = np.array([-1 - 0.125, -0.125, 1 - 0.125], np.float32)
    for bi, blk in enumerate(b):
        qw = None if weights is None else _blocks(weights, 256)[bi]
        sumx2 = F(0)
        for v in blk:
            sumx2 += v * v
        sigma2 = F(2) * sumx2 / F(256)
        qh = np.zeros(8, np.uint16); scales = np.zeros(8, F); shifts = np.ones(8, np.int8)
        max_scale = F(0)
        for ib in range(8):
            xb = blk[32 * ib:32 * ib + 32]
            if qw is not None:
                w = np.array([qw[32 * ib + i] * np.sqrt(sigma2 + xb[i] * xb[i]) for i in range(32)], np.float32)
            else:
                w = np.array([np.sqrt(sigma2 + xb[i] * xb[i]) for i in range(32)], np.float32)
            mx = F(0)
            for v in xb:
                mx = max(mx, abs(v))
            if mx < F(1e-12):
                scales[ib] = 0; shifts[ib] = 1; continue
            order = np.argsort(xb, kind='stable')
            xs = xb[order]; ws = w[order]
            sumx = np.zeros(33, np.float32); sumw = np.zeros(33, np.float32)
            for j in range(32):
                sumx[j + 1] = sumx[j] + ws[j] * xs[j]; sumw[j + 1] = sumw[j] + ws[j]
            best_score = F(-1e30); scale = mx; best_i1 = best_i2 = -1; best_shift = 0
            for i1 in range(33):
                for i2 in range(i1, 33):
                    for xx, sh in ((xp, 1), (xm, -1)):
                        sumqx = ((sumx[i1] - sumx[0]) * xx[0] + (sumx[i2] - sumx[i1]) * xx[1]
                                 + (sumx[32] - sumx[i2]) * xx[2])
                        sumq2 = ((sumw[i1] - sumw[0]) * xx[0] * xx[0] + (sumw[i2] - sumw[i1]) * xx[1] * xx[1]
                                 + (sumw[32] - sumw[i2]) * xx[2] * xx[2])
                        if sumq2 > 0 and sumqx * sumqx > best_score * sumq2:
                            scale, best_score = sumqx / sumq2, (sumqx / sumq2) * sumqx
                            best_i1, best_i2, best_shift = i1, i2, sh
            if best_i1 < 0 or best_shift == 0:
                scales[ib] = 0; shifts[ib] = 1; continue
            L = np.empty(32, np.int8)
            for j in range(32):
                L[order[j]] = 0 if j < best_i1 else (1 if j < best_i2 else 2)
            if scale < 0:
                L[:] = 2 - L; scale = -scale; best_shift = -best_shift
            xx = xp if best_shift == 1 else xm
            index = [0] * 4; all_on_grid = True
            for k in range(4):
                u = _pack_u(L[8 * k:8 * k + 8], 2); gi = int(mp[u])
                if gi < 0:
                    all_on_grid = False
                    gi = _iq1_find_best(_neighbours_for(mp, flat, u), grid, xb[8 * k:8 * k + 8], w[8 * k:8 * k + 8], scale, xx, 2048)
                index[k] = gi
            if not all_on_grid:
                sumqx = F(0); sumq2 = F(0)
                for k in range(4):
                    pg = grid[index[k]]
                    for i in range(8):
                        q = xx[(int(pg[i]) - 1) // 2]
                        sumqx += w[8 * k + i] * q * xb[8 * k + i]
                        sumq2 += w[8 * k + i] * q * q
                if sumqx > 0 and sumq2 > 0:
                    scale = sumqx / sumq2
            for k in range(4):
                out[bi, 2 + 4 * ib + k] = index[k] & 0xFF
                qh[ib] |= ((index[k] >> 8) << (3 * k))
            scales[ib] = scale; shifts[ib] = best_shift
            max_scale = max(max_scale, scale)
        if not max_scale:
            continue
        out[bi, :2] = _h2(max_scale / F(15) * F(1.125))
        id_ = F(1) / (max_scale / F(15))
        for ib in range(8):
            l = min(7, max(0, _ni1(F(0.5) * (id_ * scales[ib] - F(1)))))
            if shifts[ib] == -1:
                l |= 8
            qh[ib] |= l << 12
        out[bi, 34:] = qh.view(np.uint8).reshape(-1)
    return out.tobytes()


def _iq1_m_impl(x, weights=None):
    grid, mp, flat = _iq2_data(kgrid_1bit_2048, 3)
    b = _blocks(x, 256)
    out = np.zeros((len(b), 56), np.uint8)
    xp = np.array([-1 + 0.125, 0.125, 1 + 0.125], np.float32)
    xm = np.array([-1 - 0.125, -0.125, 1 - 0.125], np.float32)
    masks = [0x00, 0x80, 0x08, 0x88]
    for bi, blk in enumerate(b):
        qw = None if weights is None else _blocks(weights, 256)[bi]
        sumx2 = F(0)
        for v in blk:
            sumx2 += v * v
        sigma2 = F(2) * sumx2 / F(256)
        qh = np.zeros(16, np.uint8); scales = np.zeros(16, F); shifts = np.zeros(16, np.int8)
        max_scale = F(0)
        for ib in range(16):
            xb = blk[16 * ib:16 * ib + 16]
            if qw is not None:
                w = np.array([qw[16 * ib + i] * np.sqrt(sigma2 + xb[i] * xb[i]) for i in range(16)], np.float32)
            else:
                w = xb * xb
            mx = F(0)
            for v in xb:
                mx = max(mx, abs(v))
            if mx < F(1e-7):
                scales[ib] = 0; shifts[ib] = 0; continue
            order = np.argsort(xb, kind='stable')
            xs = xb[order]; ws = w[order]
            best_score = F(-1e30); scale = mx; best_i1 = best_i2 = best_k = -1
            for i1 in range(17):
                for i2 in range(i1, 17):
                    for k in range(4):
                        sumqx = F(0); sumq2 = F(0)
                        for seg, (lo, hi) in enumerate(((0, i1), (i1, i2), (i2, 16))):
                            for j in range(lo, hi):
                                i = int(order[j])
                                if k == 0:
                                    v = xp[seg]
                                elif k == 3:
                                    v = xm[seg]
                                elif k == 1:
                                    v = xp[seg] if i < 8 else xm[seg]
                                else:
                                    v = xp[seg] if i >= 8 else xm[seg]
                                sumqx += ws[j] * v * xs[j]; sumq2 += ws[j] * v * v
                        if sumq2 > 0 and sumqx * sumqx > best_score * sumq2:
                            scale, best_score = sumqx / sumq2, (sumqx / sumq2) * sumqx
                            best_i1, best_i2, best_k = i1, i2, k
            if best_i1 < 0:
                scales[ib] = 0; shifts[ib] = 0; continue
            L = np.empty(16, np.int8)
            for j in range(16):
                L[order[j]] = 0 if j < best_i1 else (1 if j < best_i2 else 2)
            if scale < 0:
                L[:] = 2 - L; scale = -scale; best_k = 3 - best_k
            index = [0] * 2; all_on_grid = True
            for k in range(2):
                xx = (xp if best_k < 2 else xm) if k == 0 else (xp if best_k % 2 == 0 else xm)
                u = _pack_u(L[8 * k:8 * k + 8], 2); gi = int(mp[u])
                if gi < 0:
                    all_on_grid = False
                    gi = _iq1_find_best(_neighbours_for(mp, flat, u), grid, xb[8 * k:8 * k + 8], w[8 * k:8 * k + 8], scale, xx, 2048)
                index[k] = gi
            if not all_on_grid:
                sumqx = F(0); sumq2 = F(0)
                for k in range(2):
                    xx = (xp if best_k < 2 else xm) if k == 0 else (xp if best_k % 2 == 0 else xm)
                    pg = grid[index[k]]
                    for i in range(8):
                        q = xx[(int(pg[i]) - 1) // 2]
                        sumqx += w[8 * k + i] * q * xb[8 * k + i]
                        sumq2 += w[8 * k + i] * q * q
                if sumqx > 0 and sumq2 > 0:
                    scale = sumqx / sumq2
            out[bi, 2 * ib] = index[0] & 0xFF; out[bi, 2 * ib + 1] = index[1] & 0xFF
            qh[ib] = (index[0] >> 8) | ((index[1] >> 8) << 4)
            scales[ib] = scale; shifts[ib] = best_k
            max_scale = max(max_scale, scale)
        if not max_scale:
            continue
        d = max_scale / F(15); id_ = F(1) / d
        sc = np.zeros(4, np.uint16)
        for ib in range(16):
            l = min(7, max(0, _ni1(F(0.5) * (id_ * scales[ib] - F(1)))))
            sc[ib // 4] |= np.uint16(l) << np.uint16(3 * (ib % 4))
            qh[ib] |= masks[shifts[ib]]
        sumqx_f = F(0); sumq2_f = F(0)
        for ib in range(16):
            xb = blk[16 * ib:16 * ib + 16]
            l = min(7, max(0, _ni1(F(0.5) * (id_ * scales[ib] - F(1)))))
            if qw is not None:
                w = np.array([qw[16 * ib + i] * np.sqrt(sigma2 + xb[i] * xb[i]) for i in range(16)], np.float32)
            else:
                w = xb * xb
            for k in range(2):
                xx = (xp if shifts[ib] < 2 else xm) if k == 0 else (xp if shifts[ib] % 2 == 0 else xm)
                pg_idx = int(out[bi, 2 * ib + k]) | ((int(qh[ib]) << (8 - 4 * k)) & 0x700)
                pg = grid[pg_idx]
                for j in range(8):
                    q = xx[(int(pg[j]) - 1) // 2] * F(2 * l + 1)
                    sumqx_f += w[8 * k + j] * q * xb[8 * k + j]
                    sumq2_f += w[8 * k + j] * q * q
        if sumq2_f > 0:
            d = sumqx_f / sumq2_f
        s = np.atleast_1d(np.array(np.float16(d * F(1.1125)))).view(np.uint16)[0]
        sc[0] |= ((s & np.uint16(0x000F)) << np.uint16(12))
        sc[1] |= ((s & np.uint16(0x00F0)) << np.uint16(8))
        sc[2] |= ((s & np.uint16(0x0F00)) << np.uint16(4))
        sc[3] |= (s & np.uint16(0xF000))
        out[bi, 32:48] = qh
        out[bi, 48:] = sc.view(np.uint8).reshape(-1)
    return out.tobytes()


# ---------------------------------------------------------------- IQ4_XS ----
def _best_index(values, x):
    if x <= values[0]:
        return 0
    if x >= values[-1]:
        return len(values) - 1
    ml, mu = 0, len(values) - 1
    while mu - ml > 1:
        mav = (ml + mu) // 2
        if x < values[mav]:
            mu = mav
        else:
            ml = mav
    return mu - 1 if x - values[mu - 1] < values[mu] - x else mu


def iq4_xs(x, weights=None) -> bytes:
    """quantize_row_iq4_nl_impl(super=256, block=32, kvalues_iq4nl, ntry=7)."""
    vals = np.asarray(kvalues_iq4nl, np.int8)
    b = _blocks(x, 256)
    out = np.zeros((len(b), 136), np.uint8)
    for bi, blk in enumerate(b):
        qw = None if weights is None else _blocks(weights, 256)[bi]
        sumx2 = F(0)
        for v in blk:
            sumx2 += v * v
        sigma2 = F(2) * sumx2 / F(256)
        scales = np.zeros(8, F); L = np.zeros(256, np.uint8)
        max_scale = F(0); amax_scale = F(0)
        for ib in range(8):
            xb = blk[32 * ib:32 * ib + 32]
            if qw is not None:
                w = np.array([qw[32 * ib + i] * np.sqrt(sigma2 + xb[i] * xb[i]) for i in range(32)], np.float32)
            else:
                w = xb * xb
            amax = F(0); mx = F(0)
            for v in xb:
                if abs(v) > amax:
                    amax, mx = abs(v), v
            if amax < F(1e-15):
                scales[ib] = 0; continue
            d = F(-mx) / F(vals[0]); id_ = F(1) / d
            sumqx = F(0); sumq2 = F(0)
            for j in range(32):
                l = _best_index(vals, id_ * xb[j]); L[32 * ib + j] = l
                sumqx += w[j] * F(int(vals[l])) * xb[j]; sumq2 += w[j] * F(int(vals[l])) * F(int(vals[l]))
            d = sumqx / sumq2 if sumq2 > 0 else F(0)
            best = d * sumqx
            for itry in range(-7, 8):
                id_ = (F(itry) + F(vals[0])) / mx
                sumqx = F(0); sumq2 = F(0)
                for j in range(32):
                    l = _best_index(vals, id_ * xb[j])
                    sumqx += w[j] * F(int(vals[l])) * xb[j]; sumq2 += w[j] * F(int(vals[l])) * F(int(vals[l]))
                if sumq2 > 0 and sumqx * sumqx > best * sumq2:
                    d = sumqx / sumq2; best = d * sumqx
            scales[ib] = d
            if abs(d) > amax_scale:
                amax_scale, max_scale = abs(d), d
        d = F(-max_scale) / F(32)
        out[bi, :2] = _h2(d)
        id_ = F(1) / d if d != 0 else F(0)
        scales_h = np.uint16(0)
        for ib in range(8):
            l = min(31, max(-32, _ni1(id_ * scales[ib])))
            dl = d * F(l); idl = F(1) / dl if dl != 0 else F(0)
            for j in range(32):
                L[32 * ib + j] = _best_index(vals, idl * blk[32 * ib + j])
            l += 32
            if ib % 2 == 0:
                out[bi, 4 + ib // 2] = l & 0xF
            else:
                out[bi, 4 + ib // 2] |= (l & 0xF) << 4
            scales_h |= np.uint16(l >> 4) << np.uint16(2 * (ib % 8))
        out[bi, 2:4] = np.atleast_1d(scales_h).view(np.uint8)
        for i in range(8):
            for j in range(16):
                out[bi, 8 + 16 * i + j] = int(L[32 * i + j]) | (int(L[32 * i + 16 + j]) << 4)
    return out.tobytes()


def dequant_iq4_xs(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 136)
    kv = np.asarray(kvalues_iq4nl, np.int8).astype(np.float32)
    y = np.empty((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[:2].view(np.float16)[0]); sh = int(blk[2:4].view(np.uint16)[0])
        for ib in range(8):
            ls = (int(blk[4 + ib // 2]) >> (4 * (ib % 2)) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)
            dl = d * F(ls - 32)
            for j in range(16):
                y[bi, 32 * ib + j] = dl * kv[int(blk[8 + 16 * ib + j]) & 0xF]
                y[bi, 32 * ib + 16 + j] = dl * kv[int(blk[8 + 16 * ib + j]) >> 4]
    return y.reshape(-1)


