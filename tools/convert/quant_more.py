"""Quantizers missing from quant_codecs.py, transcribed from ggml/src/ggml-quants.c
at llama.cpp pin 3cf03257f219afbe7334045ff7c6a06ac68c627d.

Covers legacy Q1_0/Q4_0/Q4_1/Q5_0/Q5_1, K-quants Q2_K/Q3_K/Q4_K/Q5_K_ref/Q8_K,
TQ1_0/TQ2_0, and i-quants IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/IQ4_XS.
Without an importance matrix the ``*_ref`` / NULL-weight paths are used, except
IQ2_XXS/IQ2_XS/IQ1_S which ggml only quantizes with weights: they default to all
ones, i.e. the imatrix-less ``llama-quantize`` behaviour. Codebooks/grids are in
quant_tables.py (generated verbatim from the pin). All arithmetic is float32,
matching C; ``nearest_int`` is ggml's round-half-away-from-zero.
"""
from __future__ import annotations

import numpy as np

from quant_tables import (iq1s_grid, iq2s_grid, iq2xs_grid, iq2xxs_grid, iq3s_grid,
                          iq3xxs_grid, kgrid_1bit_2048, kgrid_2bit_1024, kgrid_2bit_256,
                          kgrid_2bit_512, kgrid_256, kgrid_512, ksigns_iq2xs,
                          kvalues_iq4nl)

F = np.float32
_EPS = F(1e-15)


def _f16(x) -> np.float32:
    return np.float32(np.float16(x))


def _h2(x):
    """fp16 value as 2 raw bytes (scalar or array)."""
    return np.atleast_1d(np.asarray(x, np.float16)).view(np.uint8).reshape(-1, 2)


def _ni(x):
    """ggml nearest_int: magic-number round (round-half-to-even, float32)."""
    x = np.asarray(x, dtype=np.float32) + F(12582912.0)
    return (x.view(np.int32) & 0x7FFFFF) - 0x400000


def _ni1(x) -> int:
    return int(_ni(np.float32(x)))


def _blocks(x, n):
    a = np.asarray(x, dtype=np.float32)
    if a.size % n:
        raise ValueError(f"length {a.size} is not a multiple of block size {n}")
    return a.reshape(-1, n)


# ---------------------------------------------------------------- legacy ----
def _signed_max(a):
    """(value with largest |v|, first such) per row, ggml's amax/max scan."""
    idx = np.argmax(np.abs(a), axis=1)
    return a[np.arange(a.shape[0]), idx]


def q1_0(x) -> bytes:
    """Q1_0: fp16 d = mean|x| over 128, one sign bit per value (>= 0 -> 1)."""
    b = _blocks(x, 128)
    out = np.empty((b.shape[0], 18), np.uint8)
    out[:, :2] = _h2(np.abs(b).sum(axis=1) / F(128))
    bits = (b >= 0).astype(np.uint8)
    out[:, 2:] = np.packbits(bits, axis=1)
    return out.tobytes()


def _pack_nibble_half(a, b):
    return (a & 15) | ((b & 15) << np.uint8(4))


def q4_0(x) -> bytes:
    """Q4_0: fp16 d = signed-max/-8, codes (int8)(x*id + 8.5) clamped above at 15."""
    b = _blocks(x, 32)
    mx = _signed_max(b)
    d = _f16(mx / F(-8))
    id_ = np.where(d != 0, F(1) / np.where(d != 0, d, F(1)), F(0))
    v0 = np.minimum((b[:, :16] * id_[:, None] + F(8.5)).astype(np.int32), 15).astype(np.uint8)
    v1 = np.minimum((b[:, 16:] * id_[:, None] + F(8.5)).astype(np.int32), 15).astype(np.uint8)
    out = np.empty((b.shape[0], 18), np.uint8)
    out[:, :2] = _h2(d)
    out[:, 2:] = _pack_nibble_half(v0, v1)
    return out.tobytes()


def q4_1(x) -> bytes:
    """Q4_1: fp16 d = (max-min)/15, m = min; codes (uint8)(x*id - min*id + 0.5)."""
    b = _blocks(x, 32)
    mn, mx = b.min(axis=1), b.max(axis=1)
    d = _f16((mx - mn) / F(15))
    id_ = np.where(d != 0, F(1) / np.where(d != 0, d, F(1)), F(0))
    out = np.empty((b.shape[0], 20), np.uint8)
    out[:, :2] = _h2(d)
    out[:, 2:4] = _h2(mn)
    v0 = ((b[:, :16] - mn[:, None]) * id_[:, None] + F(0.5)).astype(np.uint8)
    v1 = ((b[:, 16:] - mn[:, None]) * id_[:, None] + F(0.5)).astype(np.uint8)
    out[:, 4:] = _pack_nibble_half(v0, v1)
    return out.tobytes()


def _q5(x, with_min):
    b = _blocks(x, 32)
    out = np.empty((b.shape[0], 24 if with_min else 22), np.uint8)
    if with_min:
        mn, mx = b.min(axis=1), b.max(axis=1)
        d = _f16((mx - mn) / F(31))
        base = mn
    else:
        mx = _signed_max(b)
        d = _f16(mx / F(-16))
        base = np.zeros(len(b), F)
    id_ = np.where(d != 0, F(1) / np.where(d != 0, d, F(1)), F(0))
    off = F(16.5) if not with_min else F(0.5)
    v0 = ((b[:, :16] - base[:, None]) * id_[:, None] + off).astype(np.uint8)
    v1 = ((b[:, 16:] - base[:, None]) * id_[:, None] + off).astype(np.uint8)
    if not with_min:
        v0 = np.minimum(v0.astype(np.int32), 31).astype(np.uint8)
        v1 = np.minimum(v1.astype(np.int32), 31).astype(np.uint8)
    qh = np.bitwise_or.reduce(((v0 >> 4).astype(np.uint32) << np.arange(16, dtype=np.uint32)[None, :]), axis=1)
    qh |= np.bitwise_or.reduce(((v1 >> 4).astype(np.uint32) << (np.arange(16, dtype=np.uint32)[None, :] + 16)), axis=1)
    if with_min:
        out[:, :2] = _h2(d)
        out[:, 2:4] = _h2(mn)
        out[:, 4:8] = qh.view(np.uint8).reshape(-1, 4)
        out[:, 8:] = _pack_nibble_half(v0, v1)
    else:
        out[:, :2] = _h2(d)
        out[:, 2:6] = qh.view(np.uint8).reshape(-1, 4)
        out[:, 6:] = _pack_nibble_half(v0, v1)
    return out.tobytes()


def q5_0(x) -> bytes:
    return _q5(x, with_min=False)


def q5_1(x) -> bytes:
    return _q5(x, with_min=True)


# ------------------------------------------------------------ K helpers ----
def _make_qp(x, nmax, weights):
    """make_qp_quants: scale/codes for a non-negative group of values."""
    x = np.asarray(x, dtype=np.float32); w = np.asarray(weights, dtype=np.float32)
    mx = F(0)
    for v in x:
        mx = max(mx, v)
    L = np.zeros(len(x), np.uint8)
    if mx < _EPS:
        return F(0), L
    iscale = F(nmax) / mx
    L[:] = _ni(iscale * x).astype(np.int64) & 0xFF
    scale = F(1) / iscale
    best_mse = F(0)
    for i in range(len(x)):
        diff = x[i] - scale * L[i]
        best_mse += w[i] * diff * diff
    for is_ in range(-4, 5):
        if is_ == 0:
            continue
        iscale_is = (F(0.1) * is_ + F(nmax)) / mx
        scale_is = F(1) / iscale_is
        mse = F(0)
        for i in range(len(x)):
            l = min(nmax, _ni1(iscale_is * x[i]))
            diff = x[i] - scale_is * F(l)
            mse += w[i] * diff * diff
        if mse < best_mse:
            best_mse, iscale = mse, iscale_is
    sumlx = F(0); suml2 = F(0)
    for i in range(len(x)):
        l = min(nmax, _ni1(iscale * x[i])); L[i] = l & 0xFF
        sumlx += w[i] * x[i] * F(l); suml2 += w[i] * F(l) * F(l)
    for _ in range(5):
        n_changed = 0
        for i in range(len(x)):
            slx = sumlx - w[i] * x[i] * F(L[i]); sl2 = suml2 - w[i] * F(L[i]) * F(L[i])
            if slx > 0 and sl2 > 0:
                new_l = min(nmax, _ni1(x[i] * sl2 / slx))  # may be -1 (parity flip); C wraps to 255
                if new_l != L[i]:
                    slx += w[i] * x[i] * F(new_l); sl2 += w[i] * F(new_l) * F(new_l)
                    if slx * slx * suml2 > sumlx * sumlx * sl2:
                        L[i] = new_l & 0xFF; sumlx, suml2 = slx, sl2; n_changed += 1
        if not n_changed:
            break
    return (sumlx / suml2 if suml2 > 0 else F(0)), L


def _make_qkx2(x, weights, nmax, rmin, rdelta, nstep, use_mad):
    """make_qkx2_quants -> (scale, codes, the_min=-fitted_min)."""
    x = np.asarray(x, dtype=np.float32); w = np.asarray(weights, dtype=np.float32)
    mn, mx = x[0], x[0]; sum_w = w[0]; sum_x = w[0] * x[0]
    for i in range(1, len(x)):
        mn = min(mn, x[i]); mx = max(mx, x[i]); sum_w += w[i]; sum_x += w[i] * x[i]
    if mn > 0:
        mn = F(0)
    if mx == mn:
        return F(0), np.zeros(len(x), np.uint8), -mn
    iscale = F(nmax) / (mx - mn); scale = F(1) / iscale
    L = np.zeros(len(x), np.uint8); best_error = F(0)
    for i in range(len(x)):
        L[i] = min(nmax, max(0, _ni1(iscale * (x[i] - mn))))
        diff = scale * F(L[i]) + mn - x[i]
        best_error += w[i] * (abs(diff) if use_mad else diff * diff)
    if nstep < 1:
        return scale, L, -mn
    for is_ in range(nstep + 1):
        iscale = (F(rmin) + F(rdelta) * is_ + F(nmax)) / (mx - mn)
        sum_l = F(0); sum_l2 = F(0); sum_xl = F(0); Laux = np.zeros(len(x), np.uint8)
        for i in range(len(x)):
            Laux[i] = min(nmax, max(0, _ni1(iscale * (x[i] - mn))))
            sum_l += w[i] * F(Laux[i]); sum_l2 += w[i] * F(Laux[i]) * F(Laux[i])
            sum_xl += w[i] * F(Laux[i]) * x[i]
        D = sum_w * sum_l2 - sum_l * sum_l
        if D > 0:
            this_scale = (sum_w * sum_xl - sum_x * sum_l) / D
            this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D
            if this_min > 0:
                this_min = F(0); this_scale = sum_xl / sum_l2
            cur = F(0)
            for i in range(len(x)):
                diff = this_scale * F(Laux[i]) + this_min - x[i]
                cur += w[i] * (abs(diff) if use_mad else diff * diff)
            if cur < best_error:
                L, best_error, scale, mn = Laux.copy(), cur, this_scale, this_min
    return scale, L, -mn


def _make_qkx3(x, weights, nmax, rmin, rdelta, nstep, use_mad):
    x = np.asarray(x, dtype=np.float32)
    if weights is None:
        w = x * x
    else:
        w = np.asarray(weights, dtype=np.float32)
    mn, mx = x[0], x[0]; sum_w = w[0]; sum_x = w[0] * x[0]
    for i in range(1, len(x)):
        mn = min(mn, x[i]); mx = max(mx, x[i]); sum_w += w[i]; sum_x += w[i] * x[i]
    if mn > 0:
        mn = F(0)
    if mx <= mn:
        return F(0), np.zeros(len(x), np.uint8), -mn
    iscale = F(nmax) / (mx - mn); scale = F(1) / iscale
    L = np.zeros(len(x), np.uint8); best = F(0)
    for i in range(len(x)):
        L[i] = min(nmax, max(0, _ni1(iscale * (x[i] - mn))))
        diff = scale * F(L[i]) + mn - x[i]
        best += w[i] * (abs(diff) if use_mad else diff * diff)
    if nstep < 1:
        return scale, L, -mn
    for is_ in range(nstep + 1):
        iscale = (F(rmin) + F(rdelta) * is_ + F(nmax)) / (mx - mn)
        sum_l = F(0); sum_l2 = F(0); sum_xl = F(0); Laux = np.zeros(len(x), np.uint8)
        for i in range(len(x)):
            Laux[i] = min(nmax, max(0, _ni1(iscale * (x[i] - mn))))
            sum_l += w[i] * F(Laux[i]); sum_l2 += w[i] * F(Laux[i]) * F(Laux[i])
            sum_xl += w[i] * F(Laux[i]) * x[i]
        D = sum_w * sum_l2 - sum_l * sum_l
        if D > 0:
            this_scale = (sum_w * sum_xl - sum_x * sum_l) / D
            this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D
            if this_min > 0:
                this_min = F(0); this_scale = sum_xl / sum_l2
            mad = F(0)
            for i in range(len(x)):
                diff = this_scale * F(Laux[i]) + this_min - x[i]
                mad += w[i] * (abs(diff) if use_mad else diff * diff)
            if mad < best:
                L, best, scale, mn = Laux.copy(), mad, this_scale, this_min
    return scale, L, -mn


def _make_q3_quants(x, nmax=4, do_rmse=True):
    """make_q3_quants (do_rmse only) -> (scale, L offset by nmax)."""
    x = np.asarray(x, dtype=np.float32)
    mx = F(0); amax = F(0)
    for v in x:
        if abs(v) > amax:
            amax, mx = abs(v), v
    if amax < _EPS:
        return F(0), np.zeros(len(x), np.int8)
    iscale = F(-nmax) / mx
    L = np.zeros(len(x), np.int8)
    if do_rmse:
        sumlx = F(0); suml2 = F(0)
        for i in range(len(x)):
            l = min(nmax - 1, max(-nmax, _ni1(iscale * x[i]))); L[i] = l
            w = x[i] * x[i]; sumlx += w * x[i] * F(l); suml2 += w * F(l) * F(l)
        for _ in range(5):
            n_changed = 0
            for i in range(len(x)):
                w = x[i] * x[i]
                slx = sumlx - w * x[i] * F(L[i])
                if slx > 0:
                    sl2 = suml2 - w * F(L[i]) * F(L[i])
                    new_l = min(nmax - 1, max(-nmax, _ni1(x[i] * sl2 / slx)))
                    if new_l != L[i]:
                        slx += w * x[i] * F(new_l); sl2 += w * F(new_l) * F(new_l)
                        if sl2 > 0 and slx * slx * suml2 > sumlx * sumlx * sl2:
                            L[i] = new_l; sumlx, suml2 = slx, sl2; n_changed += 1
            if not n_changed:
                break
        L[:] = L + np.int8(nmax)
        return (sumlx / suml2 if suml2 > 0 else F(0)), L
    for i in range(len(x)):
        L[i] = min(nmax - 1, max(-nmax, _ni1(iscale * x[i]))) + nmax
    return F(1) / iscale, L


def _pack_k4(scales, mins):
    """Pack 8 (ls, lm) pairs into block_q*_K.scales[12] (sequential, as in C)."""
    out = np.zeros(12, np.uint8)
    for j in range(8):
        ls, lm = int(scales[j]) & 0xFF, int(mins[j]) & 0xFF
        if j < 4:
            out[j] = ls; out[j + 4] = lm
        else:
            out[j + 4] = (ls & 15) | ((lm & 15) << 4)
            out[j - 4] |= (ls >> 4) << 6
            out[j] |= (lm >> 4) << 6
    return out


def _get_k4(scales, j):
    if j < 4:
        return int(scales[j]) & 63, int(scales[j + 4]) & 63
    return (int(scales[j + 4]) & 0xF) | ((int(scales[j - 4]) >> 6) << 4), \
           (int(scales[j + 4]) >> 4) | ((int(scales[j]) >> 6) << 4)


def _pack_2bit(L):
    out = np.empty(64, np.uint8)
    for j in range(0, 256, 128):
        for l in range(32):
            out[j // 4 + l] = (L[j + l] | (L[j + l + 32] << 2)
                               | (L[j + l + 64] << 4) | (L[j + l + 96] << 6)) & 0xFF
    return out


# ------------------------------------------------------------------ Q2_K ----
def q2_k(x) -> bytes:
    b = _blocks(x, 256)
    out = np.empty((len(b), 84), np.uint8)
    for bi, blk in enumerate(b):
        scales = np.zeros(16, F); mins = np.zeros(16, F); L = np.zeros(256, np.uint8)
        max_scale = F(0); max_min = F(0)
        for j in range(16):
            w = np.abs(blk[16 * j:16 * j + 16]).astype(np.float32)
            s, L[16 * j:16 * j + 16], mins[j] = _make_qkx2(blk[16 * j:16 * j + 16], w, 3, -0.5, 0.1, 15, True)
            scales[j] = s
            max_scale = max(max_scale, s); max_min = max(max_min, mins[j])
        if max_scale > 0:
            iscale = F(15) / max_scale
            for j in range(16):
                out[bi, j] = _ni1(iscale * scales[j]) & 0xFF
            out[bi, 80:82] = _h2(max_scale / F(15))
        else:
            out[bi, 80:82] = _h2(0)
        if max_min > 0:
            iscale = F(15) / max_min
            for j in range(16):
                out[bi, j] |= (_ni1(iscale * mins[j]) & 0xFF) << 4
            out[bi, 82:84] = _h2(max_min / F(15))
        else:
            out[bi, 82:84] = _h2(0)
        d = _f16(np.float32(out[bi, 80:82].view(np.float16)[0])); dm = _f16(np.float32(out[bi, 82:84].view(np.float16)[0]))
        for j in range(16):
            dd = d * F(int(out[bi, j]) & 0xF)
            if dd == 0:
                continue
            m = dm * F(int(out[bi, j]) >> 4)
            for ii in range(16):
                L[16 * j + ii] = min(3, max(0, _ni1((blk[16 * j + ii] + m) / dd)))
        out[bi, 16:80] = _pack_2bit(L)
    return out.tobytes()


def dequant_q2_k(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 84)
    y = np.empty((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[80:82].view(np.float16)[0]); mn = np.float32(blk[82:84].view(np.float16)[0])
        q = blk[16:80]; is_ = 0; pos = 0
        for n in range(0, 256, 128):
            shift = 0
            for j in range(4):
                sc = int(blk[is_]); is_ += 1
                dl = d * F(sc & 0xF); ml = mn * F(sc >> 4)
                for l in range(16):
                    y[bi, pos] = dl * F(int(q[l] >> shift) & 3) - ml; pos += 1
                sc = int(blk[is_]); is_ += 1
                dl = d * F(sc & 0xF); ml = mn * F(sc >> 4)
                for l in range(16):
                    y[bi, pos] = dl * F(int(q[l + 16] >> shift) & 3) - ml; pos += 1
                shift += 2
            q = q[32:]
    return y


# ------------------------------------------------------------------ Q3_K ----
def q3_k(x) -> bytes:
    b = _blocks(x, 256)
    out = np.empty((len(b), 110), np.uint8)
    for bi, blk in enumerate(b):
        scales = np.zeros(16, F); L = np.zeros(256, np.int8)
        max_scale = F(0); amax = F(0)
        for j in range(16):
            s, L[16 * j:16 * j + 16] = _make_q3_quants(blk[16 * j:16 * j + 16], 4, True)
            scales[j] = s
            if abs(s) > amax:
                amax, max_scale = abs(s), s
        sc_out = np.zeros(12, np.uint8)
        if max_scale != 0:
            iscale = F(-32) / max_scale
            for j in range(16):
                l = min(31, max(-32, _ni1(iscale * scales[j]))) + 32
                if j < 8:
                    sc_out[j] = l & 0xF
                else:
                    sc_out[j - 8] |= (l & 0xF) << 4
                sc_out[j % 4 + 8] |= (l >> 4) << (2 * (j // 4))
            d = _f16(F(1) / iscale)
        else:
            d = np.float32(np.float16(0))
        out[bi, 96:108] = sc_out
        out[bi, 108:110] = _h2(d)
        for j in range(16):
            sc = (int(sc_out[j]) & 0xF) if j < 8 else (int(sc_out[j - 8]) >> 4)
            sc = (sc | (((int(sc_out[8 + j % 4]) >> (2 * (j // 4))) & 3) << 4)) - 32
            dd = np.float32(d) * F(sc)
            if dd == 0:
                continue
            for ii in range(16):
                L[16 * j + ii] = min(3, max(-4, _ni1(blk[16 * j + ii] / dd))) + 4
        hmask = np.zeros(32, np.uint8); m = 0; hm = 1
        for j in range(256):
            if L[j] > 3:
                hmask[m] |= hm; L[j] -= 4
            m += 1
            if m == 32:
                m = 0; hm <<= 1
        out[bi, :32] = hmask
        out[bi, 32:96] = _pack_2bit(L.astype(np.uint8))
    return out.tobytes()


def dequant_q3_k(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 110)
    y = np.empty((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d_all = np.float32(blk[108:110].view(np.float16)[0])
        aux = np.zeros(4, np.uint32); aux.view(np.uint8)[:12] = blk[96:108]
        tmp = aux[2]
        aux[2] = ((aux[0] >> 4) & 0x0F0F0F0F) | (((tmp >> 4) & 0x03030303) << 4)
        aux[3] = ((aux[1] >> 4) & 0x0F0F0F0F) | (((tmp >> 6) & 0x03030303) << 4)
        aux[0] = (aux[0] & 0x0F0F0F0F) | (((tmp >> 0) & 0x03030303) << 4)
        aux[1] = (aux[1] & 0x0F0F0F0F) | (((tmp >> 2) & 0x03030303) << 4)
        scales = aux.view(np.int8)
        q = blk[32:96]; hm = blk[:32]; pos = 0; is_ = 0; m = 1
        for n in range(0, 256, 128):
            shift = 0
            for j in range(4):
                dl = d_all * F(int(scales[is_]) - 32); is_ += 1
                for l in range(16):
                    y[bi, pos] = dl * F((int(q[l] >> shift) & 3) - (0 if hm[l] & m else 4)); pos += 1
                dl = d_all * F(int(scales[is_]) - 32); is_ += 1
                for l in range(16):
                    y[bi, pos] = dl * F((int(q[l + 16] >> shift) & 3) - (0 if hm[l + 16] & m else 4)); pos += 1
                shift += 2; m <<= 1
            q = q[32:]
    return y


# -------------------------------------------------------------- Q4_K/Q5_K ----
def _k4(x, nmax, rmin, rdelta, nstep):
    b = _blocks(x, 256)
    out = np.empty((len(b), 176 if nmax == 31 else 144), np.uint8)
    for bi, blk in enumerate(b):
        scales = np.zeros(8, F); mins = np.zeros(8, F); L = np.zeros(256, np.uint8)
        max_scale = F(0); max_min = F(0)
        for j in range(8):
            grp = blk[32 * j:32 * j + 32]
            av = np.sqrt((grp * grp).sum() / F(32))
            w = (av + np.abs(grp)).astype(np.float32)
            s, L[32 * j:32 * j + 32], mins[j] = _make_qkx2(grp, w, nmax, rmin, rdelta, nstep, False)
            scales[j] = s
            max_scale = max(max_scale, s); max_min = max(max_min, mins[j])
        inv_s = F(63) / max_scale if max_scale > 0 else F(0)
        inv_m = F(63) / max_min if max_min > 0 else F(0)
        ls = [min(63, _ni1(inv_s * scales[j]) & 0xFF) for j in range(8)]
        lm = [min(63, _ni1(inv_m * mins[j]) & 0xFF) for j in range(8)]
        out[bi, 4:16] = _pack_k4(ls, lm)
        out[bi, :2] = _h2(max_scale / F(63))
        out[bi, 2:4] = _h2(max_min / F(63))
        d = np.float32(out[bi, :2].view(np.float16)[0]); dm0 = np.float32(out[bi, 2:4].view(np.float16)[0])
        for j in range(8):
            sc, m = _get_k4(out[bi, 4:16], j)
            dd = d * F(sc)
            if dd == 0:
                continue
            dm = dm0 * F(m)
            for ii in range(32):
                L[32 * j + ii] = min(nmax, max(0, _ni1((blk[32 * j + ii] + dm) / dd)))
        if nmax == 31:
            qh = np.zeros(32, np.uint8); ql = np.empty(128, np.uint8)
            m1, m2 = 1, 2; qi = 0
            for n in range(0, 256, 64):
                for j in range(32):
                    l1 = int(L[n + j])
                    if l1 > 15:
                        l1 -= 16; qh[j] |= m1
                    l2 = int(L[n + j + 32])
                    if l2 > 15:
                        l2 -= 16; qh[j] |= m2
                    ql[qi + j] = l1 | (l2 << 4)
                m1 <<= 2; m2 <<= 2; qi += 32
            out[bi, 16:48] = qh; out[bi, 48:] = ql
        else:
            q = np.empty(128, np.uint8); qi = 0
            for j in range(0, 256, 64):
                for l in range(32):
                    q[qi + l] = int(L[j + l]) | (int(L[j + l + 32]) << 4)
                qi += 32
            out[bi, 16:] = q
    return out.tobytes()


def q4_k(x) -> bytes:
    return _k4(x, 15, -1.0, 0.1, 20)


def q5_k_ref(x) -> bytes:
    return _k4(x, 31, -0.5, 0.1, 15)


def _dequant_k4(data, nmax):
    sz = 176 if nmax == 31 else 144
    a = np.frombuffer(data, np.uint8).reshape(-1, sz)
    y = np.empty((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[:2].view(np.float16)[0]); mn = np.float32(blk[2:4].view(np.float16)[0])
        if nmax == 31:
            ql, qh = blk[48:], blk[16:48]; u1, u2 = 1, 2; is_ = 0; pos = 0
            for j in range(0, 256, 64):
                sc, m = _get_k4(blk[4:16], is_); d1, m1 = d * F(sc), mn * F(m)
                sc, m = _get_k4(blk[4:16], is_ + 1); d2, m2 = d * F(sc), mn * F(m)
                for l in range(32):
                    y[bi, pos] = d1 * F((int(ql[l]) & 15) + (16 if qh[l] & u1 else 0)) - m1; pos += 1
                for l in range(32):
                    y[bi, pos] = d2 * F((int(ql[l]) >> 4) + (16 if qh[l] & u2 else 0)) - m2; pos += 1
                ql = ql[32:]; is_ += 2; u1 <<= 2; u2 <<= 2
        else:
            q = blk[16:]; is_ = 0; pos = 0
            for j in range(0, 256, 64):
                sc, m = _get_k4(blk[4:16], is_); d1, m1 = d * F(sc), mn * F(m)
                sc, m = _get_k4(blk[4:16], is_ + 1); d2, m2 = d * F(sc), mn * F(m)
                for l in range(32):
                    y[bi, pos] = d1 * F(int(q[l]) & 15) - m1; pos += 1
                for l in range(32):
                    y[bi, pos] = d2 * F(int(q[l]) >> 4) - m2; pos += 1
                q = q[32:]; is_ += 2
    return y


def dequant_q4_k(data):
    return _dequant_k4(data, 15)


def dequant_q5_k(data):
    return _dequant_k4(data, 31)


# ------------------------------------------------------------------ Q8_K ----
def q8_k(x) -> bytes:
    b = _blocks(x, 256)
    out = np.empty((len(b), 292), np.uint8)
    for bi, blk in enumerate(b):
        mx = _signed_max(blk.reshape(1, -1))[0]
        if mx == 0 and not np.any(blk):
            out[bi, 4:260] = 0
            continue
        amax = np.abs(blk).max()
        if amax == 0:
            continue
        iscale = F(-127) / mx
        codes = np.minimum(_ni(iscale * blk).astype(np.int32), 127).astype(np.int8)
        out[bi, 4:260] = codes.view(np.uint8)
        out[bi, 260:292] = np.stack([codes[16 * j:16 * j + 16].sum(dtype=np.int32)
                                     for j in range(16)]).astype(np.int16).view(np.uint8).reshape(-1)
        out[bi, :4] = np.atleast_1d(np.float32(F(1) / iscale)).view(np.uint32).view(np.uint8)
    return out.tobytes()


def dequant_q8_k(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 292)
    d = a[:, :4].view(np.float32)[:, 0]
    return a[:, 4:260].view(np.int8).astype(np.float32) * d[:, None]


# -------------------------------------------------------------------- TQ ----
def _lround(x):
    x = np.asarray(x, dtype=np.float32)
    return np.sign(x) * np.floor(np.abs(x) + F(0.5))


def tq1_0(x) -> bytes:
    b = _blocks(x, 256)
    out = np.empty((len(b), 54), np.uint8)
    for bi, blk in enumerate(b):
        amax = np.abs(blk).max(); d = _f16(amax)
        id_ = F(1) / amax if amax != 0 else F(0)
        xptr = 0
        # 32-byte groups of 5 trits (160 values)
        for j in range(0, 32, 32):
            for m in range(32):
                q = 0
                for n in range(5):
                    q = (q * 3 + _ni1(_lround(blk[xptr + m + n * 32] * id_)) + 1) & 0xFF
                out[bi, j + m] = ((q * 256 + 242) // 243) & 0xFF
            xptr += 160
        # 16-byte groups of 5 trits (80 values)
        for j in range(32, 48, 16):
            for m in range(16):
                q = 0
                for n in range(5):
                    q = (q * 3 + _ni1(_lround(blk[xptr + m + n * 16] * id_)) + 1) & 0xFF
                out[bi, j + m] = ((q * 256 + 242) // 243) & 0xFF
            xptr += 80
        for j in range(4):
            q = 0
            for m in range(4):
                q = (q * 3 + _ni1(_lround(blk[xptr + j + m * 4] * id_)) + 1) & 0xFF
            q = (q * 3) & 0xFF
            out[bi, 48 + j] = ((q * 256 + 242) // 243) & 0xFF
        out[bi, 52:54] = _h2(amax)
    return out.tobytes()


def dequant_tq1_0(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 54)
    pow3 = [1, 3, 9, 27, 81, 243]
    y = np.empty((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[52:54].view(np.float16)[0]); pos = 0
        for j in range(0, 32, 32):
            for n in range(5):
                for m in range(32):
                    q = (int(blk[j + m]) * pow3[n]) & 0xFF
                    y[bi, pos] = F(((q * 3) >> 8) - 1) * d; pos += 1
        for j in range(32, 48, 16):
            for n in range(5):
                for m in range(16):
                    q = (int(blk[j + m]) * pow3[n]) & 0xFF
                    y[bi, pos] = F(((q * 3) >> 8) - 1) * d; pos += 1
        for n in range(4):
            for j in range(4):
                q = (int(blk[48 + j]) * pow3[n]) & 0xFF
                y[bi, pos] = F(((q * 3) >> 8) - 1) * d; pos += 1
    return y


def tq2_0(x) -> bytes:
    b = _blocks(x, 256)
    out = np.empty((len(b), 66), np.uint8)
    for bi, blk in enumerate(b):
        d = _f16(np.abs(blk).max())
        out[bi, 64:66] = _h2(np.abs(blk).max())
        id_ = F(1) / np.abs(blk).max() if np.abs(blk).max() != 0 else F(0)
        for j in range(0, 64, 32):
            for m in range(32):
                q = 0
                for n in range(4):
                    q += (((_ni1(_lround(blk[j * 4 + m + n * 32] * id_)) + 1) & 3) << (2 * n))
                out[bi, j + m] = q
    return out.tobytes()


def dequant_tq2_0(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 66)
    y = np.empty((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[64:66].view(np.float16)[0]); pos = 0
        for j in range(0, 64, 32):
            for l in range(4):
                for m in range(32):
                    y[bi, pos] = F(((int(blk[j + m]) >> (2 * l)) & 3) - 1) * d; pos += 1
    return y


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
        scale = F(0); denom = mx
    best = F(-1e30); is_on_grid = [True] * nsub; Laux = np.zeros(len(xb), np.int8)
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
            is_on_grid[k] = on_grid
        sumqx = F(0); sumq2 = F(0)
        for i in range(len(xb)):
            q = F(2 * int(Laux[i]) + 1)
            sumqx += weight[i] * q * xval[i]; sumq2 += weight[i] * q * q
        if sumq2 > 0 and sumqx * sumqx > best * sumq2:
            scale, best = sumqx / sumq2, (sumqx / sumq2) * sumqx; L = Laux.copy()
    if any(not g for g in is_on_grid) and scale > 0:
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
    out = np.empty((len(b), 66), np.uint8)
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
    out = np.empty((len(b), 74), np.uint8)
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
    out = np.empty((len(b), 82), np.uint8)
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
    out = np.empty((len(b), 98), np.uint8)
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
                                         1e-8, True, False, False, subsize=4)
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
    out = np.empty((len(b), 110), np.uint8)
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
    out = np.empty((len(b), 50), np.uint8)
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
    out = np.empty((len(b), 56), np.uint8)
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
    out = np.empty((len(b), 136), np.uint8)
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
    return y


# ------------------------------------------------------------- dequants IQ ----
def _grid_of(kgrid):
    return _iq2_data(kgrid, 3)[0] if len(kgrid) <= 512 else _iq2_data(kgrid, 3)[0]


def dequant_iq2_xxs(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 66)
    _vals = np.array([8, 25, 43], np.float32)
    grid = np.array([[ _vals[(int(kgrid_2bit_256[k]) >> (2 * i)) & 3] for i in range(8)] for k in range(256)], np.float32)
    y = np.empty((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[:2].view(np.float16)[0])
        q2 = blk[2:66].view(np.uint32)
        for ib in range(8):
            scale = d * (F(0.5) + F(int(q2[2 * ib + 1]) >> 28)) * F(0.25)
            if scale == 0:
                continue
            for k in range(4):
                gi = (int(q2[2 * ib]) >> (8 * k)) & 0xFF
                signs = ksigns_iq2xs[(int(q2[2 * ib + 1]) >> (7 * k)) & 0x7F]
                for j in range(8):
                    y[bi, 32 * ib + 8 * k + j] = scale * grid[gi, j] * F(-1 if signs & (1 << j) else 1)
    return y


def dequant_iq2_xs(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 74)
    grid = _iq2_data(kgrid_2bit_512, 3)[0]
    y = np.empty((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[:2].view(np.float16)[0])
        q2 = blk[2:66].view(np.uint16)
        for ib in range(16):
            scale = d * F(2 * (int(blk[66 + ib // 2]) >> (4 * (ib % 2)) & 0xF) + 1)
            if scale == 0:
                continue
            for k in range(2):
                gi = int(q2[2 * ib + k]) & 0x1FF
                signs = ksigns_iq2xs[int(q2[2 * ib + k]) >> 9]
                for j in range(8):
                    y[bi, 16 * ib + 8 * k + j] = scale * F(int(grid[gi, j])) * F(-1 if signs & (1 << j) else 1)
    return y


def dequant_iq2_s(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 82)
    grid = _iq2_data(kgrid_2bit_1024, 1)[0]
    y = np.empty((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[:2].view(np.float16)[0])
        for ib in range(16):
            scale = d * F(2 * (int(blk[74 + ib // 2]) >> (4 * (ib % 2)) & 0xF) + 1)
            if scale == 0:
                continue
            for k in range(2):
                i8 = 2 * ib + k
                gi = int(blk[2 + i8]) | (((int(blk[66 + i8 // 4]) >> (2 * (i8 % 4))) & 3) << 8)
                signs = int(blk[34 + i8])
                for j in range(8):
                    y[bi, 16 * ib + 8 * k + j] = scale * F(int(grid[gi, j])) * F(-1 if signs & (1 << j) else 1)
    return y


def dequant_iq3_xxs(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 98)
    grid = _iq3_data(kgrid_256, 3)[0]
    y = np.empty((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[:2].view(np.float16)[0])
        sas = blk[66:].view(np.uint32)
        for ib in range(8):
            aux = int(sas[ib])
            db = d * F(2 * (aux >> 28) + 1)
            for l in range(4):
                signs = ksigns_iq2xs[(aux >> (7 * l)) & 0x7F]
                g1, g2 = int(blk[2 + 8 * ib + 2 * l]), int(blk[2 + 8 * ib + 2 * l + 1])
                for j in range(4):
                    y[bi, 32 * ib + 8 * l + j] = db * F(int(grid[g1, j])) * F(-1 if signs & (1 << j) else 1)
                    y[bi, 32 * ib + 8 * l + 4 + j] = db * F(int(grid[g2, j])) * F(-1 if signs & (1 << (j + 4)) else 1)
    return y


def dequant_iq3_s(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 110)
    grid = _iq3_data(kgrid_512, 3)[0]
    y = np.empty((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[:2].view(np.float16)[0])
        for ib in range(8):
            scale = d * F(2 * (int(blk[106 + ib // 2]) >> (4 * (ib % 2)) & 0xF) + 1)
            if scale == 0:
                continue
            for l in range(4):
                signs = int(blk[74 + 4 * ib + l])
                for k in (2 * l, 2 * l + 1):
                    gi = int(blk[2 + 8 * ib + k]) | (((int(blk[66 + ib]) >> k) & 1) << 8)
                    for j in range(4):
                        y[bi, 32 * ib + 4 * k + j] = scale * F(int(grid[gi, j])) * F(-1 if signs & (1 << (4 * (k % 2) + j)) else 1)
    return y


def dequant_iq1_s(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 50)
    grid = np.asarray(iq1s_grid, np.uint64).view(np.int8).reshape(-1, 8)
    y = np.empty((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        d = np.float32(blk[:2].view(np.float16)[0])
        qh = blk[34:].view(np.uint16)
        for ib in range(8):
            dl = d * F(2 * ((int(qh[ib]) >> 12) & 7) + 1)
            delta = F(-0.125) if int(qh[ib]) & 0x8000 else F(0.125)
            for l in range(4):
                gi = int(blk[2 + 4 * ib + l]) | (((int(qh[ib]) >> (3 * l)) & 7) << 8)
                for j in range(8):
                    y[bi, 32 * ib + 8 * l + j] = dl * (F(int(grid[gi, j])) + delta)
    return y


def dequant_iq1_m(data) -> np.ndarray:
    a = np.frombuffer(data, np.uint8).reshape(-1, 56)
    grid = np.asarray(iq1s_grid, np.uint64).view(np.int8).reshape(-1, 8)
    y = np.empty((len(a), 256), np.float32)
    for bi, blk in enumerate(a):
        sc = blk[48:].view(np.uint16)
        su16 = (int(sc[0]) >> 12) | ((int(sc[1]) >> 8) & 0x00F0) | ((int(sc[2]) >> 4) & 0x0F00) | (int(sc[3]) & 0xF000)
        d = np.float32(np.atleast_1d(np.array(su16, np.uint16)).view(np.float16)[0])
        qh = blk[32:48]
        for ib in range(8):
            dl1 = d * F(2 * ((int(sc[ib // 2]) >> (6 * (ib % 2))) & 7) + 1)
            dl2 = d * F(2 * ((int(sc[ib // 2]) >> (6 * (ib % 2) + 3)) & 7) + 1)
            idx = [int(blk[4 * ib + l]) | ((int(qh[2 * ib + l // 2]) << (8 if l % 2 == 0 else 4)) & 0x700) for l in range(4)]
            delta = [F(-0.125) if int(qh[2 * ib]) & 0x08 else F(0.125),
                     F(-0.125) if int(qh[2 * ib]) & 0x80 else F(0.125),
                     F(-0.125) if int(qh[2 * ib + 1]) & 0x08 else F(0.125),
                     F(-0.125) if int(qh[2 * ib + 1]) & 0x80 else F(0.125)]
            for l in range(2):
                for j in range(8):
                    y[bi, 32 * ib + 8 * l + j] = dl1 * (F(int(grid[idx[l], j])) + delta[l])
            for l in range(2, 4):
                for j in range(8):
                    y[bi, 32 * ib + 8 * l + j] = dl2 * (F(int(grid[idx[l], j])) + delta[l])
    return y


# ---------------------------------------------------------------- dispatch ----
iq2_xxs = _iq2_xxs_impl
iq2_xs = _iq2_xs_impl
iq2_s = _iq2_s_impl
iq3_xxs = _iq3_xxs_impl
iq3_s = _iq3_s_impl
iq1_s = _iq1_s_impl
iq1_m = _iq1_m_impl

QUANTIZERS = {
    "Q1_0": q1_0, "Q4_0": q4_0, "Q4_1": q4_1, "Q5_0": q5_0, "Q5_1": q5_1,
    "Q2_K": q2_k, "Q3_K": q3_k, "Q4_K": q4_k, "Q5_K": q5_k_ref, "Q8_K": q8_k,
    "TQ1_0": tq1_0, "TQ2_0": tq2_0, "IQ4_XS": iq4_xs,
    "IQ1_S": iq1_s, "IQ1_M": iq1_m, "IQ2_XXS": iq2_xxs, "IQ2_XS": iq2_xs,
    "IQ2_S": iq2_s, "IQ3_XXS": iq3_xxs, "IQ3_S": iq3_s,
}
DEQUANTIZERS = {
    "Q2_K": dequant_q2_k, "Q3_K": dequant_q3_k, "Q4_K": dequant_q4_k,
    "Q5_K": dequant_q5_k, "Q8_K": dequant_q8_k, "TQ1_0": dequant_tq1_0,
    "TQ2_0": dequant_tq2_0, "IQ4_XS": dequant_iq4_xs,
    "IQ1_S": dequant_iq1_s, "IQ1_M": dequant_iq1_m, "IQ2_XXS": dequant_iq2_xxs,
    "IQ2_XS": dequant_iq2_xs, "IQ2_S": dequant_iq2_s, "IQ3_XXS": dequant_iq3_xxs,
    "IQ3_S": dequant_iq3_s,
}
