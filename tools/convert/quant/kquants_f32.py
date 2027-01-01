"""K-quants: Q2_K/Q3_K/Q4_K/Q5_K_ref/Q8_K (ggml-quants.c @ pin 3cf03257)."""
from __future__ import annotations

import numpy as np


F = np.float32
_EPS = F(1e-15)


def _blocks(x, n):
    a = np.asarray(x, dtype=np.float32)
    if a.size % n:
        raise ValueError(f"length {a.size} is not a multiple of block size {n}")
    return a.reshape(-1, n)


def _f16(x) -> np.float32:
    return np.float32(np.float16(x))


def _h2(x):
    return np.atleast_1d(np.asarray(x, np.float16)).view(np.uint8).reshape(-1, 2)


def _ni(x):
    x = np.asarray(x, dtype=np.float32) + F(12582912.0)
    return (x.view(np.int32) & 0x7FFFFF) - 0x400000


def _ni1(x) -> int:
    return int(_ni(np.float32(x)))


def _signed_max(a):
    idx = np.argmax(np.abs(a), axis=1)
    return a[np.arange(a.shape[0]), idx]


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


