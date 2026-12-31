"""Helpers shared by all quantizers (ggml-quants.c @ pin 3cf03257)."""
import numpy as np
from quant_tables import (
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
    KGRID_1BIT_2048, KGRID_256, KGRID_2BIT_1024, KGRID_2BIT_256, KGRID_2BIT_512,
    KGRID_512, KVALUES_IQ4NL, KMASK_IQ2XS, KSIGNS_IQ2XS,
)

F = np.float32
EPS = F(1e-15)
_KVALUES_IQ4NL = np.array(KVALUES_IQ4NL, dtype=np.int32)


def _f16(v):
    return np.float16(np.asarray(v, dtype=F)).astype(F)


def _nearest(x):
    """ggml nearest_int: round half away from zero."""
    x = np.asarray(x, dtype=F)
    return np.sign(x) * np.floor(np.abs(x) + F(0.5))


def _clamp(v, lo, hi):
    return np.minimum(np.maximum(v, lo), hi)


def _blocks(x, block, name):
    x = np.ascontiguousarray(x, dtype=F).reshape(-1)
    if x.size % block:
        raise ValueError(f"{name}: length {x.size} is not a multiple of block {block}")
    return x.reshape(-1, block)


def _pack_nibbles(codes):
    """codes (n, 32) 0..15 -> (n, 16): first half low nibble, second half high."""
    return codes[:, :16] | (codes[:, 16:] << 4)


def _make_qkx2(x, weights, nmax, rmin, rdelta, nstep, use_mad):
    """ggml make_qkx2_quants: returns (scale, the_min, L uint8 array)."""
    x = np.asarray(x, dtype=F); weights = np.asarray(weights, dtype=F)
    n = x.size
    mn, mx = float(x[0]), float(x[0])
    sum_w, sum_x = float(weights[0]), float(weights[0]) * float(x[0])
    for i in range(1, n):
        mn = min(mn, float(x[i])); mx = max(mx, float(x[i]))
        sum_w += float(weights[i]); sum_x += float(weights[i]) * float(x[i])
    if mn > 0:
        mn = 0.0
    if mx == mn:
        return F(0), F(-mn), np.zeros(n, dtype=np.uint8)
    iscale = F(nmax) / F(mx - mn); scale = F(1) / iscale
    L = np.empty(n, dtype=np.uint8)
    best_error = F(0)
    for i in range(n):
        l = int(_nearest(F(iscale) * (x[i] - F(mn))))
        L[i] = int(_clamp(l, 0, nmax))
        diff = scale * F(L[i]) + F(mn) - x[i]
        diff = abs(diff) if use_mad else diff * diff
        best_error += weights[i] * diff
    if nstep < 1:
        return scale, F(-mn), L
    for is_ in range(nstep + 1):
        iscale = F(rmin + rdelta * is_ + nmax) / F(mx - mn)
        Laux = np.empty(n, dtype=np.uint8)
        sum_l = sum_l2 = sum_xl = F(0)
        for i in range(n):
            l = int(_nearest(F(iscale) * (x[i] - F(mn))))
            Laux[i] = int(_clamp(l, 0, nmax))
            w = weights[i]
            sum_l += w * F(Laux[i]); sum_l2 += w * F(Laux[i]) ** 2; sum_xl += w * F(Laux[i]) * x[i]
        D = F(sum_w) * sum_l2 - sum_l * sum_l
        if D > 0:
            this_scale = (F(sum_w) * sum_xl - F(sum_x) * sum_l) / D
            this_min = (sum_l2 * F(sum_x) - sum_l * sum_xl) / D
            if this_min > 0:
                this_min = F(0); this_scale = sum_xl / sum_l2
            cur_error = F(0)
            for i in range(n):
                diff = this_scale * F(Laux[i]) + this_min - x[i]
                diff = abs(diff) if use_mad else diff * diff
                cur_error += weights[i] * diff
            if cur_error < best_error:
                L = Laux.copy(); best_error = cur_error; scale = this_scale; mn = float(this_min)
    return scale, F(-mn), L


def _make_q3_quants(x, nmax=4):
    """ggml make_q3_quants(..., do_rmse=True): returns (scale, L int8 array)."""
    x = np.asarray(x, dtype=F)
    maxv, amax = F(0), F(0)
    for v in x:
        if abs(v) > amax:
            amax = abs(v); maxv = v
    if amax < EPS:
        return F(0), np.zeros(x.size, dtype=np.int8)
    iscale = F(-nmax) / maxv
    L = np.empty(x.size, dtype=np.int8)
    sumlx = suml2 = F(0)
    for i, v in enumerate(x):
        l = int(_clamp(int(_nearest(F(iscale) * v)), -nmax, nmax - 1))
        L[i] = l
        w = v * v; sumlx += w * v * F(l); suml2 += w * F(l) * F(l)
    for _ in range(5):
        changed = 0
        for i, v in enumerate(x):
            w = v * v
            slx = sumlx - w * v * F(L[i])
            if slx > 0:
                sl2 = suml2 - w * F(L[i]) * F(L[i])
                new_l = int(_clamp(int(_nearest(v * sl2 / slx)), -nmax, nmax - 1))
                if new_l != L[i]:
                    slx2 = slx + w * v * F(new_l); sl22 = sl2 + w * F(new_l) * F(new_l)
                    if sl22 > 0 and slx2 * slx2 * suml2 > sumlx * sumlx * sl22:
                        L[i] = new_l; sumlx = slx2; suml2 = sl22; changed += 1
        if not changed:
            break
    return (sumlx / suml2 if suml2 > 0 else F(0)), L + nmax


def _make_qp_quants(x, nmax, weights):
    """ggml make_qp_quants (used by iq2_xxs only)."""
    x = np.asarray(x, dtype=F); weights = np.asarray(weights, dtype=F)
    maxv = F(0)
    for v in x:
        maxv = max(maxv, v)
    if maxv < EPS:
        return F(0), np.zeros(x.size, dtype=np.uint8)
    iscale = F(nmax) / maxv
    L = np.empty(x.size, dtype=np.uint8)
    for i, v in enumerate(x):
        L[i] = int(_nearest(F(iscale) * v)) % 256
    scale = F(1) / iscale
    best_mse = F(0)
    for i, v in enumerate(x):
        diff = v - scale * F(L[i]); best_mse += weights[i] * diff * diff
    for is_ in range(-4, 5):
        if is_ == 0:
            continue
        iscale_is = F(0.1 * is_ + nmax) / maxv
        scale_is = F(1) / iscale_is
        mse = F(0)
        for i, v in enumerate(x):
            l = int(_clamp(int(_nearest(F(iscale_is) * v)), -10**9, nmax))
            diff = v - scale_is * F(l); mse += weights[i] * diff * diff
        if mse < best_mse:
            best_mse = mse; iscale = iscale_is
    sumlx = suml2 = F(0)
    for i, v in enumerate(x):
        l = int(_clamp(int(_nearest(F(iscale) * v)), -10**9, nmax))
        L[i] = l % 256; w = weights[i]
        sumlx += w * v * F(l); suml2 += w * F(l) * F(l)
    for _ in range(5):
        changed = 0
        for i, v in enumerate(x):
            w = weights[i]
            slx = sumlx - w * v * F(L[i]); sl2 = suml2 - w * F(L[i]) * F(L[i])
            if slx > 0 and sl2 > 0:
                new_l = int(_clamp(int(_nearest(v * sl2 / slx)), -10**9, nmax))
                if new_l != L[i]:
                    slx2 = slx + w * v * F(new_l); sl22 = sl2 + w * F(new_l) * F(new_l)
                    if slx2 * slx2 * suml2 > sumlx * sumlx * sl22:
                        L[i] = new_l; sumlx = slx2; suml2 = sl22; changed += 1
        if not changed:
            break
    return (sumlx / suml2 if suml2 > 0 else F(0)), L


def _best_index_int8(values, x):
    """ggml best_index_int8 over sorted int8 codebook `values`."""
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

__all__ = [n for n in list(globals()) if not n.startswith('__')]
