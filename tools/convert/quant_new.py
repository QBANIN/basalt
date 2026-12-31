"""New block quantizers/dequantizers, transcribed from ggml-quants.c @ pin
3cf03257f219afbe7334045ff7c6a06ac68c627d (reference `_ref` variants unless noted)."""

import numpy as np

from quant_tables import (  # noqa: F401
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
        L[i] = int(_nearest(F(iscale) * v))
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
        L[i] = l; w = weights[i]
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


# ---------------- 1/4/5-bit legacy ----------------

def q1_0(x):
    b = _blocks(x, 128, "Q1_0")
    out = np.empty((b.shape[0], 18), dtype=np.uint8)
    d = _f16(np.abs(b).sum(axis=1, dtype=F) / F(128))
    out[:, :2] = np.array([d], dtype=np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = np.packbits(b >= 0, axis=1)
    return out.reshape(-1)


def dequantize_q1_0(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 18)
    bits = np.unpackbits(b[:, 2:], axis=1)
    dcol = b[:, :2].copy().view(np.float16).astype(F)
    return np.where(bits == 1, dcol, -dcol).reshape(-1)


def _legacy_4bit(x, bits, with_min):
    """Shared q4_0/q4_1/q5_0/q5_1 layout; bits=4 or 5."""
    b = _blocks(x, 32, f"Q{bits}")
    nb = b.shape[0]
    if bits == 4:
        out = np.empty((nb, 18 if not with_min else 20), dtype=np.uint8)
        amax = np.abs(b).max(axis=1)
        idx = np.abs(b).argmax(axis=1)
        maxv = b[np.arange(nb), idx]
        d = _f16(maxv / F(-8))
        idv = np.where(d != 0, F(1) / np.where(d != 0, d, F(1)), F(0))
        codes = np.minimum(15, np.trunc(b * idv[:, None] + F(8.5)).astype(np.int8))
        out[:, :2] = np.array([d], dtype=np.float16).view(np.uint8).reshape(-1, 2)
        out[:, 2:] = _pack_nibbles(codes.astype(np.uint8))
    elif not with_min:  # q5_0
        out = np.empty((nb, 22), dtype=np.uint8)
        amax = np.abs(b).max(axis=1); idx = np.abs(b).argmax(axis=1)
        maxv = b[np.arange(nb), idx]
        d = _f16(maxv / F(-16))
        idv = np.where(d != 0, F(1) / np.where(d != 0, d, F(1)), F(0))
        codes = np.minimum(31, np.trunc(b * idv[:, None] + F(16.5)).astype(np.int32))
        qh = np.zeros((nb, 4), dtype=np.uint8)
        bits = ((codes & 0x10) >> 4).astype(np.uint8)
        for k in range(32):
            qh[:, k // 8] |= bits[:, k] << (k % 8)
        out[:, :2] = np.array([d], dtype=np.float16).view(np.uint8).reshape(-1, 2)
        out[:, 2:6] = qh
        out[:, 6:] = _pack_nibbles((codes & 0xF).astype(np.uint8))
    else:  # q5_1
        out = np.empty((nb, 24), dtype=np.uint8)
        mn = b.min(axis=1); mx = b.max(axis=1)
        d = _f16((mx - mn) / F(31)); m = _f16(mn)
        idv = np.where(d != 0, F(1) / np.where(d != 0, d, F(1)), F(0))
        codes = np.trunc((b - mn[:, None]) * idv[:, None] + F(0.5)).astype(np.uint8)
        qh = np.zeros((nb, 4), dtype=np.uint8)
        bits = ((codes & 0x10) >> 4).astype(np.uint8)
        for k in range(32):
            qh[:, k // 8] |= bits[:, k] << (k % 8)
        out[:, :2] = np.array([d], dtype=np.float16).view(np.uint8).reshape(-1, 2)
        out[:, 2:4] = np.array([m], dtype=np.float16).view(np.uint8).reshape(-1, 2)
        out[:, 4:8] = qh
        out[:, 8:] = _pack_nix(codes & 0xF)
    return out.reshape(-1)


def _pack_nix(codes):
    return codes[:, :16] | (codes[:, 16:] << 4)


def q4_0(x):
    return _legacy_4bit(x, 4, False)


def q4_1(x):
    b = _blocks(x, 32, "Q4_1")
    nb = b.shape[0]
    out = np.empty((nb, 20), dtype=np.uint8)
    mn = b.min(axis=1); mx = b.max(axis=1)
    d = _f16((mx - mn) / F(15)); m = _f16(mn)
    idv = np.where(d != 0, F(1) / np.where(d != 0, d, F(1)), F(0))
    codes = np.minimum(15, np.trunc((b - mn[:, None]) * idv[:, None] + F(0.5)).astype(np.int8))
    out[:, :2] = np.array([d], dtype=np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = np.array([m], dtype=np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 4:] = _pack_nibbles(codes.astype(np.uint8))
    return out.reshape(-1)


def q5_0(x):
    return _legacy_4bit(x, 5, False)


def q5_1(x):
    return _legacy_4bit(x, 5, True)


def _dequant_legacy(data, block_bytes, bits, with_min, offset, qh_off):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, block_bytes)
    nb = b.shape[0]
    d = b[:, :2].copy().view(np.float16).astype(F)
    if with_min:
        m = b[:, 2:4].copy().view(np.float16).astype(F)
    qs = b[:, offset:].reshape(nb, 16)
    lo = (qs & 0xF).astype(np.int32); hi = (qs >> 4).astype(np.int32)
    if bits == 4:
        if with_min:
            return np.concatenate([lo * d + m, hi * d + m], axis=1).reshape(-1)
        return np.concatenate([(lo - 8) * d, (hi - 8) * d], axis=1).reshape(-1)
    qh = b[:, qh_off:qh_off + 4].copy().view(np.uint32).reshape(-1)
    hi5 = np.zeros((nb, 32), dtype=np.uint8)
    hi5[:, :16] = ((qh[:, None] >> np.arange(16)) & 1) * 16
    hi5[:, 16:] = ((qh[:, None] >> (np.arange(16) + 16)) & 1) * 16
    codes = np.concatenate([lo, hi], axis=1) | hi5
    if with_min:
        return (codes * d + m).reshape(-1)
    return ((codes - 16) * d).reshape(-1)


def dequantize_q4_0(data):
    return _dequant_legacy(data, 18, 4, False, 2, 0)


def dequantize_q4_1(data):
    return _dequant_legacy(data, 20, 4, True, 4, 0)


def dequantize_q5_0(data):
    return _dequant_legacy(data, 22, 5, False, 6, 2)


def dequantize_q5_1(data):
    return _dequant_legacy(data, 24, 5, True, 8, 4)


# ---------------- Q8_K ----------------

def q8_k(x):
    b = _blocks(x, 256, "Q8_K")
    nb = b.shape[0]
    out = np.empty((nb, 292), dtype=np.uint8)
    qs = np.zeros((nb, 256), dtype=np.int8)
    d = np.zeros(nb, dtype=F)
    for i, row in enumerate(b):
        amax = F(0); maxv = F(0)
        for v in row:
            if abs(v) > amax:
                amax = abs(v); maxv = v
        if not amax:
            continue
        iscale = F(-127) / maxv
        qs[i] = np.minimum(127, _nearest(F(iscale) * row).astype(np.int32)).astype(np.int8)
        d[i] = F(1) / iscale
    out[:, 4:260] = qs.view(np.uint8)
    out[:, 260:292] = qs.reshape(nb, 16, 16).sum(axis=2, dtype=np.int32).astype(np.int16).view(np.uint8).reshape(nb, 32)
    out[:, 0:4] = d.astype(np.float32).view(np.uint8).reshape(nb, 4)
    return out.reshape(-1)


def dequantize_q8_k(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 292)
    d = b[:, 0:4].copy().view(np.float32).reshape(-1)
    return (d[:, None] * b[:, 4:260].view(np.int8).astype(F)).reshape(-1)


# ---------------- K-quants (_ref) ----------------

def _get_scale_min_k4(j, scales):
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    return (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4), \
        (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)


def q2_k(x):
    b = _blocks(x, 256, "Q2_K")
    nb = b.shape[0]
    out = np.empty((nb, 84), dtype=np.uint8)
    for i, row in enumerate(b):
        L = np.zeros(256, dtype=np.uint8)
        scales, mins = [], []
        max_scale = F(0); max_min = F(0)
        for j in range(16):
            grp = row[16 * j:16 * j + 16]
            s, m, lg = _make_qkx2(grp, np.abs(grp), 3, F(-0.5), F(0.1), 15, True)
            scales.append(s); mins.append(m); L[16 * j:16 * j + 16] = lg
            max_scale = max(max_scale, s); max_min = max(max_min, m)
        sb = np.zeros(16, dtype=np.uint8)
        if max_scale > 0:
            iscale = F(15) / max_scale
            for j in range(16):
                sb[j] = int(_nearest(F(iscale) * scales[j]))
            out[i, 0:2] = np.array([max_scale / F(15)], dtype=np.float16).view(np.uint8)
        if max_min > 0:
            iscale = F(15) / max_min
            for j in range(16):
                sb[j] |= int(_nearest(F(iscale) * mins[j])) << 4
            out[i, 2:4] = np.array([max_min / F(15)], dtype=np.float16).view(np.uint8)
        d = _f16(out[i, 0:2].copy().view(np.float16)).astype(F)
        dm = _f16(out[i, 2:4].copy().view(np.float16)).astype(F)
        for j in range(16):
            dd = d * (sb[j] & 0xF)
            if not dd:
                continue
            mm = dm * (sb[j] >> 4)
            L[16 * j:16 * j + 16] = _clamp(_nearest((row[16 * j:16 * j + 16] + mm) / dd), 0, 3).astype(np.uint8)
        out[i, 4:20] = sb
        qs = np.empty(64, dtype=np.uint8)
        for j in range(0, 256, 128):
            for l in range(32):
                qs[j // 4 + l] = L[j + l] | (L[j + l + 32] << 2) | (L[j + l + 64] << 4) | (L[j + l + 96] << 6)
        out[i, 20:84] = qs
    return out.reshape(-1)


def dequantize_q2_k(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 84)
    out = np.empty((b.shape[0], 256), dtype=F)
    for i, blk in enumerate(b):
        d = float(blk[:2].copy().view(np.float16)[0])
        mn = float(blk[2:4].copy().view(np.float16)[0])
        q = blk[20:]; scales = blk[4:20]
        pos = 0
        for n in range(0, 256, 128):
            shift = 0
            for _ in range(4):
                sc = scales[pos]; pos += 1
                dl = d * (sc & 0xF); ml = mn * (sc >> 4)
                for l in range(16):
                    out[i, n + _ * 32 + l] = dl * ((q[l] >> shift) & 3) - ml
                sc = scales[pos]; pos += 1
                dl = d * (sc & 0xF); ml = mn * (sc >> 4)
                for l in range(16):
                    out[i, n + _ * 32 + 16 + l] = dl * ((q[l + 16] >> shift) & 3) - ml
                shift += 2
            q = q[32:]
    return out.reshape(-1)


def q3_k(x):
    b = _blocks(x, 256, "Q3_K")
    nb = b.shape[0]
    out = np.empty((nb, 110), dtype=np.uint8)
    for i, row in enumerate(b):
        L = np.zeros(256, dtype=np.int8)
        scales = []
        max_scale = F(0); amax = F(0)
        for j in range(16):
            s, lg = _make_q3_quants(row[16 * j:16 * j + 16])
            scales.append(s); L[16 * j:16 * j + 16] = lg
            if abs(s) > amax:
                amax = abs(s); max_scale = s
        sb = np.zeros(12, dtype=np.uint8)
        if max_scale:
            iscale = F(-32) / max_scale
            for j in range(16):
                l = int(_clamp(int(_nearest(F(iscale) * scales[j])), -32, 31)) + 32
                if j < 8:
                    sb[j] = l & 0xF
                else:
                    sb[j - 8] |= (l & 0xF) << 4
                sb[j % 4 + 8] |= ((l >> 4) << (2 * (j // 4)))
            out[i, 96:98] = np.array([F(1) / iscale], dtype=np.float16).view(np.uint8)
        for j in range(16):
            sc = int(sb[j] & 0xF) if j < 8 else int(sb[j - 8] >> 4)
            sc |= ((int(sb[8 + j % 4]) >> (2 * (j // 4))) & 3) << 4
            sc -= 32
            dd = _f16(out[i, 96:98].copy().view(np.float16)).astype(F) * sc
            if not dd:
                continue
            L[16 * j:16 * j + 16] = _clamp(_nearest(row[16 * j:16 * j + 16] / dd), -4, 3).astype(np.int8) + 4
        hmask = np.zeros(32, dtype=np.uint8)
        for j in range(256):
            if L[j] > 3:
                hmask[j % 32] |= 1 << (j // 32)
                L[j] -= 4
        qs = np.empty(64, dtype=np.uint8)
        for j in range(0, 256, 128):
            for l in range(32):
                qs[j // 4 + l] = L[j + l] | (L[j + l + 32] << 2) | (L[j + l + 64] << 4) | (L[j + l + 96] << 6)
        out[i, 32:96] = qs
        out[i, 0:32] = hmask
        out[i, 96:110] = np.concatenate([np.zeros(2, dtype=np.uint8), sb]) if False else out[i, 96:110]
        out[i, 96:98] = out[i, 96:98]
        out[i, 98:110] = sb
    return out.reshape(-1)


def dequantize_q3_k(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 110)
    out = np.empty((b.shape[0], 256), dtype=F)
    for i, blk in enumerate(b):
        d_all = float(blk[96:98].copy().view(np.float16)[0])
        aux32 = np.zeros(4, dtype=np.uint32)
        aux32[:3] = np.frombuffer(blk[98:110].tobytes(), dtype=np.uint32).copy()
        tmp = int(aux32[2])
        aux32[2] = ((int(aux32[0]) >> 4) & 0x0F0F0F0F) | (((tmp >> 4) & 0x03030303) << 4)
        aux32[3] = ((int(aux32[1]) >> 4) & 0x0F0F0F0F) | (((tmp >> 6) & 0x03030303) << 4)
        aux32[0] = (int(aux32[0]) & 0x0F0F0F0F) | (((tmp >> 0) & 0x03030303) << 4)
        aux32[1] = (int(aux32[1]) & 0x0F0F0F0F) | (((tmp >> 2) & 0x03030303) << 4)
        scales = aux32.view(np.int8)
        q = blk[32:96]; hm = blk[0:32]
        pos = 0; shift = 0; m = 1
        for n in range(0, 256, 128):
            shift = 0
            for _ in range(4):
                dl = d_all * (scales[pos] - 32); pos += 1
                for l in range(16):
                    out[i, n + _ * 32 + l] = dl * (int((q[l] >> shift) & 3) - (0 if hm[l] & m else 4))
                dl = d_all * (scales[pos] - 32); pos += 1
                for l in range(16):
                    out[i, n + _ * 32 + 16 + l] = dl * (int((q[l + 16] >> shift) & 3) - (0 if hm[l + 16] & m else 4))
                shift += 2; m <<= 1
            q = q[32:]
    return out.reshape(-1)


def _k4_quantize(x, nmax, rmin, nstep):
    """q4_K/q5_K _ref core: returns (out (nb, bytes), qh or None)."""
    b = _blocks(x, 256, "K4")
    nb = b.shape[0]
    byte_size = 144 if nmax == 15 else 176
    out = np.empty((nb, byte_size), dtype=np.uint8)
    for i, row in enumerate(b):
        L = np.zeros(256, dtype=np.uint8)
        scales, mins = [], []
        max_scale = F(0); max_min = F(0)
        for j in range(8):
            grp = row[32 * j:32 * j + 32]
            w = np.sqrt(np.sum(grp * grp, dtype=F) / F(32)) + np.abs(grp)
            s, m, lg = _make_qkx2(grp, w, nmax, F(rmin), F(0.1), nstep, False)
            scales.append(s); mins.append(m); L[32 * j:32 * j + 32] = lg
            max_scale = max(max_scale, s); max_min = max(max_min, m)
        inv_scale = F(63) / max_scale if max_scale > 0 else F(0)
        inv_min = F(63) / max_min if max_min > 0 else F(0)
        sb = np.zeros(12, dtype=np.uint8)
        for j in range(8):
            ls = int(_clamp(int(_nearest(F(inv_scale) * scales[j])), 0, 63))
            lm = int(_clamp(int(_nearest(F(inv_min) * mins[j])), 0, 63))
            if j < 4:
                sb[j] = ls; sb[j + 4] = lm
            else:
                sb[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4)
                sb[j - 4] |= ((ls >> 4) << 6)
                sb[j] |= ((lm >> 4) << 6)
        out[i, 0:2] = np.array([max_scale / F(63)], dtype=np.float16).view(np.uint8)
        out[i, 2:4] = np.array([max_min / F(63)], dtype=np.float16).view(np.uint8)
        dd_all = _f16(out[i, 0:2].copy().view(np.float16)).astype(F)
        dm_all = _f16(out[i, 2:4].copy().view(np.float16)).astype(F)
        for j in range(8):
            sc, mm = _get_scale_min_k4(j, sb)
            dd = dd_all * sc
            if not dd:
                continue
            dm = dm_all * mm
            L[32 * j:32 * j + 32] = _clamp(_nearest((row[32 * j:32 * j + 32] + dm) / dd), 0, nmax).astype(np.uint8)
        out[i, 4:16] = sb
        if nmax == 15:
            q = np.empty(128, dtype=np.uint8)
            for j in range(0, 256, 64):
                q[j // 2:j // 2 + 32] = L[j:j + 32] | (L[j + 32:j + 64] << 4)
            out[i, 16:144] = q
        else:
            qh = np.zeros(32, dtype=np.uint8)
            ql = np.empty(128, dtype=np.uint8)
            m1, m2 = 1, 2
            for n in range(0, 256, 64):
                for j in range(32):
                    l1 = int(L[n + j]); l2 = int(L[n + j + 32])
                    if l1 > 15:
                        l1 -= 16; qh[j] |= m1
                    if l2 > 15:
                        l2 -= 16; qh[j] |= m2
                    ql[n // 2 + j] = l1 | (l2 << 4)
                m1 <<= 2; m2 <<= 2
            out[i, 16:48] = qh
            out[i, 48:176] = ql
    return out.reshape(-1)


def q4_k(x):
    return _k4_quantize(x, 15, -1.0, 20)


def q5_k_ref(x):
    return _k4_quantize(x, 31, -0.5, 15)


def _dequant_k4(data, byte_size, with_high):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, byte_size)
    out = np.empty((b.shape[0], 256), dtype=F)
    for i, blk in enumerate(b):
        d = float(blk[0:2].copy().view(np.float16)[0])
        mn = float(blk[2:4].copy().view(np.float16)[0])
        scales = blk[4:16]
        pos = 0
        if not with_high:
            q = blk[16:144]
            for j in range(0, 256, 64):
                sc, mm = _get_scale_min_k4(pos, scales)
                d1, m1 = d * sc, mn * mm
                sc, mm = _get_scale_min_k4(pos + 1, scales)
                d2, m2 = d * sc, mn * mm
                out[i, j:j + 32] = d1 * (q[j // 2:j // 2 + 32] & 0xF).astype(F) - m1
                out[i, j + 32:j + 64] = d2 * (q[j // 2:j // 2 + 32] >> 4).astype(F) - m2
                pos += 2
        else:
            qh = blk[16:48]; ql = blk[48:176]
            u1, u2 = 1, 2
            for j in range(0, 256, 64):
                sc, mm = _get_scale_min_k4(pos, scales)
                d1, m1 = d * sc, mn * mm
                sc, mm = _get_scale_min_k4(pos + 1, scales)
                d2, m2 = d * sc, mn * mm
                qq = ql[j // 2:j // 2 + 32]
                out[i, j:j + 32] = d1 * ((qq & 0xF).astype(F) + np.where(qh & u1, 16, 0)) - m1
                out[i, j + 32:j + 64] = d2 * ((qq >> 4).astype(F) + np.where(qh & u2, 16, 0)) - m2
                pos += 2; u1 <<= 2; u2 <<= 2
    return out.reshape(-1)


def dequantize_q4_k(data):
    return _dequant_k4(data, 144, False)


def dequantize_q5_k(data):
    return _dequant_k4(data, 176, True)


# ---------------- TQ ----------------

def tq1_0(x):
    b = _blocks(x, 256, "TQ1_0")
    nb = b.shape[0]
    out = np.empty((nb, 54), dtype=np.uint8)
    for i, row in enumerate(b):
        amax = np.abs(row).max()
        d = _f16(amax)
        idv = F(1) / amax if amax else F(0)
        xi = np.clip(np.round(row * idv).astype(np.int32) + 1, 0, 2)  # lroundf
        # first 32 bytes: 5 trits per byte from x[m + n*32], n=0..4
        qs = np.zeros(48, dtype=np.uint8)
        for m in range(32):
            q = 0
            for n in range(5):
                q = q * 3 + int(xi[m + n * 32])
            qs[m] = (q * 256 + 242) // 243
        for m in range(16):
            q = 0
            for n in range(5):
                q = q * 3 + int(xi[160 + m + n * 16])
            qs[32 + m] = (q * 256 + 242) // 243
        qh = np.zeros(4, dtype=np.uint8)
        for j in range(4):
            q = 0
            for m in range(4):
                q = q * 3 + int(xi[240 + j + m * 4])
            q *= 3
            qh[j] = (q * 256 + 242) // 243
        out[i, :2] = np.array([d], dtype=np.float16).view(np.uint8)
        out[i, 2:50] = qs
        out[i, 50:54] = qh
    return out.reshape(-1)


def dequantize_tq1_0(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 54)
    out = np.empty((b.shape[0], 256), dtype=F)
    pow3 = [1, 3, 9, 27, 81]
    for i, blk in enumerate(b):
        d = float(blk[:2].copy().view(np.float16)[0])
        pos = 0
        for n in range(5):
            for m in range(32):
                q = (int(blk[2 + m]) * pow3[n]) & 0xFF
                out[i, pos] = ((q * 3) >> 8) - 1
                pos += 1
        for n in range(5):
            for m in range(16):
                q = (int(blk[2 + 32 + m]) * pow3[n]) & 0xFF
                out[i, pos] = ((q * 3) >> 8) - 1
                pos += 1
        for n in range(4):
            for j in range(4):
                q = (int(blk[50 + j]) * pow3[n]) & 0xFF
                out[i, pos] = ((q * 3) >> 8) - 1
                pos += 1
        out[i] *= d
    return out.reshape(-1)


def tq2_0(x):
    b = _blocks(x, 256, "TQ2_0")
    nb = b.shape[0]
    out = np.empty((nb, 66), dtype=np.uint8)
    for i, row in enumerate(b):
        amax = np.abs(row).max()
        d = _f16(amax)
        idv = F(1) / amax if amax else F(0)
        xi = np.round(row * idv).astype(np.int32) + 1
        qs = np.zeros(64, dtype=np.uint8)
        for m in range(32):
            q = 0
            for n in range(4):
                q |= (int(xi[m + n * 32]) & 3) << (2 * n)
            qs[m] = q
        for m in range(32):
            q = 0
            for n in range(4):
                q |= (int(xi[128 + m + n * 32]) & 3) << (2 * n)
            qs[32 + m] = q
        out[i, :2] = np.array([d], dtype=np.float16).view(np.uint8)
        out[i, 2:66] = qs
    return out.reshape(-1)


def dequantize_tq2_0(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 66)
    out = np.empty((b.shape[0], 256), dtype=F)
    for i, blk in enumerate(b):
        d = float(blk[:2].copy().view(np.float16)[0])
        pos = 0
        for j in range(0, 64, 32):
            for l in range(4):
                for m in range(32):
                    out[i, pos] = int((int(blk[2 + j + m]) >> (2 * l)) & 3) - 1
                    pos += 1
        out[i] *= d
    return out.reshape(-1)
