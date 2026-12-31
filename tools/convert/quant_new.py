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
        out[i, :48] = qs
        out[i, 48:52] = qh
        out[i, 52:54] = np.array([d], dtype=np.float16).view(np.uint8)
    return out.reshape(-1)


def dequantize_tq1_0(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 54)
    out = np.empty((b.shape[0], 256), dtype=F)
    pow3 = [1, 3, 9, 27, 81]
    for i, blk in enumerate(b):
        d = float(blk[52:54].copy().view(np.float16)[0])
        pos = 0
        for n in range(5):
            for m in range(32):
                q = (int(blk[m]) * pow3[n]) & 0xFF
                out[i, pos] = ((q * 3) >> 8) - 1
                pos += 1
        for n in range(5):
            for m in range(16):
                q = (int(blk[32 + m]) * pow3[n]) & 0xFF
                out[i, pos] = ((q * 3) >> 8) - 1
                pos += 1
        for n in range(4):
            for j in range(4):
                q = (int(blk[48 + j]) * pow3[n]) & 0xFF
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
        out[i, :64] = qs
        out[i, 64:66] = np.array([d], dtype=np.float16).view(np.uint8)
    return out.reshape(-1)


def dequantize_tq2_0(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 66)
    out = np.empty((b.shape[0], 256), dtype=F)
    for i, blk in enumerate(b):
        d = float(blk[64:66].copy().view(np.float16)[0])
        pos = 0
        for j in range(0, 64, 32):
            for l in range(4):
                for m in range(32):
                    out[i, pos] = int((int(blk[j + m]) >> (2 * l)) & 3) - 1
                    pos += 1
        out[i] *= d
    return out.reshape(-1)

# ---------------- IQ quants (ggml-quants.c @ pin, _ref / no imatrix) ----------------
# Quant weights are all 1.0 (llama-quant passes an all-ones vector without an
# imatrix). Grids are built from quant_tables exactly as iq2xs_init_impl /
# iq3xs_init_impl do: a grid point is 8 (IQ2/IQ1) or 4 (IQ3) lanes of
# 2/3-bit codes, stored as int8 position 2*code+1. Neighbour lists keep the
# first `nwant` distinct squared-distance groups, sorted by (dist2, index).

def _grid_pos(codes, lanes, bits):
    arr = np.asarray(codes, dtype=np.int64)
    pos = np.empty((arr.size, lanes), dtype=np.int8)
    for k in range(lanes):
        pos[:, k] = (2 * ((arr >> (bits * k)) & ((1 << bits) - 1)) + 1).astype(np.int8)
    return pos


def _packed_pos(table, lanes):
    """uint64/uint32 tables whose bytes encode grid positions; normalize to 2*l+1.

    IQ3_S bytes already are 2*l+1; IQ3_XXS bytes are 8*l+4 (62 for l=7)."""
    pos = np.array(table, dtype=np.uint64 if lanes == 8 else np.uint32).view(np.uint8).reshape(-1, lanes).astype(np.int16)
    if pos.max() > 16:
        pos = 2 * ((pos - 4) // 8) + 1
    return pos.astype(np.int8)


def _grid_bytes(table, lanes):
    return np.array(table, dtype=np.uint64 if lanes == 8 else np.uint32).view(np.uint8).reshape(-1, lanes)


_NEIGH_CACHE = {}


def _neighbours(pos_grid, u, nwant):
    key = (pos_grid.tobytes(), u, nwant)
    if key in _NEIGH_CACHE:
        return _NEIGH_CACHE[key]
    lanes = pos_grid.shape[1]
    bits = 2 if lanes == 8 else 3
    target = np.array([2 * ((u >> (bits * k)) & ((1 << bits) - 1)) + 1 for k in range(lanes)], dtype=np.int32)
    d2 = ((pos_grid.astype(np.int32) - target) ** 2).sum(axis=1)
    order = sorted(range(len(pos_grid)), key=lambda j: (int(d2[j]), j))
    out, nhave, cur = [], 1, int(d2[order[0]])
    for j in order:
        if int(d2[j]) > cur:
            if nhave == nwant:
                break
            cur = int(d2[j]); nhave += 1
        out.append(j)
    _NEIGH_CACHE[key] = out
    return out


def _code_to_index(pos_grid, lanes, bits, xxs=False):
    m = {}
    for idx, row in enumerate(pos_grid):
        code = 0
        for k, v in enumerate(row):
            # IQ3_XXS grid bytes are 8*l+4 (62 for l=7); others are 2*l+1.
            lane = (int(v) - 4) // 8 if xxs else (int(v) - 1) // 2
            code |= lane << (bits * k)
        m[code] = idx
    return m


def _best_neighbour(neighbours, pos_grid, xval, weight, scale):
    best_d2, best_idx = None, -1
    for idx in neighbours:
        d2 = float(np.sum(np.asarray(weight, dtype=F) * (np.asarray(scale * pos_grid[idx], dtype=F) - np.asarray(xval, dtype=F)) ** 2))
        if best_d2 is None or d2 < best_d2:
            best_d2, best_idx = d2, idx
    return best_idx


def _fold_signs(xb, weight, parity):
    xval = np.abs(np.asarray(xb, dtype=F))
    signs = 0
    for i, v in enumerate(xb):
        if v < 0:
            signs |= 1 << i
    if parity and bin(signs).count("1") % 2:
        imin = int(np.argmin(np.asarray(weight, dtype=F) * np.asarray(xb, dtype=F) ** 2))
        xval[imin] = -xval[imin]
        signs ^= 1 << imin
    return xval, signs


def _pack_code(lanes_vals, bits):
    u = 0
    for k, v in enumerate(lanes_vals):
        u |= int(v) << (bits * k)
    return u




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


# ---------------- IQ3 (D4 lattice, 4 lanes of 3 bits) ----------------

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


# ---------------- IQ1 (ternary grids, IQ1S_GRID) ----------------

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


# ---------------- IQ2 dequant ----------------

def _dequant_iq2(data, block, kind):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, block)
    out = np.empty((b.shape[0], 256), dtype=F)
    if kind == "xxs":
        grid = _grid_bytes(IQ2XXS_GRID, 8)
        for i, blk in enumerate(b):
            d = float(blk[:2].copy().view(np.float16)[0])
            pos = 0
            for ib in range(8):
                aux32 = blk[2 + 8 * ib:2 + 8 * ib + 8].copy().view(np.uint32)
                db = d * (0.5 + (int(aux32[1]) >> 28)) * 0.25
                for l in range(4):
                    sgn = KSIGNS_IQ2XS[(int(aux32[1]) >> (7 * l)) & 127]
                    g = grid[int(blk[2 + 8 * ib + l])]
                    for j in range(8):
                        out[i, pos + j] = db * g[j] * (-1 if sgn & KMASK_IQ2XS[j] else 1)
                    pos += 8
    elif kind == "xs":
        grid = _grid_bytes(IQ2XS_GRID, 8)
        for i, blk in enumerate(b):
            d = float(blk[:2].copy().view(np.float16)[0])
            pos = 0
            for ib in range(8):
                sc = blk[66 + ib]
                for half in range(2):
                    db = d * (0.5 + (sc & 0xf if half == 0 else sc >> 4)) * 0.25
                    for l in range(2 * half, 2 * half + 2):
                        word = int.from_bytes(blk[2 + 8 * ib + 2 * l:2 + 8 * ib + 2 * l + 2], 'little')
                        sgn = KSIGNS_IQ2XS[word >> 9]
                        g = grid[word & 511]
                        for j in range(8):
                            out[i, pos + j] = db * g[j] * (-1 if sgn & KMASK_IQ2XS[j] else 1)
                        pos += 8
    else:  # IQ2_S
        grid = _grid_bytes(IQ2S_GRID, 8)
        for i, blk in enumerate(b):
            d = float(blk[:2].copy().view(np.float16)[0])
            pos = 0
            for ib in range(8):
                sc = blk[74 + ib]
                for l in range(4):
                    db = d * (0.5 + ((sc & 0xf) if l < 2 else (sc >> 4))) * 0.25
                    gi = int(blk[2 + 4 * ib + l]) | ((int(blk[66 + ib]) << (8 - 2 * l)) & 0x300)
                    sgn = blk[34 + 4 * ib + l]
                    g = grid[gi & 1023]
                    for j in range(8):
                        out[i, pos + j] = db * g[j] * (-1 if sgn & KMASK_IQ2XS[j] else 1)
                    pos += 8
    return out.reshape(-1)


def dequantize_iq2_xxs(data): return _dequant_iq2(data, 66, "xxs")
def dequantize_iq2_xs(data): return _dequant_iq2(data, 74, "xs")
def dequantize_iq2_s(data): return _dequant_iq2(data, 82, "s")


def iq2_xxs(x):
    pos, idx = _iq2_grid(KGRID_2BIT_256)
    return _iq2_quantize(x, 66, pos, idx, 2, True, F(1e-15), False,
                         lambda row: np.sum(np.asarray(row, dtype=F) ** 2) / F(256))


def iq2_xs(x):
    pos, idx = _iq2_grid(KGRID_2BIT_512)
    return _iq2_quantize(x, 74, pos, idx, 2, True, F(1e-15), True,
                         lambda row: np.sum(np.asarray(row, dtype=F) ** 2) / F(256))


def iq2_s(x, imatrix=False):
    pos, idx = _iq2_grid(KGRID_2BIT_1024)
    return _iq2_quantize(x, 82, pos, idx, 1, False, F(1e-8), True,
                         lambda row: F(2) * np.sum(np.asarray(row, dtype=F) ** 2) / F(256), s_weight=True, imatrix=imatrix)


# ---------------- IQ4_XS / IQ4_NL (shared iq4_nl_impl) ----------------

def _iq4_nl_impl(x, super_size, ntry, imatrix=False):
    """quantize_row_iq4_nl_impl: super_size 32 (IQ4_NL, ntry -1) or 256 (IQ4_XS, ntry 7)."""
    values = np.asarray(KVALUES_IQ4NL, dtype=F)
    blocks = _blocks(x, super_size, "IQ4_NL")
    if super_size == 32:
        out = np.empty((blocks.shape[0], 18), dtype=np.uint8)
    else:
        out = np.empty((blocks.shape[0], 136), dtype=np.uint8)
    for i, row in enumerate(blocks):
        sigma2 = F(2) * np.sum(np.asarray(row, dtype=F) ** 2) / F(super_size)
        L = np.zeros(super_size, dtype=np.uint8)
        scales = []
        max_scale = F(0); amax_scale = F(0)
        for ib in range(super_size // 32):
            xb = np.asarray(row[32 * ib:32 * ib + 32], dtype=F)
            weight = np.sqrt(sigma2 + xb ** 2) if imatrix else xb ** 2
            amax = F(0); maxv = F(0)
            for v in xb:
                if abs(v) > amax:
                    amax = abs(v); maxv = v
            if amax < EPS:
                scales.append(F(0)); continue
            d = -maxv / values[0] if ntry > 0 else maxv / values[0]
            idv = F(1) / d if d else F(0)
            Lb = [_best_index_int8(values, float(idv * v)) for v in xb]
            sqx = sq2 = F(0)
            for j, v in enumerate(xb):
                q = values[Lb[j]]; sqx += weight[j] * q * v; sq2 += weight[j] * q * q
            d = sqx / sq2 if sq2 > 0 else F(0)
            best = d * sqx
            for itry in range(-ntry, ntry + 1):
                idv = F(itry + values[0]) / maxv
                Lb = [_best_index_int8(values, float(idv * v)) for v in xb]
                sqx = sq2 = F(0)
                for j, v in enumerate(xb):
                    q = values[Lb[j]]; sqx += weight[j] * q * v; sq2 += weight[j] * q * q
                if sq2 > 0 and sqx * sqx > best * sq2:
                    d = sqx / sq2; best = d * sqx
            scales.append(F(d))
            if abs(d) > amax_scale:
                amax_scale = abs(d); max_scale = F(d)
            L[32 * ib:32 * ib + 32] = Lb
        if super_size > 32:
            d_super = -max_scale / F(32)
            out[i, :2] = np.array([d_super], dtype=np.float16).view(np.uint8)
            idv = F(1) / d_super if d_super else F(0)
            scales_h = np.zeros(1, dtype=np.uint16)
            scales_l = np.zeros(4, dtype=np.uint8)
            for ib in range(super_size // 32):
                l = int(_clamp(int(_nearest(idv * scales[ib])), -32, 31))
                dl = d_super * l
                idl = F(1) / dl if dl else F(0)
                L[32 * ib:32 * ib + 32] = [_best_index_int8(values, float(idl * v)) for v in row[32 * ib:32 * ib + 32]]
                l += 32
                if ib % 2 == 0:
                    scales_l[ib // 2] = l & 0xf
                else:
                    scales_l[ib // 2] |= (l & 0xf) << 4
                scales_h[ib // 8] |= np.uint16(l >> 4) << np.uint16(2 * (ib % 8))
            out[i, 2:4] = scales_h.view(np.uint8)
            out[i, 4:8] = scales_l
            q4_off = 8
        else:
            out[i, :2] = np.array([scales[0]], dtype=np.float16).view(np.uint8)
            q4_off = 2
        for j in range(super_size // 32):
            for k in range(16):
                out[i, q4_off + 16 * j + k] = L[32 * j + k] | (L[32 * j + 16 + k] << 4)
    return out.reshape(-1)


def iq4_nl_ref(x, imatrix=False): return _iq4_nl_impl(x, 32, -1, imatrix)
def iq4_xs(x, imatrix=False): return _iq4_nl_impl(x, 256, 7, imatrix)


def dequantize_iq4_nl(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 18)
    vals = np.asarray(KVALUES_IQ4NL, dtype=F)
    out = np.empty((b.shape[0], 32), dtype=F)
    for i, blk in enumerate(b):
        d = float(blk[:2].copy().view(np.float16)[0])
        for j in range(16):
            out[i, j] = d * vals[blk[2 + j] & 0xf]
            out[i, j + 16] = d * vals[blk[2 + j] >> 4]
    return out.reshape(-1)


def dequantize_iq4_xs(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 136)
    vals = np.asarray(KVALUES_IQ4NL, dtype=F)
    out = np.empty((b.shape[0], 256), dtype=F)
    for i, blk in enumerate(b):
        d = float(blk[:2].copy().view(np.float16)[0])
        scales_h = int.from_bytes(blk[2:4], "little")
        for ib in range(8):
            ls = ((int(blk[4 + ib // 2]) >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4)
            dl = d * (ls - 32)
            for j in range(16):
                out[i, 32 * ib + j] = dl * vals[blk[8 + 16 * ib + j] & 0xf]
                out[i, 32 * ib + j + 16] = dl * vals[blk[8 + 16 * ib + j] >> 4]
    return out.reshape(-1)


# ---------------- PTQ1_0 (master only, id 143; QK_PTQ1_0 = 128) ----------------

def ptq1_0(x):
    b = _blocks(x, 128, "PTQ1_0")
    out = np.zeros((b.shape[0], 28), dtype=np.uint8)
    for i, row in enumerate(b):
        amax = float(np.max(np.abs(np.asarray(row, dtype=F)))) if row.size else 0.0
        d = np.array([F(amax)], dtype=np.float16)
        idv = F(1) / F(amax) if amax else F(0)
        xi = np.clip(np.round(np.asarray(row, dtype=F) * idv).astype(np.int32) + 1, 0, 2)
        j = 0; pos = 0
        out[i, :24] = 0
        for c in (32, 16, 8):
            while j + c <= 24:
                for m in range(c):
                    q = 0
                    for n in range(5):
                        q = q * 3 + int(xi[pos + m + n * c])
                    out[i, j + m] = (q * 256 + 242) // 243
                j += c; pos += 5 * c

        for h in range(2):
            q = 0
            for m in range(4):
                q = q * 3 + int(xi[pos + h + m * 2])
            q *= 3
            out[i, 24 + h] = (q * 256 + 242) // 243
        out[i, 26:28] = d.view(np.uint8)
    return out.reshape(-1)


def dequantize_ptq1_0(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 28)
    out = np.empty((b.shape[0], 128), dtype=F)
    pow3 = [1, 3, 9, 27, 81, 243]
    for i, blk in enumerate(b):
        d = float(blk[26:28].copy().view(np.float16)[0])
        pos = 0; j = 0
        for c in (32, 16, 8):
            while j + c <= 24:
                for n in range(5):
                    for m in range(c):
                        q = (int(blk[j + m]) * pow3[n]) & 0xFF
                        out[i, pos] = ((q * 3) >> 8) - 1
                        pos += 1
                j += c
        for n in range(4):
            for h in range(2):
                q = (int(blk[24 + h]) * pow3[n]) & 0xFF
                out[i, pos] = ((q * 3) >> 8) - 1
                pos += 1
        out[i] *= d
    return out.reshape(-1)


# ---------------- dispatch, GGUF ids, MOSTLY_* recipes ----------------

# ggml_type ids (ggml/include/ggml.h @ pin 3cf03257) and block geometry.

GGML_QNT_VERSION = 2  # GGML_QNT_VERSION: general.quantization_version written by llama-quantize



TYPE_IDS = {

    "F32": 0, "F16": 1, "Q4_0": 2, "Q4_1": 3, "Q5_0": 6, "Q5_1": 7, "Q8_0": 8,

    "Q2_K": 10, "Q3_K": 11, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "Q8_K": 15,

    "IQ2_XXS": 16, "IQ2_XS": 17, "IQ3_XXS": 18, "IQ1_S": 19, "IQ4_NL": 20,

    "IQ3_S": 21, "IQ2_S": 22, "IQ4_XS": 23, "IQ1_M": 29, "TQ1_0": 34, "TQ2_0": 35,

    "Q1_0": 41, "Q2_0": 42, "PTQ1_0": 143,

}

BLOCK_GEOMETRY = {  # name -> (block elems, block bytes)

    "Q1_0": (128, 18), "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22),

    "Q5_1": (32, 24), "Q8_0": (32, 34), "Q2_0": (64, 18), "Q2_K": (256, 84),

    "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210),

    "Q8_K": (256, 292), "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98),

    "IQ1_S": (256, 50), "IQ4_NL": (32, 18), "IQ3_S": (256, 110), "IQ2_S": (256, 82),

    "IQ4_XS": (256, 136), "IQ1_M": (256, 56), "TQ1_0": (256, 54), "TQ2_0": (256, 66),

    "PTQ1_0": (128, 28),

}



QUANTIZERS = {

    "Q1_0": q1_0, "Q4_0": q4_0, "Q4_1": q4_1, "Q5_0": q5_0, "Q5_1": q5_1,

    "Q2_K": q2_k, "Q3_K": q3_k, "Q4_K": q4_k, "Q5_K": q5_k_ref, "Q8_K": q8_k,

    "IQ2_XXS": iq2_xxs, "IQ2_XS": iq2_xs, "IQ3_XXS": iq3_xxs, "IQ1_S": iq1_s,

    "IQ4_NL": iq4_nl_ref, "IQ3_S": iq3_s, "IQ2_S": iq2_s, "IQ4_XS": iq4_xs,

    "IQ1_M": iq1_m, "TQ1_0": tq1_0, "TQ2_0": tq2_0, "PTQ1_0": ptq1_0,

}

DEQUANTIZERS = {

    "Q1_0": dequantize_q1_0, "Q4_0": dequantize_q4_0, "Q4_1": dequantize_q4_1,

    "Q5_0": dequantize_q5_0, "Q5_1": dequantize_q5_1, "Q2_K": dequantize_q2_k,

    "Q3_K": dequantize_q3_k, "Q4_K": dequantize_q4_k, "Q5_K": dequantize_q5_k,

    "Q8_K": dequantize_q8_k, "IQ2_XXS": dequantize_iq2_xxs, "IQ2_XS": dequantize_iq2_xs,

    "IQ3_XXS": dequantize_iq3_xxs, "IQ1_S": dequantize_iq1_s, "IQ4_NL": dequantize_iq4_nl,

    "IQ3_S": dequantize_iq3_s, "IQ2_S": dequantize_iq2_s, "IQ4_XS": dequantize_iq4_xs,

    "IQ1_M": dequantize_iq1_m, "TQ1_0": dequantize_tq1_0, "TQ2_0": dequantize_tq2_0,

    "PTQ1_0": dequantize_ptq1_0,

}





def quantize_values(type_name, values):

    """float32 values (length a multiple of the block) -> packed bytes of `type_name`."""

    fn = QUANTIZERS.get(type_name)

    if fn is None:

        raise ValueError(f"no quant_new quantizer for {type_name}")

    return fn(np.ascontiguousarray(values, dtype=np.float32).reshape(-1))





def dequantize_values(type_name, data):

    fn = DEQUANTIZERS.get(type_name)

    if fn is None:

        raise ValueError(f"no quant_new dequantizer for {type_name}")

    return fn(bytes(data))





# llama_ftype ids (llama.h enum, in declaration order) and the default type of each

# MOSTLY_* recipe (llama_ftype_get_default_type, src/llama-quant.cpp).

FTYPE_IDS = {

    "Q4_0": 1, "Q4_1": 2, "Q5_0": 3, "Q5_1": 4, "Q8_0": 5, "Q2_K": 6, "Q3_K_S": 7,

    "Q3_K_M": 8, "Q3_K_L": 9, "Q4_K_S": 10, "Q4_K_M": 11, "Q5_K_S": 12, "Q5_K_M": 13,

    "Q6_K": 14, "Q2_K_S": 15, "IQ2_XXS": 16, "IQ2_XS": 17, "IQ3_XXS": 18, "IQ1_S": 19,

    "IQ4_NL": 20, "IQ3_S": 21, "IQ2_S": 22, "IQ4_XS": 23, "IQ3_M": 24, "IQ2_M": 25,

    "IQ1_M": 26, "BF16": 27, "F16": 28, "TQ1_0": 29, "TQ2_0": 30, "Q1_0": 31,

    "Q2_0": 32, "MXFP4_MOE": 33, "IQ3_XS": 34, "F32": 0,

}

FTYPE_DEFAULTS = {

    "Q1_0": "Q1_0", "Q2_0": "Q2_0", "Q4_0": "Q4_0", "Q4_1": "Q4_1", "Q5_0": "Q5_0",

    "Q5_1": "Q5_1", "Q8_0": "Q8_0", "Q2_K": "Q2_K", "Q2_K_S": "Q2_K", "Q3_K_S": "Q3_K",

    "Q3_K_M": "Q3_K", "Q3_K_L": "Q3_K", "Q4_K_S": "Q4_K", "Q4_K_M": "Q4_K",

    "Q5_K_S": "Q5_K", "Q5_K_M": "Q5_K", "Q6_K": "Q6_K", "IQ2_XXS": "IQ2_XXS",

    "IQ2_XS": "IQ2_XS", "IQ2_S": "IQ2_XS", "IQ2_M": "IQ2_S", "IQ3_XXS": "IQ3_XXS",

    "IQ1_S": "IQ1_S", "IQ1_M": "IQ1_M", "IQ4_NL": "IQ4_NL", "IQ4_XS": "IQ4_XS",

    "IQ3_S": "IQ3_S", "IQ3_M": "IQ3_S", "IQ3_XS": "IQ3_S", "TQ1_0": "TQ1_0",

    "TQ2_0": "TQ2_0", "BF16": "BF16", "F16": "F16", "F32": "F32",

}

# The MOSTLY_* recipes this module implements: the IQ/TQ ones whose quantizers live

# here. Other ftypes resolve to their default type only.

MOSTLY_RECIPES = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M",

                  "IQ3_XXS", "IQ3_S", "IQ3_XS", "IQ3_M", "IQ4_NL", "IQ4_XS",

                  "TQ1_0", "TQ2_0"}





def tensor_category(name):

    """llama-quant.cpp tensor_get_category, by name pattern."""

    if name == "output.weight":
        return "OUTPUT"

    if name in ("token_embd.weight", "per_layer_token_embd.weight"):

        return "TOKEN_EMBD"

    if "attn_qkv.weight" in name:

        return "ATTN_QKV"

    if "attn_kv_b.weight" in name:

        return "ATTN_KV_B"

    if "attn_v.weight" in name:

        return "ATTN_V"

    if "attn_k.weight" in name:

        return "ATTN_K"

    if "attn_q.weight" in name:

        return "ATTN_Q"

    if "attn_output.weight" in name:

        return "ATTN_OUTPUT"

    if "ffn_up" in name:

        return "FFN_UP"

    if "ffn_gate" in name:

        return "FFN_GATE"

    if "ffn_down" in name:

        return "FFN_DOWN"

    return "OTHER"





class RecipeState:

    """The running counters llama-quant.cpp keeps while choosing types."""



    def __init__(self, n_layer=0, n_gqa=1, n_expert=0, has_imatrix=False, has_tied_embeddings=False):

        self.n_layer = n_layer

        self.n_gqa = n_gqa

        self.n_expert = n_expert

        self.has_imatrix = has_imatrix

        self.has_tied_embeddings = has_tied_embeddings

        self.i_attention_wv = 0

        self.i_ffn_down = 0

        self.i_ffn_gate = 0

        self.i_ffn_up = 0



    def layer_info(self, counter):
        """(layer, total) parsed from the name by llama-quant.cpp's layer_info:
        second element is the counter total (n_layer_all)."""
        import re
        m = re.match(r"blk\.(\d+)\.", self._name)
        total = getattr(self, "n_ffn_down", self.n_layer)
        return (int(m.group(1)), total) if m else (0, total)





def resolve_type(ftype, name, state, pure=False, ne0=None):

    """The ggml type llama-quant.cpp would pick for this tensor under MOSTLY_* `ftype`.



    Implements the IQ/TQ recipe branches of llama_tensor_get_type_impl (the

    Q*_K branches return their default type, as do non-IQ ftypes). `pure`

    skips the mixture entirely. Counters in `state` advance exactly as in C.

    """

    default = FTYPE_DEFAULTS[ftype]

    if pure or ftype not in MOSTLY_RECIPES:

        return default

    cat = tensor_category(name)

    state._name = name

    iq2 = ftype in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M")

    iq2_hi = ftype in ("IQ2_S", "IQ2_M")

    if cat == "OUTPUT" or (cat == "TOKEN_EMBD" and state.has_tied_embeddings):

        if ne0 is not None and ne0 % BLOCK_GEOMETRY[default][0] != 0:

            return "Q8_0"

        if ftype in ("IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ2_S", "IQ2_M", "IQ1_M"):

            return "Q5_K"

        return "Q6_K"

    if cat == "TOKEN_EMBD":

        if ftype in ("IQ2_XXS", "IQ2_XS", "IQ1_S", "IQ1_M"):

            return "Q2_K"

        if iq2_hi:

            return "IQ3_S"

        if ftype == "IQ3_XXS":

            return "IQ3_S"

        if ftype in ("TQ1_0", "TQ2_0"):

            return "Q4_K"

        return default

    if iq2 or ftype == "IQ1_S" or ftype == "IQ1_M":

        if cat in ("ATTN_V", "ATTN_QKV", "ATTN_KV_B"):

            if state.n_gqa >= 4 or state.n_expert >= 4:

                new = "Q4_K"

            else:

                new = "IQ3_S" if iq2_hi else "Q2_K"

            state.i_attention_wv += 1

            return new

        if state.n_expert == 8 and cat == "ATTN_K":

            return "Q4_K"

        if cat == "FFN_DOWN":
            if state.i_ffn_down < getattr(state, "n_ffn_down", 0) // 8:
                state.i_ffn_down += 1
                return "IQ3_S" if iq2_hi else "Q2_K"
            state.i_ffn_down += 1
            return default

        if cat == "ATTN_OUTPUT":

            if state.n_expert == 8:

                return "Q5_K"

            if ftype in ("IQ1_S", "IQ1_M"):

                return "IQ2_XXS"

            return "IQ3_S" if iq2_hi else default

        return default

    if cat in ("ATTN_V", "ATTN_QKV", "ATTN_KV_B"):

        if ftype == "IQ3_XXS":

            new = "Q4_K" if state.n_gqa >= 4 else ("IQ3_S" if not state.has_imatrix else "IQ3_XXS")

        elif ftype in ("IQ3_XS", "IQ3_S") and state.n_gqa >= 4:

            new = "Q4_K"

        elif ftype == "IQ3_M":

            new = "Q4_K"

        elif ftype in ("IQ4_NL", "IQ4_XS") and state.n_gqa >= 4:

            new = "Q5_K"

        else:

            new = default

        if state.n_expert == 8:

            new = "Q8_0"

        state.i_attention_wv += 1

        return new

    if cat == "ATTN_K":

        if state.n_expert == 8:

            return "Q8_0"

        if ftype == "IQ3_XS":

            return "IQ3_XXS"

        if ftype == "IQ3_XXS":

            return "IQ2_S"

        return default

    if cat == "ATTN_Q":

        if ftype == "IQ3_XS":

            return "IQ3_XXS"

        if ftype == "IQ3_XXS":

            return "IQ2_S"

        return default

    if cat == "FFN_DOWN":

        i_layer, n_layer = state.layer_info(0)

        if ftype == "IQ3_XXS" and not state.has_imatrix:

            new = "Q4_K" if i_layer < n_layer // 8 else "Q3_K"

        elif ftype == "IQ3_M" and i_layer < n_layer // 8:

            new = "Q4_K"

        elif ftype in ("IQ4_NL", "IQ4_XS") and i_layer < n_layer // 8 and not state.has_imatrix:

            new = "Q5_K"

        else:

            new = default

        state.i_ffn_down += 1

        return new

    if cat == "ATTN_OUTPUT":

        if state.n_expert == 8:

            if ftype in ("IQ3_XS", "IQ3_XXS", "IQ4_NL", "IQ4_XS", "IQ3_S", "IQ3_M"):

                return "Q5_K"

            return default

        if ftype == "IQ3_XXS":

            return "IQ3_S"

        if ftype == "IQ3_M":

            return "Q4_K"

        return default

    if cat in ("FFN_GATE", "FFN_UP"):

        i_layer, n_layer = state.layer_info(0)

        if ftype == "IQ3_XS" and n_layer // 8 <= i_layer < 7 * n_layer // 8:

            return "IQ3_XXS"

        return default

    return default
