"""K-quants — transcribed from ggml/src/ggml-quants.c @ llama.cpp pin 3cf03257."""

from __future__ import annotations

import numpy as np
from .common import _blocks, _f16le, _get_scale_min_k4, _ni


def _make_qkx2_quants(n, nmax, xv, weights, rmin, rdelta, nstep, use_mad):
    """make_qkx2_quants(): weighted min/scale search. Returns (scale, the_min, L)."""
    xv = [float(v) for v in xv]
    weights = [float(w) for w in weights]
    mn, mx = xv[0], xv[0]
    sum_w, sum_x = weights[0], weights[0] * xv[0]
    for i in range(1, n):
        mn = min(mn, xv[i]); mx = max(mx, xv[i])
        sum_w += weights[i]; sum_x += weights[i] * xv[i]
    if mn > 0:
        mn = 0.0
    if mx == mn:
        return 0.0, -mn, [0] * n
    iscale = nmax / (mx - mn)
    scale = 1.0 / iscale
    L = [0] * n
    best_error = 0.0
    for i in range(n):
        L[i] = max(0, min(nmax, int(round(iscale * (xv[i] - mn))) if False else _ni(iscale * (xv[i] - mn))))
        diff = scale * L[i] + mn - xv[i]
        best_error += weights[i] * (abs(diff) if use_mad else diff * diff)
    if nstep < 1:
        return scale, -mn, L
    for is_ in range(nstep + 1):
        iscale = (rmin + rdelta * is_ + nmax) / (mx - mn)
        Laux = [0] * n
        sum_l = sum_l2 = sum_xl = 0.0
        for i in range(n):
            Laux[i] = max(0, min(nmax, _ni(iscale * (xv[i] - mn))))
            w = weights[i]
            sum_l += w * Laux[i]; sum_l2 += w * Laux[i] * Laux[i]; sum_xl += w * Laux[i] * xv[i]
        D = sum_w * sum_l2 - sum_l * sum_l
        if D > 0:
            this_scale = (sum_w * sum_xl - sum_x * sum_l) / D
            this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D
            if this_min > 0:
                this_min = 0.0
                this_scale = sum_xl / sum_l2
            cur_error = 0.0
            for i in range(n):
                diff = this_scale * Laux[i] + this_min - xv[i]
                cur_error += weights[i] * (abs(diff) if use_mad else diff * diff)
            if cur_error < best_error:
                L = list(Laux); best_error = cur_error; scale = this_scale; mn = this_min
    return scale, -mn, L



def _make_q3_quants(n, nmax, xv, do_rmse=True):
    """make_q3_quants(): signed 3-bit search with rmse refinement. Returns scale."""
    xv = [float(v) for v in xv]
    amax = 0.0; mx = 0.0
    for v in xv:
        if abs(v) > amax:
            amax = abs(v); mx = v
    if amax < 1e-15:
        return 0.0
    iscale = -nmax / mx
    if not do_rmse:
        return 1.0 / iscale
    L = [0] * n
    sumlx = suml2 = 0.0
    for i in range(n):
        l = max(-nmax, min(nmax - 1, _ni(iscale * xv[i])))
        L[i] = l
        w = xv[i] * xv[i]
        sumlx += w * xv[i] * l; suml2 += w * l * l
    for _ in range(5):
        changed = 0
        for i in range(n):
            w = xv[i] * xv[i]
            slx = sumlx - w * xv[i] * L[i]
            if slx > 0:
                sl2 = suml2 - w * L[i] * L[i]
                if sl2 > 0:
                    new_l = max(-nmax, min(nmax - 1, _ni(xv[i] * sl2 / slx)))
                    if new_l != L[i]:
                        slx += w * xv[i] * new_l; sl2 += w * new_l * new_l
                        if sl2 > 0 and slx * slx * suml2 > sumlx * sumlx * sl2:
                            L[i] = new_l; sumlx = slx; suml2 = sl2; changed += 1
        if not changed:
            break
    return sumlx / suml2 if suml2 > 0 else 0.0


def q2_k(x: np.ndarray) -> bytes:
    """Q2_K: blocks of 256, 16 groups of 16 via make_qkx2_quants (weights |x|, MAD)."""
    arr = np.asarray(x, dtype=np.float32)
    nb = arr.size // 256
    out = np.zeros((nb, 84), dtype=np.uint8)
    for i in range(nb):
        blk = arr[i * 256:(i + 1) * 256]
        scales = np.zeros(16); mins = np.zeros(16)
        L = [0] * 256
        max_scale = 0.0; max_min = 0.0
        for j in range(16):
            grp = blk[16 * j:16 * j + 16]
            s, mn, Lg = _make_qkx2_quants(16, 3, grp, np.abs(grp), -0.5, 0.1, 15, True)
            scales[j] = s; mins[j] = mn; L[16 * j:16 * j + 16] = Lg
            max_scale = max(max_scale, s); max_min = max(max_min, mn)
        if max_scale > 0:
            iscale = 15.0 / max_scale
            for j in range(16):
                out[i, j] = _ni(iscale * scales[j]) & 0xFF
            out[i, 16:18] = np.asarray(_f16le(max_scale / 15.0))
        if max_min > 0:
            iscale = 15.0 / max_min
            for j in range(16):
                out[i, j] |= (_ni(iscale * mins[j]) << 4) & 0xFF
            out[i, 18:20] = np.asarray(_f16le(max_min / 15.0))
        d = np.float32(np.float16(max_scale / 15.0)) if max_scale > 0 else np.float32(0.0)
        dmin = np.float32(np.float16(max_min / 15.0)) if max_min > 0 else np.float32(0.0)
        for j in range(16):
            byte = int(out[i, j])
            de = d * (byte & 0xF)
            if not de:
                continue
            dm = dmin * (byte >> 4)
            for ii in range(16):
                L[16 * j + ii] = max(0, min(3, _ni((float(blk[16 * j + ii]) + dm) / de)))
        qs = out[i, 20:]
        for chunk in range(0, 256, 128):
            for l in range(32):
                qs[chunk // 4 + l] = L[chunk + l] | (L[chunk + l + 32] << 2) | (L[chunk + l + 64] << 4) | (L[chunk + l + 96] << 6)
    return out.tobytes()


def q3_k(x: np.ndarray) -> bytes:
    """Q3_K: blocks of 256, 16 groups of 16 via make_q3_quants (rmse), 6-bit scales."""
    arr = np.asarray(x, dtype=np.float32)
    nb = arr.size // 256
    out = np.zeros((nb, 110), dtype=np.uint8)
    for i in range(nb):
        blk = arr[i * 256:(i + 1) * 256]
        scales = np.zeros(16)
        L = [0] * 256
        amax = 0.0; max_scale = 0.0
        for j in range(16):
            s = _make_q3_quants(16, 4, blk[16 * j:16 * j + 16])
            scales[j] = s
            if abs(s) > amax:
                amax = abs(s); max_scale = s
        if max_scale:
            iscale = -32.0 / max_scale
            for j in range(16):
                l = max(-32, min(31, _ni(iscale * scales[j]))) + 32
                if j < 8:
                    out[i, 96 + j] = l & 0xF
                else:
                    out[i, 96 + j - 8] |= ((l & 0xF) << 4)
                out[i, 104 + j % 4] |= ((l >> 4) << (2 * (j // 4)))
            out[i, 108:110] = np.asarray(_f16le(1.0 / iscale))
        for j in range(16):
            sc = (int(out[i, 96 + j]) & 0xF) if j < 8 else (int(out[i, 96 + j - 8]) >> 4)
            sc |= (((int(out[i, 104 + j % 4]) >> (2 * (j // 4))) & 3) << 4)
            sc -= 32
            d = np.float32(np.float16(1.0 / (-32.0 / max_scale))) * sc if max_scale else np.float32(0.0)
            if not d:
                continue
            for ii in range(16):
                L[16 * j + ii] = max(-4, min(3, _ni(float(blk[16 * j + ii]) / d))) + 4
        hmask = np.zeros(32, dtype=np.uint8)
        m = 0; hm = 1
        for j in range(256):
            if L[j] > 3:
                hmask[m] |= hm
                L[j] -= 4
            m += 1
            if m == 32:
                m = 0; hm <<= 1
        out[i, 0:32] = hmask
        qs = out[i, 32:96]
        for chunk in range(0, 256, 128):
            for l in range(32):
                qs[chunk // 4 + l] = L[chunk + l] | (L[chunk + l + 32] << 2) | (L[chunk + l + 64] << 4) | (L[chunk + l + 96] << 6)
    return out.tobytes()


def q4_k(x: np.ndarray) -> bytes:
    """Q4_K: blocks of 256, 8 groups of 32 via make_qkx2_quants (weights av_x+|x|)."""
    arr = np.asarray(x, dtype=np.float32)
    nb = arr.size // 256
    out = np.zeros((nb, 144), dtype=np.uint8)
    for i in range(nb):
        blk = arr[i * 256:(i + 1) * 256]
        scales = np.zeros(8); mins = np.zeros(8)
        L = [0] * 256
        max_scale = 0.0; max_min = 0.0
        for j in range(8):
            grp = blk[32 * j:32 * j + 32]
            av_x = np.sqrt(np.float32(np.sum(grp.astype(np.float32) ** 2, dtype=np.float32) / np.float32(32.0)))
            s, mn, Lg = _make_qkx2_quants(32, 15, grp, av_x + np.abs(grp), -1.0, 0.1, 20, False)
            scales[j] = s; mins[j] = mn; L[32 * j:32 * j + 32] = Lg
            max_scale = max(max_scale, s); max_min = max(max_min, mn)
        inv_scale = 63.0 / max_scale if max_scale > 0 else 0.0
        inv_min = 63.0 / max_min if max_min > 0 else 0.0
        sc_bytes = np.zeros(12, dtype=np.uint8)
        for j in range(8):
            ls = min(63, _ni(inv_scale * scales[j]))
            lm = min(63, _ni(inv_min * mins[j]))
            if j < 4:
                sc_bytes[j] = ls; sc_bytes[j + 4] = lm
            else:
                sc_bytes[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4)
                sc_bytes[j - 4] |= ((ls >> 4) << 6)
                sc_bytes[j] |= ((lm >> 4) << 6)
        out[i, 4:16] = sc_bytes
        out[i, 0:2] = np.asarray(_f16le(max_scale / 63.0))
        out[i, 2:4] = np.asarray(_f16le(max_min / 63.0))
        d = np.float32(np.float16(max_scale / 63.0)); dmin = np.float32(np.float16(max_min / 63.0))
        for j in range(8):
            sc, mm = _get_scale_min_k4(j, sc_bytes)
            de = d * sc
            if not de:
                continue
            dm = dmin * mm
            for ii in range(32):
                L[32 * j + ii] = max(0, min(15, _ni((float(blk[32 * j + ii]) + dm) / de)))
        q = out[i, 16:]
        for chunk in range(0, 256, 64):
            for l in range(32):
                q[l] = L[chunk + l] | (L[chunk + l + 32] << 4)
            q = q[32:]
    return out.tobytes()


def q8_k(x: np.ndarray) -> bytes:
    """Q8_K: blocks of 256, float d = -max/127 (fp32), int8 codes, int16 group sums."""
    arr = np.asarray(x, dtype=np.float32)
    nb = arr.size // 256
    out = np.zeros((nb, 292), dtype=np.uint8)
    for i in range(nb):
        blk = arr[i * 256:(i + 1) * 256]
        amax = 0.0; mx = 0.0
        for v in blk:
            if abs(float(v)) > amax:
                amax = abs(float(v)); mx = float(v)
        if not amax:
            continue
        iscale = -127.0 / mx
        qs = np.array([min(127, _ni(iscale * float(v))) for v in blk], dtype=np.int8)
        out[i, 4:260] = qs.view(np.uint8)
        bsums = np.array([qs[16 * j:16 * j + 16].sum(dtype=np.int32) for j in range(16)], dtype=np.int16)
        out[i, 260:292] = bsums.view(np.uint8).reshape(-1)
        out[i, 0:4] = np.array([np.float32(1.0 / iscale)], dtype=np.float32).view(np.uint8)
    return out.tobytes()

def dequant_q8_k(data: bytes) -> np.ndarray:
    b = _blocks(data, 292)
    d = b[:, :4].view(np.float32)[:, 0]
    return (b[:, 4:260].view(np.int8).astype(np.float32) * d[:, None]).reshape(-1)


def dequant_q2_k(data: bytes) -> np.ndarray:
    b = _blocks(data, 84)
    scales = b[:, :16]
    qs = b[:, 16:80]
    d = b[:, 80:82].view(np.float16)[:, 0].astype(np.float32)
    dmin = b[:, 82:84].view(np.float16)[:, 0].astype(np.float32)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for n0 in (0, 128):
        qs0 = n0 // 4; sb = n0 // 16
        shift = 0
        for j in range(4):
            sc = scales[:, sb + 2 * j]
            dl = d * (sc & 0xF).astype(np.float32)
            ml = dmin * (sc >> 4).astype(np.float32)
            codes = ((qs[:, qs0:qs0 + 16] >> shift) & 3).astype(np.float32)
            out[:, n0 + 32 * j:n0 + 32 * j + 16] = dl[:, None] * codes - ml[:, None]
            sc = scales[:, sb + 2 * j + 1]
            dl = d * (sc & 0xF).astype(np.float32)
            ml = dmin * (sc >> 4).astype(np.float32)
            codes = ((qs[:, qs0 + 16:qs0 + 32] >> shift) & 3).astype(np.float32)
            out[:, n0 + 32 * j + 16:n0 + 32 * j + 32] = dl[:, None] * codes - ml[:, None]
            shift += 2
    return out.reshape(-1)


def dequant_q3_k(data: bytes) -> np.ndarray:
    b = _blocks(data, 110)
    d_all = b[:, 108:110].view(np.float16)[:, 0].astype(np.float32)
    tmp = np.zeros((b.shape[0], 3), dtype=np.uint32)
    for i in range(3):
        tmp[:, i] = b[:, 96 + 4 * i:96 + 4 * i + 4].view(np.uint32)[:, 0]
    aux = np.zeros((b.shape[0], 4), dtype=np.uint32)
    aux[:, 0] = tmp[:, 0]; aux[:, 1] = tmp[:, 1]; aux[:, 2] = tmp[:, 2]
    t = aux[:, 2].copy()
    kmask1 = np.uint32(0x03030303); kmask2 = np.uint32(0x0F0F0F0F)
    aux[:, 2] = ((aux[:, 0] >> np.uint32(4)) & kmask2) | (((t >> np.uint32(4)) & kmask1) << np.uint32(4))
    aux[:, 3] = ((aux[:, 1] >> np.uint32(4)) & kmask2) | (((t >> np.uint32(6)) & kmask1) << np.uint32(4))
    aux[:, 0] = (aux[:, 0] & kmask2) | (((t >> np.uint32(0)) & kmask1) << np.uint32(4))
    aux[:, 1] = (aux[:, 1] & kmask2) | (((t >> np.uint32(2)) & kmask1) << np.uint32(4))
    scales = aux.view(np.int8).reshape(-1, 16)
    hm = b[:, 0:32]
    qs = b[:, 32:96]
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for n0 in (0, 128):
        qs0 = n0 // 4; sb = n0 // 16
        shift = 0
        for j in range(4):
            m = 1 << (j + n0 // 32)
            dl = d_all * (scales[:, sb + 2 * j].astype(np.float32) - np.float32(32.0))
            codes = ((qs[:, qs0:qs0 + 16] >> shift) & 3).astype(np.float32)
            neg = np.where((hm[:, 0:16] & m).astype(bool), np.float32(0.0), np.float32(-4.0))
            out[:, n0 + 32 * j:n0 + 32 * j + 16] = dl[:, None] * (codes + neg)
            dl = d_all * (scales[:, sb + 2 * j + 1].astype(np.float32) - np.float32(32.0))
            codes = ((qs[:, qs0 + 16:qs0 + 32] >> shift) & 3).astype(np.float32)
            neg = np.where((hm[:, 16:32] & m).astype(bool), np.float32(0.0), np.float32(-4.0))
            out[:, n0 + 32 * j + 16:n0 + 32 * j + 32] = dl[:, None] * (codes + neg)
            shift += 2
    return out.reshape(-1)


def _scale_min_k4_vec(j, scales):
    if j < 4:
        return scales[:, j] & 63, scales[:, j + 4] & 63
    return ((scales[:, j + 4] & 0xF) | ((scales[:, j - 4] >> 6) << 4),
            (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4))


def dequant_q4_k(data: bytes) -> np.ndarray:
    b = _blocks(data, 144)
    d = b[:, 0:2].view(np.float16)[:, 0].astype(np.float32)
    dmin = b[:, 2:4].view(np.float16)[:, 0].astype(np.float32)
    scales = b[:, 4:16]
    qs = b[:, 16:]
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for j in range(4):
        sc, mm = _scale_min_k4_vec(2 * j, scales)
        d1 = d * sc.astype(np.float32); m1 = dmin * mm.astype(np.float32)
        sc, mm = _scale_min_k4_vec(2 * j + 1, scales)
        d2 = d * sc.astype(np.float32); m2 = dmin * mm.astype(np.float32)
        out[:, 64 * j:64 * j + 32] = (qs[:, 32 * j:32 * j + 32] & 0xF).astype(np.float32) * d1[:, None] - m1[:, None]
        out[:, 64 * j + 32:64 * j + 64] = (qs[:, 32 * j:32 * j + 32] >> 4).astype(np.float32) * d2[:, None] - m2[:, None]
    return out.reshape(-1)


def dequant_q5_k(data: bytes) -> np.ndarray:
    b = _blocks(data, 176)
    d = b[:, 0:2].view(np.float16)[:, 0].astype(np.float32)
    dmin = b[:, 2:4].view(np.float16)[:, 0].astype(np.float32)
    scales = b[:, 4:16]
    qh = b[:, 16:48]
    qs = b[:, 48:]
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    u1 = 1; u2 = 2
    for j in range(4):
        sc, mm = _scale_min_k4_vec(2 * j, scales)
        d1 = d * sc.astype(np.float32); m1 = dmin * mm.astype(np.float32)
        sc, mm = _scale_min_k4_vec(2 * j + 1, scales)
        d2 = d * sc.astype(np.float32); m2 = dmin * mm.astype(np.float32)
        out[:, 64 * j:64 * j + 32] = ((qs[:, 32 * j:32 * j + 32] & 0xF)
                                      + ((qh & u1).astype(bool) * 16)).astype(np.float32) * d1[:, None] - m1[:, None]
        out[:, 64 * j + 32:64 * j + 64] = ((qs[:, 32 * j:32 * j + 32] >> 4)
                                           + ((qh & u2).astype(bool) * 16)).astype(np.float32) * d2[:, None] - m2[:, None]
        u1 <<= 2; u2 <<= 2
    return out.reshape(-1)
