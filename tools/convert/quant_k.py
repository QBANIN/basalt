"""Split from quant_new.py (ggml-quants.c @ pin 3cf03257)."""
import numpy as np
from quant_helpers import *  # noqa: F401,F403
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

__all__ = [n for n in list(globals()) if not n.startswith('__')]
