"""Split from quant_new.py (ggml-quants.c @ pin 3cf03257)."""
import numpy as np
from quant_helpers import *  # noqa: F401,F403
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

__all__ = [n for n in list(globals()) if not n.startswith('__')]
