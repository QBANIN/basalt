"""Split from quant_new.py (ggml-quants.c @ pin 3cf03257)."""
import numpy as np
from quant_helpers import *  # noqa: F401,F403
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

__all__ = [n for n in list(globals()) if not n.startswith('__')]
