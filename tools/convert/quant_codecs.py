"""The numeric codecs: Q2_0, Q8_0, IQ4_NL, Q5_K and Q6_K quantizers and the FP8 E4M3 table."""
from __future__ import annotations

import sys

import numpy as np


_Q2_0_FACTORS = np.linspace(0.5, 1.0, 17, dtype=np.float32)


def q2_0(x: np.ndarray) -> np.ndarray:
    """Float32 values in blocks of 64 -> Q2_0 blocks (fp16 d, 16 bytes of 2-bit codes, code = q + 1, four per byte).
        The block scale minimizes squared error over {-1, 0, 1, 2} x d (the ggml reference uses d = max|w| and never the +2 level)."""
    x = np.asarray(x, dtype=np.float32).reshape(-1, 64)
    nb = x.shape[0]
    if nb == 0:
        return np.empty(0, dtype=np.uint8)
    out = np.empty((nb, 18), dtype=np.uint8)
    step = min(nb, 2048)
    buf = np.empty((step, 64), dtype=np.float32)
    d_buf = np.empty((step, 1), dtype=np.float32)
    err_buf = np.empty((step, 1), dtype=np.float32)
    zero, one, lo, hi = np.float32(0.0), np.float32(1.0), np.float32(-1.0), np.float32(2.0)
    for i in range(0, nb, step):
        j = min(i + step, nb)
        n = j - i
        xc, bc, dc, ec = x[i:j], buf[:n], d_buf[:n], err_buf[:n]
        np.abs(xc, out=bc)
        amax = bc.max(axis=1, keepdims=True)
        best_err = np.full((n, 1), np.inf, dtype=np.float32)
        best_d = np.zeros_like(amax)
        for f in _Q2_0_FACTORS:                                  # scale search range: amax/2 .. amax
            np.multiply(amax, f, out=dc)
            inv = np.where(dc > zero, one / np.where(dc > zero, dc, one), zero)
            np.multiply(xc, inv, out=bc)
            np.rint(bc, out=bc)
            np.clip(bc, lo, hi, out=bc)
            np.multiply(bc, dc, out=bc)
            np.subtract(bc, xc, out=bc)
            np.square(bc, out=bc)
            bc.sum(axis=1, keepdims=True, out=ec)
            better = ec < best_err
            np.copyto(best_err, ec, where=better)
            np.copyto(best_d, dc, where=better)
        d16 = best_d.astype(np.float16)
        dc[:] = d16.astype(np.float32)                           # quantize against the stored (fp16) scale
        inv = np.where(dc > zero, one / np.where(dc > zero, dc, one), zero)
        np.multiply(xc, inv, out=bc)
        np.rint(bc, out=bc)
        np.clip(bc, lo, hi, out=bc)
        np.add(bc, one, out=bc)
        c = bc.astype(np.uint8).reshape(n, 16, 4)
        out[i:j, :2] = d16.view(np.uint8).reshape(n, 2)
        out[i:j, 2:] = c[:, :, 0] | (c[:, :, 1] << np.uint8(2)) | (c[:, :, 2] << np.uint8(4)) | (c[:, :, 3] << np.uint8(6))
    return out.reshape(-1)


def q8_0(x: np.ndarray) -> bytes:
    """ggml's reference rounding over rows of a float32 array: blocks of 32, fp16 d = amax / 127."""
    b = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    nb = b.shape[0]
    if nb == 0:
        return b""
    out = np.empty((nb, 34), dtype=np.uint8)
    out_d16 = out[:, :2].view(np.float16)[:, 0]
    out_i8 = out[:, 2:].view(np.int8)
    step = min(nb, 1024)
    v = np.empty((step, 32), dtype=np.float32)
    a = np.empty((step, 32), dtype=np.float32)
    d_b = np.empty(step, dtype=np.float32)
    inv_b = np.empty(step, dtype=np.float32)
    v_u = v.view(np.uint32)
    a_u = a.view(np.uint32)
    d_u = d_b.view(np.uint32)
    zero, one, c127 = np.float32(0.0), np.float32(1.0), np.float32(127.0)
    sign_mask = np.uint32(0x80000000)
    half_bits = np.uint32(0x3F000000)
    for i in range(0, nb, step):
        j = min(i + step, nb)
        n = j - i
        bc = b[i:j]
        vc, ac = v[:n], a[:n]
        vuc, auc = v_u[:n], a_u[:n]
        d, du, inv = d_b[:n], d_u[:n], inv_b[:n]
        # IEEE-754 non-negative float32 bit patterns share uint32 order, including inf and NaN
        np.abs(bc, out=ac)
        auc.max(axis=1, out=du)
        d /= c127
        nz = d > zero
        if nz.all():
            np.divide(one, d, out=inv)
        else:
            inv.fill(0.0)
            np.divide(one, d, out=inv, where=nz)
        np.multiply(bc, inv[:, None], out=vc)
        # round half away from zero via trunc(v + copysign(0.5, v)) directly into int8
        np.bitwise_and(vuc, sign_mask, out=auc)
        np.bitwise_or(auc, half_bits, out=auc)
        vc += ac
        np.copyto(out_d16[i:j], d, casting="unsafe")
        np.copyto(out_i8[i:j], vc, casting="unsafe")
    return out.tobytes()


def _bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    if sys.byteorder == "little" and isinstance(u16, np.ndarray) and u16.size >= 131072 and u16.dtype == np.uint16:
        out = np.zeros(u16.shape, dtype=np.uint32)
        out.view(np.uint16)[..., 1::2] = u16
        return out.view(np.float32)
    out = u16.astype(np.uint32)
    out <<= np.uint32(16)
    return out.view(np.float32)



def _build_fp8_e4m3_table() -> np.ndarray:
    """All 256 E4M3 (finite-only, bias 7) codes as float32; the two NaN codes are NaN."""
    b = np.arange(256)
    sign = np.where(b >> 7, -1.0, 1.0)
    e, m = (b >> 3) & 15, b & 7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e.astype(np.float64) - 7))
    v = np.where((e == 15) & (m == 7), np.nan, v)
    return (sign * v).astype(np.float32)


_FP8_E4M3_TABLE = _build_fp8_e4m3_table()


def fp8_e4m3_table() -> np.ndarray:
    """All 256 E4M3 (finite-only, bias 7) codes as float32; the two NaN codes are NaN."""
    return _FP8_E4M3_TABLE.copy()


# The IQ4_NL codebook: ggml's 16 fp4 values, one signed fp16 scale per 32 values (see iq4_nl).
IQ4_NL_TABLE = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
_IQ4_NL_MID = (IQ4_NL_TABLE[:-1] + IQ4_NL_TABLE[1:]) * np.float32(0.5)
# Every midpoint is an exact half-integer, so floor(2 * v) partitions the codebook exactly.
# Rotated so negative floor values index directly from the end of the table.
_IQ4_NL_HALF_BOUND = 270
_IQ4_NL_HALF_LUT = np.roll(
    np.searchsorted(
        _IQ4_NL_MID,
        np.arange(-_IQ4_NL_HALF_BOUND, _IQ4_NL_HALF_BOUND + 1, dtype=np.float32) * np.float32(0.5),
        side="right",
    ).astype(np.uint8),
    -_IQ4_NL_HALF_BOUND,
)
_IQ4_NL_HALF_VALS = IQ4_NL_TABLE[_IQ4_NL_HALF_LUT]
# the inverse-scale lanes iq4_nl tries: lane 0 maps the block's largest-magnitude value to +127 (clipped to +113 when
# it is positive), lanes 1..15 map it to -134..-120, past and onto the -127 end of the codebook
_IQ4_NL_LANES = np.concatenate([[127.0], np.arange(-134, -119)]).astype(np.float32)
def iq4_nl(x: np.ndarray, chunk: int = 1024) -> bytes:
    """float32 values (a multiple of 32) -> IQ4_NL blocks of 18 bytes (ggml block_iq4_nl: fp16 d, then 16 bytes of
    nibbles low-first). Per block of 32: each of 16 inverse scales (_IQ4_NL_LANES over the signed largest-magnitude
    value) picks the nearest codebook entries, a least-squares fit weighted by x^2 gives each its scale, the lane of
    least weighted error wins, and the codes are picked again against its scale. The scale is signed, so the -127 end
    of the codebook serves a block whose largest value is positive. Adapted from ggml's quantize_iq4_nl without
    importance weights (quantize_row_iq4_nl_impl, ntry 7; ggml-quants.c, MIT, Copyright (c) 2023-2026 The ggml
    authors). Bounded to `chunk` blocks at a time, streaming each of the 32 block positions in order."""
    b = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    nb = b.shape[0]
    if nb == 0:
        return b""
    out = np.empty((nb, 18), np.uint8)
    step = min(chunk, nb)
    rows = np.arange(step)
    idt_buf = np.empty((16, step), np.float32)
    v_buf = np.empty((16, step), np.float32)
    wq_buf = np.empty((16, step), np.float32)
    tmp_buf = np.empty((16, step), np.float32)
    idx_buf = np.empty((16, step), np.intp)
    sqx_buf = np.empty((16, step), np.float32)
    sq2_buf = np.empty((16, step), np.float32)
    blk_t_buf = np.empty((32, step), np.float32)
    blk2_t_buf = np.empty((32, step), np.float32)
    cv_buf = np.empty((step, 32), np.float32)
    cidx_buf = np.empty((step, 32), np.intp)
    c0, c1, c2 = np.float32(0.0), np.float32(1.0), np.float32(2.0)
    c_eps = np.float32(1e-15)
    c_hi, c_lo = np.float32(_IQ4_NL_HALF_BOUND), np.float32(-_IQ4_NL_HALF_BOUND)
    c101, cm116 = np.float32(101.0), np.float32(-116.0)
    u4 = np.uint8(4)
    q0_val = IQ4_NL_TABLE[0]
    lanes1 = _IQ4_NL_LANES[1:, None]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for i in range(0, nb, step):
            blk = b[i:i + step]
            n = blk.shape[0]
            if n == step:
                idt, v, wq, tmp, idx = idt_buf, v_buf, wq_buf, tmp_buf, idx_buf
                sqx, sq2, blk_t, blk2_t = sqx_buf, sq2_buf, blk_t_buf, blk2_t_buf
            else:
                idt = idt_buf.reshape(-1)[:16 * n].reshape(16, n)
                v = v_buf.reshape(-1)[:16 * n].reshape(16, n)
                wq = wq_buf.reshape(-1)[:16 * n].reshape(16, n)
                tmp = tmp_buf.reshape(-1)[:16 * n].reshape(16, n)
                idx = idx_buf.reshape(-1)[:16 * n].reshape(16, n)
                sqx = sqx_buf.reshape(-1)[:16 * n].reshape(16, n)
                sq2 = sq2_buf.reshape(-1)[:16 * n].reshape(16, n)
                blk_t = blk_t_buf.reshape(-1)[:32 * n].reshape(32, n)
                blk2_t = blk2_t_buf.reshape(-1)[:32 * n].reshape(32, n)
            blk_t[:] = blk.T
            np.abs(blk, out=cv_buf[:n])
            mx = blk[rows[:n], cv_buf[:n].argmax(axis=1)]                 # the first value of the largest magnitude
            all_finite = bool(np.isfinite(mx).all())
            live = np.abs(mx) >= c_eps
            safe = np.where(live, mx, c1)
            idt[0] = c1 / (-safe / q0_val)
            idt[1:] = lanes1 / safe[None, :]
            np.multiply(idt, c2, out=idt)                                 # scaling by 2 is exact for normal floats
            np.multiply(blk_t, blk_t, out=blk2_t)
            # summed in order over the 32 values, as ggml does, so the lane comparisons round the same way
            for j in range(32):
                bj = blk_t[j]
                np.multiply(idt, bj, out=v)
                if not all_finite:
                    # fmin before fmax maps NaN to the upper bound (code 15), matching searchsorted(..., side="right")
                    np.fmin(v, c_hi, out=v)
                    np.fmax(v, c_lo, out=v)
                np.floor(v, out=v)
                np.copyto(idx, v, casting="unsafe")
                q = _IQ4_NL_HALF_VALS[idx]
                np.multiply(blk2_t[j], q, out=wq)
                if j == 0:
                    np.multiply(wq, bj, out=sqx)
                    np.multiply(wq, q, out=sq2)
                else:
                    np.multiply(wq, bj, out=tmp)
                    sqx += tmp
                    np.multiply(wq, q, out=tmp)
                    sq2 += tmp
            sq2_0, sqx_0 = sq2[0], sqx[0]
            d = np.where(sq2_0 > c0, sqx_0 / sq2_0, c0)
            best = d * sqx_0
            for t in range(1, 16):
                sq2_t, sqx_t = sq2[t], sqx[t]
                take = (sq2_t > c0) & (sqx_t * sqx_t > best * sq2_t)
                dt = np.where(take, sqx_t / sq2_t, d)
                best = np.where(take, dt * sqx_t, best)
                d = dt
            d = np.where(live, d, c0)
            inv = np.where(d != c0, c1 / d, c0)
            cv, cidx = cv_buf[:n], cidx_buf[:n]
            np.multiply(inv[:, None], blk, out=cv)
            # clamp before doubling so huge or NaN scales never overflow and NaN maps to code 15
            np.fmin(cv, c101, out=cv)
            np.fmax(cv, cm116, out=cv)
            np.multiply(cv, c2, out=cv)
            np.floor(cv, out=cv)
            np.copyto(cidx, cv, casting="unsafe")
            codes = _IQ4_NL_HALF_LUT[cidx]
            out[i:i + n, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
            out[i:i + n, 2:] = codes[:, :16] | (codes[:, 16:] << u4)
    return out.tobytes()


Q5K_BLOCK, Q5K_BYTES = 256, 176


def q5_k(x: np.ndarray, chunk: int = 128) -> bytes:
    """Q5_K blocks of 256 over a float32 array (length a multiple of 256), rounded as ggml's `quantize_row_q5_K_ref`: per
    32-value group the scale and min of least weighted squared error over 16 grids (each from the best min so far), 6-bit group scales and mins
    against two fp16 super-scales, values re-rounded against them as stored. A group whose stored scale is 0 gets codes 0
    (ggml leaves its search's codes there; they decode to the same values).

    Groups are columns of (32, groups) arrays, so a sum over axis 0 adds in ggml's order."""
    nb = x.size // Q5K_BLOCK
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(nb, Q5K_BLOCK)
    out = np.empty((nb, Q5K_BYTES), np.uint8)
    f = np.float32
    top = f(31)
    for i in range(0, nb, chunk):
        xc = x[i:i + chunk]
        n = xc.shape[0]
        g = np.ascontiguousarray(xc.reshape(n * 8, 32).T)
        w = np.sqrt((g * g).sum(axis=0) / f(32)) + np.abs(g)
        lo, hi = np.minimum(g.min(axis=0), f(0)), g.max(axis=0)
        live = hi != lo
        span = np.where(live, hi - lo, f(1))
        sum_w, sum_x = w.sum(axis=0), (w * g).sum(axis=0)
        codes, wl, t = np.empty_like(g), np.empty_like(g), np.empty_like(g)

        def grid(iscale, low):
            np.subtract(g, low, out=codes)
            np.multiply(codes, iscale, out=codes)
            np.rint(codes, out=codes)
            np.clip(codes, f(0), top, out=codes)

        def error(scale, low):
            np.multiply(codes, scale, out=t)
            np.add(t, low, out=t)
            np.subtract(t, g, out=t)
            np.multiply(t, t, out=t)
            np.multiply(t, w, out=t)
            return t.sum(axis=0)

        inv = top / span
        scale, low = f(1) / inv, lo.copy()
        grid(inv, low)
        best = error(scale, low)
        for step in range(16):
            grid((f(-0.5) + f(0.1) * f(step) + top) / np.where(live, hi - low, f(1)), low)
            np.multiply(w, codes, out=wl)
            sum_l = wl.sum(axis=0)
            sum_l2 = np.multiply(wl, codes, out=t).sum(axis=0)
            sum_xl = np.multiply(wl, g, out=t).sum(axis=0)
            det = sum_w * sum_l2 - sum_l * sum_l
            ok = live & (det > 0)
            det = np.where(ok, det, f(1))
            s = (sum_w * sum_xl - sum_x * sum_l) / det
            m = (sum_l2 * sum_x - sum_l * sum_xl) / det
            over = ok & (m > 0)
            s = np.where(over, sum_xl / np.where(over, sum_l2, f(1)), s)
            m = np.where(over, f(0), m)
            err = error(s, m)
            take = ok & (err < best)
            best, scale, low = np.where(take, err, best), np.where(take, s, scale), np.where(take, m, low)
        scale = np.where(live, scale, f(0)).reshape(n, 8)
        mins = (-low).reshape(n, 8)
        stored, eff = [], []
        for v in (scale, mins):
            vmax = np.maximum(v.max(axis=1, keepdims=True), f(0))
            v_inv = np.where(vmax > 0, f(63) / np.where(vmax > 0, vmax, f(1)), f(0))
            q = np.clip(np.rint(v_inv * v), f(0), f(63))
            d16 = (vmax / f(63)).astype(np.float16)
            stored.append((d16, q.astype(np.uint8)))
            eff.append((d16.astype(np.float32) * q)[..., None])
        d, dm = eff
        xg = xc.reshape(n, 8, 32)
        q = np.where(d != 0, np.clip(np.rint((xg + dm) / np.where(d != 0, d, f(1))), f(0), top), f(0)).astype(np.uint8)
        (d16, ls), (m16, lm) = stored
        o = out[i:i + n]
        o[:, 0:2], o[:, 2:4] = d16.view(np.uint8), m16.view(np.uint8)
        o[:, 4:8] = ls[:, :4] | ((ls[:, 4:] >> 4) << 6)
        o[:, 8:12] = lm[:, :4] | ((lm[:, 4:] >> 4) << 6)
        o[:, 12:16] = (ls[:, 4:] & 15) | ((lm[:, 4:] & 15) << 4)
        o[:, 16:48] = np.bitwise_or.reduce((q >> 4) << np.arange(8, dtype=np.uint8)[None, :, None], axis=1)
        o[:, 48:176] = ((q[:, 0::2] & 15) | ((q[:, 1::2] & 15) << 4)).reshape(n, 128)
    return out.tobytes()


Q6K_BLOCK, Q6K_BYTES = 256, 210


def q6_k(x: np.ndarray, chunk: int = 512) -> bytes:
    """Q6_K blocks of 256 over a float32 array (length a multiple of 256): per 16-value group the least-squares
    scale from the signed-max starting grid, 8-bit group scales against one fp16 super-scale, values re-rounded
    against the scales as stored. The layout is ggml block_q6_K.

    Each chunk transposes its (n, 16, 16) groups to (16, n, 16) so the 16 explicit elementwise float64 steps run over
    contiguous slices while keeping the exact left-to-right accumulation order."""
    nb = x.size // Q6K_BLOCK
    if nb == 0:
        return b""
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(nb, 16, 16)
    out = np.empty((nb, Q6K_BYTES), np.uint8)
    step = min(chunk, nb)
    rows = np.arange(step)
    x_t_buf = np.empty((16, step, 16), np.float32)
    l_t_buf = np.empty((16, step, 16), np.float32)
    x64_t_buf = np.empty((16, step, 16), np.float64)
    l64_t_buf = np.empty((16, step, 16), np.float64)
    lo_buf = np.empty((step, 16), np.float32)
    hi_buf = np.empty((step, 16), np.float32)
    t64_buf = np.empty((step, 16), np.float64)
    den_buf = np.empty((step, 16), np.float64)
    num_buf = np.empty((step, 16), np.float64)
    q_u8_t_buf = np.empty((16, step, 16), np.uint8)
    q_u64_buf = np.empty((step, 32), np.uint64)
    ql64_buf = np.empty((step, 2, 8), np.uint64)
    qh64_buf = np.empty((step, 2, 4), np.uint64)
    c0_32, c1_32, cm32_32, c31_32 = np.float32(0.0), np.float32(1.0), np.float32(-32.0), np.float32(31.0)
    c0_64, c1_64, cm32_64, c31_64, c32_64 = np.float64(0.0), np.float64(1.0), np.float64(-32.0), np.float64(31.0), np.float64(32.0)
    m0f = np.uint64(0x0F0F0F0F0F0F0F0F)
    m03 = np.uint64(0x0303030303030303)
    s2, s4, s6 = np.uint64(2), np.uint64(4), np.uint64(6)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for i in range(0, nb, step):
            xc = x[i:i + step]
            n = xc.shape[0]
            if n == step:
                x_t, l_t = x_t_buf, l_t_buf
                x64_t, l64_t = x64_t_buf, l64_t_buf
                lo, hi = lo_buf, hi_buf
                t64, den, num = t64_buf, den_buf, num_buf
                q_u8_t, q_u64 = q_u8_t_buf, q_u64_buf
                ql64, qh64 = ql64_buf, qh64_buf
            else:
                x_t = x_t_buf.reshape(-1)[:16 * n * 16].reshape(16, n, 16)
                l_t = l_t_buf.reshape(-1)[:16 * n * 16].reshape(16, n, 16)
                x64_t = x64_t_buf.reshape(-1)[:16 * n * 16].reshape(16, n, 16)
                l64_t = l64_t_buf.reshape(-1)[:16 * n * 16].reshape(16, n, 16)
                lo, hi = lo_buf[:n], hi_buf[:n]
                t64, den, num = t64_buf[:n], den_buf[:n], num_buf[:n]
                q_u8_t = q_u8_t_buf.reshape(-1)[:16 * n * 16].reshape(16, n, 16)
                q_u64 = q_u64_buf[:n]
                ql64, qh64 = ql64_buf[:n], qh64_buf[:n]
            x_t[:] = xc.transpose(2, 0, 1)
            # signed largest-magnitude value per group; tie-break by first index only when +hi and -hi both appear
            x_t.min(axis=0, out=lo)
            x_t.max(axis=0, out=hi)
            mx = np.where(hi >= -lo, hi, lo)
            ties = (hi == -lo) & (hi > c0_32)
            if ties.any():
                ti, tj = np.nonzero(ties)
                ct = x_t[:, ti, tj]
                mx[ti, tj] = ct[np.abs(ct).argmax(axis=0), np.arange(ti.size)]
            start = np.where(mx != c0_32, cm32_32 / np.where(mx == c0_32, c1_32, mx), c0_32)
            np.multiply(x_t, start[None, :, :], out=l_t)
            np.rint(l_t, out=l_t)
            np.clip(l_t, cm32_32, c31_32, out=l_t)
            np.copyto(x64_t, x_t)
            np.copyto(l64_t, l_t)
            den.fill(0.0)
            num.fill(0.0)
            for k in range(16):
                c, v = l64_t[k], x64_t[k]
                np.multiply(c, c, out=t64)
                den += t64
                np.multiply(v, c, out=t64)
                num += t64
            scale = np.where(den > c0_64, num / np.where(den == c0_64, c1_64, den), c0_64)
            smax = scale[rows[:n], np.abs(scale).argmax(axis=1)]
            d = smax / 127.0
            d16 = d.astype(np.float16)
            sc = np.clip(np.rint(scale / np.where(d == c0_64, c1_64, d)[..., None]), -128.0, 127.0)
            eff = d16.astype(np.float32)[..., None] * sc
            safe_eff = np.where(eff == c0_64, c1_64, eff)
            if np.isfinite(d16).all():
                np.divide(x64_t, safe_eff[None, :, :], out=x64_t)
                np.rint(x64_t, out=x64_t)
                np.clip(x64_t, cm32_64, c31_64, out=x64_t)
                np.add(x64_t, c32_64, out=x64_t)
                np.copyto(q_u8_t, x64_t, casting="unsafe")
                if not np.all(eff):
                    q_u8_t[:, eff == c0_64] = np.uint8(32)
                q_u8 = q_u64.view(np.uint8).reshape(n, 16, 16)
                q_u8[:] = q_u8_t.transpose(1, 2, 0)
                # pack 6-bit codes eight bytes at a time into block_q6_K's ql (low 4 bits) and qh (high 2 bits) planes
                q64 = q_u64.reshape(n, 2, 4, 4)
                q0, q1, q2, q3 = q64[:, :, 0], q64[:, :, 1], q64[:, :, 2], q64[:, :, 3]
                ql64[..., :4] = (q0 & m0f) | ((q2 & m0f) << s4)
                ql64[..., 4:] = (q1 & m0f) | ((q3 & m0f) << s4)
                qh64[:] = (((q0 >> s4) & m03)
                           | (((q1 >> s4) & m03) << s2)
                           | (((q2 >> s4) & m03) << s4)
                           | (((q3 >> s4) & m03) << s6))
                out[i:i + n, 0:128] = ql64.view(np.uint8).reshape(n, 128)
                out[i:i + n, 128:192] = qh64.view(np.uint8).reshape(n, 64)
            else:
                qf = np.where(eff[..., None] != c0_64, np.rint(xc / safe_eff[..., None]), c0_64)
                qi = np.clip(qf, cm32_64, c31_64).astype(np.int32) + 32
                qi = qi.reshape(n, 2, 4, 32)
                out_ql = out[i:i + n, 0:128].reshape(n, 2, 64)
                out_ql[..., :32] = (qi[:, :, 0] & 15) | ((qi[:, :, 2] & 15) << 4)
                out_ql[..., 32:] = (qi[:, :, 1] & 15) | ((qi[:, :, 3] & 15) << 4)
                out[i:i + n, 128:192] = ((qi[:, :, 0] >> 4) | ((qi[:, :, 1] >> 4) << 2)
                                         | ((qi[:, :, 2] >> 4) << 4) | ((qi[:, :, 3] >> 4) << 6)).astype(np.uint8).reshape(n, 64)
            out[i:i + n, 192:208] = sc.astype(np.int8).view(np.uint8)
            out[i:i + n, 208:210] = d16.view(np.uint8).reshape(n, 2)
    return out.tobytes()

# ---------------------------------------------------------------------------
# Remaining raw block types, transcribed from ggml/src/ggml-quants.c at
# llama.cpp pin 3cf03257f219afbe7334045ff7c6a06ac68c627d
# (quantize_row_*_ref / dequantize_row_*). Tables in iq_grids_data.py come
# from the same pin. All functions take a flat float32 array whose length is
# a multiple of the block size and return bytes.
# ---------------------------------------------------------------------------

def _f16le(x):
    return np.array([np.float16(x)], dtype=np.float16).view(np.uint8)


def _f32(x):
    return np.float32(x)


def _nearest_int(a):
    """ggml nearest_int(): round half away from zero (float32 arithmetic)."""
    a = np.asarray(a, dtype=np.float32)
    return np.copysign(np.floor(np.abs(a) + np.float32(0.5)), a).astype(np.int32)


def _f16_bytes(x):
    return np.asarray(np.float16(x)).view(np.uint8).reshape(-1, 2)


def _get_scale_min_k4(j, scales):
    """get_scale_min_k4(): decode the 6-bit scale/min pair for group j."""
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    return ((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4))


# ---- legacy 32/128-value blocks ------------------------------------------

def q1_0(x: np.ndarray) -> bytes:
    """Q1_0: blocks of 128, fp16 d = mean|x|, one sign bit per value (1 = x >= 0)."""
    b = np.asarray(x, dtype=np.float32).reshape(-1, 128)
    if b.size == 0:
        return b""
    d = (np.abs(b).sum(axis=1, dtype=np.float32) / np.float32(128.0)).astype(np.float16)
    bits = (b >= np.float32(0.0)).astype(np.uint8)
    # byte j holds values 8*j .. 8*j+7, low bit first
    packed = np.zeros((b.shape[0], 16), dtype=np.uint8)
    for j in range(16):
        chunk = bits[:, 8 * j:8 * j + 8]
        packed[:, j] = chunk[:, 0] | (chunk[:, 1] << 1) | (chunk[:, 2] << 2) | (chunk[:, 3] << 3) \
            | (chunk[:, 4] << 4) | (chunk[:, 5] << 5) | (chunk[:, 6] << 6) | (chunk[:, 7] << 7)
    out = np.empty((b.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def _legacy_4bit(x, *, bits, offset):
    """Shared q4_0/q5_0 shape: signed-max scale, (int8)(x*id + offset) clipped."""
    b = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    if b.size == 0:
        return b""
    amax_idx = np.abs(b).argmax(axis=1)
    signed_max = b[np.arange(b.shape[0]), amax_idx]
    d_f = signed_max / _f32(-(1 << (bits - 1)))
    d = d_f.astype(np.float16)
    idv = np.where(d_f != 0, _f32(1.0) / np.where(d_f != 0, d_f, _f32(1.0)), _f32(0.0))
    xi = (b * idv[:, None] + _f32(offset)).astype(np.int32)
    xi = np.minimum(xi, (1 << bits) - 1).astype(np.int8).astype(np.uint8)
    out = np.empty((b.shape[0], 2 + 16), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = xi[:, :16] | (xi[:, 16:] << 4)
    return out.tobytes()


def q4_0(x: np.ndarray) -> bytes:
    """Q4_0: blocks of 32, fp16 d = signed-max/-8, 4-bit codes offset by 8."""
    return _legacy_4bit(x, bits=4, offset=8.5)


def q5_0(x: np.ndarray) -> bytes:
    """Q5_0: blocks of 32, fp16 d = signed-max/-16, 5-bit codes, high bits in qh[4]."""
    b = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    if b.size == 0:
        return b""
    amax_idx = np.abs(b).argmax(axis=1)
    signed_max = b[np.arange(b.shape[0]), amax_idx]
    d_f = signed_max / _f32(-16.0)
    d = d_f.astype(np.float16)
    idv = np.where(d_f != 0, _f32(1.0) / np.where(d_f != 0, d_f, _f32(1.0)), _f32(0.0))
    xi = np.minimum((b * idv[:, None] + _f32(16.5)).astype(np.int32), 31).astype(np.int8).astype(np.uint8)
    out = np.empty((b.shape[0], 22), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 6:22] = (xi[:, :16] & 0xF) | ((xi[:, 16:] & 0xF) << 4)
    # qh bit j = high bit of value j, bit j + 16 = high bit of value 16 + j
    bits = (xi >> 4).astype(np.uint8)
    qh_arr = np.zeros((b.shape[0], 4), dtype=np.uint8)
    for j in range(32):
        qh_arr[:, j >> 3] |= ((bits[:, j] & 1) << (j & 7))
    out[:, 2:6] = qh_arr.reshape(-1, 4)
    return out.tobytes()


def _legacy_1bit(x, *, bits):
    """Shared q4_1/q5_1 shape: min/max scale, codes offset by min."""
    b = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    if b.size == 0:
        return b""
    mn = b.min(axis=1)
    mx = b.max(axis=1)
    d_f = (mx - mn) / _f32((1 << bits) - 1)
    d = d_f.astype(np.float16)
    m = mn.astype(np.float16)
    idv = np.where(d_f != 0, _f32(1.0) / np.where(d_f != 0, d_f, _f32(1.0)), _f32(0.0))
    v = (b - mn[:, None]) * idv[:, None] + _f32(0.5)
    if bits == 4:
        xi = np.minimum(v.astype(np.int32), 15).astype(np.int8).astype(np.uint8)
    else:
        xi = v.astype(np.int32).astype(np.uint8)
    out = np.empty((b.shape[0], 4 + 16), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = m.view(np.uint8).reshape(-1, 2)
    out[:, 4:] = (xi[:, :16] & 0xF) | ((xi[:, 16:] & 0xF) << 4)
    if bits == 5:
        bits_hi = (xi >> 4).astype(np.uint8)
        qh_arr = np.zeros((b.shape[0], 4), dtype=np.uint8)
        for j in range(32):
            qh_arr[:, j >> 3] |= ((bits_hi[:, j] & 1) << (j & 7))
        # qh sits between m and qs in block_q5_1
        out2 = np.empty((b.shape[0], 24), dtype=np.uint8)
        out2[:, :4] = out[:, :4]
        out2[:, 4:8] = qh_arr
        out2[:, 8:] = out[:, 4:]
        return out2.tobytes()
    return out.tobytes()


def q4_1(x: np.ndarray) -> bytes:
    """Q4_1: blocks of 32, fp16 d and m, 4-bit codes."""
    return _legacy_1bit(x, bits=4)


def q5_1(x: np.ndarray) -> bytes:
    """Q5_1: blocks of 32, fp16 d and m, 5-bit codes, high bits in qh[4]."""
    return _legacy_1bit(x, bits=5)


# ---- K-quants --------------------------------------------------------------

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


def _ni(v):
    """nearest_int() scalar: round half away from zero."""
    return int(np.copysign(np.floor(abs(np.float32(v)) + np.float32(0.5)), np.float32(v)))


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


def _pow3_trit(x, idv):
    """lroundf(x * id) + 1 clamped to [0, 2] (lroundf rounds half away)."""
    v = x * idv
    return np.clip(np.copysign(np.floor(np.abs(v) + np.float32(0.5)), v) + 1, 0, 2).astype(np.int32)


def tq1_0(x: np.ndarray) -> bytes:
    """TQ1_0: blocks of 256, ternary values packed 5 per byte (base-3, ceil to byte)."""
    arr = np.asarray(x, dtype=np.float32)
    nb = arr.size // 256
    out = np.zeros((nb, 54), dtype=np.uint8)
    for i in range(nb):
        blk = arr[i * 256:(i + 1) * 256]
        amax = float(np.abs(blk).max()) if blk.size else 0.0
        idv = np.float32(1.0 / amax) if amax else np.float32(0.0)
        out[i, 52:54] = np.asarray(_f16le(amax))
        # 32 bytes: groups of 32 strided by 5
        for m in range(32):
            v = 0
            for n in range(5):
                v = v * 3 + int(_pow3_trit(blk[m + n * 32], idv))
            out[i, m] = ((v * 256 + 242) // 243) & 0xFF
        # 16 bytes: groups of 16 strided by 5
        for m in range(16):
            v = 0
            for n in range(5):
                v = v * 3 + int(_pow3_trit(blk[160 + m + n * 16], idv))
            out[i, 32 + m] = ((v * 256 + 242) // 243) & 0xFF
        # qh: 4 bytes, 4 elements each
        for j in range(4):
            v = 0
            for m in range(4):
                v = v * 3 + int(_pow3_trit(blk[240 + j + m * 4], idv))
            v *= 3
            out[i, 48 + j] = ((v * 256 + 242) // 243) & 0xFF
    return out.tobytes()


def tq2_0(x: np.ndarray) -> bytes:
    """TQ2_0: blocks of 256, ternary values packed 4 per byte (2 bits each)."""
    arr = np.asarray(x, dtype=np.float32)
    nb = arr.size // 256
    out = np.zeros((nb, 66), dtype=np.uint8)
    for i in range(nb):
        blk = arr[i * 256:(i + 1) * 256]
        amax = float(np.abs(blk).max()) if blk.size else 0.0
        idv = np.float32(1.0 / amax) if amax else np.float32(0.0)
        out[i, 64:66] = np.asarray(_f16le(amax))
        for chunk in range(2):
            base = chunk * 128
            for m in range(32):
                q = 0
                for n in range(4):
                    q += (int(_pow3_trit(blk[base + m + n * 32], idv)) & 3) << (2 * n)
                out[i, chunk * 32 + m] = q
    return out.tobytes()

# ---- i-quants ---------------------------------------------------------------
# Grids/maps/neighbours are built exactly as ggml_quantize_init() does
# (iq2xs_init_impl / iq3xs_init_impl): grid entries are packed 2-bit (IQ2/IQ1)
# or 3-bit (IQ3) patterns expanded to signed values 2*l+1; kmap maps a pattern
# to its grid index or -1, and kneighbors lists the nwant nearest distinct
# squared distances. quant_weights=None means all-ones (no imatrix).

try:
    from iq_grids_data import (kgrid_1bit_2048, kgrid_2bit_1024, kgrid_2bit_256,
                               kgrid_2bit_512, kgrid_256, kgrid_512)
except ImportError:  # package-style import
    from tools.convert.iq_grids_data import (kgrid_1bit_2048, kgrid_2bit_1024,  # noqa: F401
                                             kgrid_2bit_256, kgrid_2bit_512,  # noqa: F401
                                             kgrid_256, kgrid_512)  # noqa: F401

_KSIGNS_IQ2XS = np.array([0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15, 144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159, 160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175, 48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63, 192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207, 80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95, 96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111, 240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255], dtype=np.uint8)
_KMASK_IQ2XS = np.array([1, 2, 4, 8, 16, 32, 64, 128], dtype=np.uint8)
_IQ1S_DELTA = 0.125


def _build_iq2_grid(kgrid, nwant):
    grid = np.empty((len(kgrid), 8), dtype=np.int8)
    for k, entry in enumerate(kgrid):
        for i in range(8):
            grid[k, i] = 2 * ((entry >> (2 * i)) & 0x3) + 1
    kmap = {}
    for idx, row in enumerate(grid):
        u = 0
        for i in range(8):
            u |= (int(row[i]) - 1) // 2 << (2 * i)
        kmap[u] = idx
    neighbours = {}
    missing = [u for u in range(65536) if u not in kmap]
    if missing:
        pos = np.empty((len(missing), 8), dtype=np.int8)
        for r, u in enumerate(missing):
            for i in range(8):
                pos[r, i] = 2 * ((u >> (2 * i)) & 0x3) + 1
        order = np.argsort(np.arange(len(kgrid)))
        for start in range(0, len(missing), 2048):
            chunk = pos[start:start + 2048]
            d2 = ((chunk[:, None, :].astype(np.int16) - grid[None, :, :].astype(np.int16)) ** 2).sum(axis=2)
            keys = np.lexsort((order[None, :].repeat(len(chunk), axis=0), d2))
            for r, u in enumerate(missing[start:start + 2048]):
                lst = []
                cur = int(d2[r, keys[r, 0]]); have = 1; lst.append(int(keys[r, 0]))
                for c in keys[r, 1:]:
                    if int(d2[r, c]) > cur:
                        if have == nwant:
                            break
                        cur = int(d2[r, c]); have += 1
                    lst.append(int(c))
                neighbours[u] = lst
    return grid, kmap, neighbours


def _build_iq3_grid(kgrid, nwant):
    grid = np.empty((len(kgrid), 4), dtype=np.int8)
    for k, entry in enumerate(kgrid):
        for i in range(4):
            grid[k, i] = 2 * ((entry >> (3 * i)) & 0x7) + 1
    kmap = {}
    for idx, row in enumerate(grid):
        u = 0
        for i in range(4):
            u |= (int(row[i]) - 1) // 2 << (3 * i)
        kmap[u] = idx
    neighbours = {}
    for u in range(4096):
        if u in kmap:
            continue
        pos = np.array([2 * ((u >> (3 * i)) & 0x7) + 1 for i in range(4)], dtype=np.int16)
        d2 = ((grid.astype(np.int16) - pos[None, :]) ** 2).sum(axis=1)
        keys = np.lexsort((np.arange(len(kgrid)), d2))
        lst = []; cur = int(d2[keys[0]]); have = 1; lst.append(int(keys[0]))
        for c in keys[1:]:
            if int(d2[c]) > cur:
                if have == nwant:
                    break
                cur = int(d2[c]); have += 1
            lst.append(int(c))
        neighbours[u] = lst
    return grid, kmap, neighbours


_IQ2_GRIDS = {}
_IQ3_GRIDS = {}


def _iq2_grid(name):
    if name not in _IQ2_GRIDS:
        table, nwant = {
            'iq2_xxs': (kgrid_2bit_256, 2), 'iq2_xs': (kgrid_2bit_512, 2),
            'iq1': (kgrid_1bit_2048, 3), 'iq2_s': (kgrid_2bit_1024, 1),
        }[name]
        _IQ2_GRIDS[name] = _build_iq2_grid(table, nwant)
    return _IQ2_GRIDS[name]


def _iq3_grid(grid_size):
    if grid_size not in _IQ3_GRIDS:
        _IQ3_GRIDS[grid_size] = _build_iq3_grid(kgrid_256 if grid_size == 256 else kgrid_512,
                                                2 if grid_size == 256 else 3)
    return _IQ3_GRIDS[grid_size]


def _iq2_find_best_neighbour(neighbours, grid, xval, waux, scale, L):
    best_d2 = np.inf; best_idx = -1
    for idx in neighbours:
        pg = grid[idx].astype(np.float64)
        d2 = float(np.sum(waux * (scale * pg - xval) ** 2))
        if d2 < best_d2:
            best_d2 = d2; best_idx = idx
    L[:] = [(int(v) - 1) // 2 for v in grid[best_idx]]
    return best_idx


def _iq3_find_best_neighbour(neighbours, grid, xval, waux, scale, L):
    best_d2 = np.inf; best_idx = -1
    for idx in neighbours:
        pg = grid[idx].astype(np.float64)
        d2 = float(np.sum(waux * (scale * pg - xval) ** 2))
        if d2 < best_d2:
            best_d2 = d2; best_idx = idx
    L[:] = [(int(v) - 1) // 2 for v in grid[best_idx]]
    return best_idx


def _make_qp_quants(n, nmax, xv, weight):
    """make_qp_quants(): least-squares scale with iscale search and refinement."""
    xv = [float(v) for v in xv]; weight = [float(w) for w in weight]
    maxv = max(xv)
    if maxv < 1e-15:
        return 0.0
    iscale = nmax / maxv
    L = [_ni(iscale * v) for v in xv]
    scale = 1.0 / iscale
    best_mse = sum(weight[i] * (xv[i] - scale * L[i]) ** 2 for i in range(n))
    for is_ in (-4, -3, -2, -1, 1, 2, 3, 4):
        iscale_is = (0.1 * is_ + nmax) / maxv
        scale_is = 1.0 / iscale_is
        mse = sum(weight[i] * (xv[i] - scale_is * min(nmax, _ni(iscale_is * xv[i]))) ** 2 for i in range(n))
        if mse < best_mse:
            best_mse = mse; iscale = iscale_is
    L = [min(nmax, _ni(iscale * v)) for v in xv]
    sumlx = sum(weight[i] * xv[i] * L[i] for i in range(n))
    suml2 = sum(weight[i] * L[i] * L[i] for i in range(n))
    for _ in range(5):
        changed = 0
        for i in range(n):
            w = weight[i]
            slx = sumlx - w * xv[i] * L[i]; sl2 = suml2 - w * L[i] * L[i]
            if slx > 0 and sl2 > 0:
                new_l = min(nmax, _ni(xv[i] * sl2 / slx))
                if new_l != L[i]:
                    slx += w * xv[i] * new_l; sl2 += w * new_l * new_l
                    if slx * slx * suml2 > sumlx * sumlx * sl2:
                        L[i] = new_l; sumlx = slx; suml2 = sl2; changed += 1
        if not changed:
            break
    return sumlx / suml2 if suml2 > 0 else 0.0


def _abs_with_signs(xb, weight, *, parity_flip):
    """Abs values + sign byte per 8-group; optionally flip one sign for odd parity."""
    xval = np.empty(len(xb), dtype=np.float64)
    signs = []
    for k in range(0, len(xb), 8):
        s = 0; nflip = 0
        for i in range(8):
            if xb[k + i] >= 0:
                xval[k + i] = xb[k + i]
            else:
                xval[k + i] = -xb[k + i]; nflip += 1; s |= 1 << i
        if parity_flip and nflip % 2:
            imin = min(range(8), key=lambda i: weight[k + i] * xb[k + i] ** 2)
            xval[k + imin] = -xval[k + imin]
            s ^= 1 << imin
        signs.append(s & 127 if parity_flip else s & 255)
    return xval, signs


def iq2_xxs(x: np.ndarray, quant_weights: np.ndarray | None = None) -> bytes:
    """IQ2_XXS: 32-value sub-blocks, make_qp_quants seed, search -6..6 step 0.1."""
    return _iq2_quant(x, quant_weights, sub=32, grid='iq2_xxs', search=range(-6, 7),
                      seed='qp', parity_flip=True, kind='xxs')


def iq2_xs(x: np.ndarray, quant_weights: np.ndarray | None = None) -> bytes:
    """IQ2_XS: 16-value sub-blocks, max/(2*kMaxQ-1) seed, search -9..9 step 0.1."""
    return _iq2_quant(x, quant_weights, sub=16, grid='iq2_xs', search=range(-9, 10),
                      seed='max', parity_flip=True, kind='xs')


def iq2_s(x: np.ndarray, quant_weights: np.ndarray | None = None) -> bytes:
    """IQ2_S: 16-value sub-blocks, no parity flip, d stored with 0.9875 fudge."""
    return _iq2_quant(x, quant_weights, sub=16, grid='iq2_s', search=range(-9, 10),
                      seed='max', parity_flip=False, kind='s')


def _iq2_quant(x, quant_weights, *, sub, grid, search, seed, parity_flip, kind):
    arr = np.asarray(x, dtype=np.float32)
    grid_arr, kmap, neighbours = _iq2_grid(grid)
    kMaxQ = 3
    out_blocks = []
    for start in range(0, arr.size, 256):
        blk = arr[start:start + 256].astype(np.float64)
        qw = None if quant_weights is None else np.asarray(quant_weights, dtype=np.float64)[start:start + 256]
        sumx2 = float(np.sum(blk ** 2))
        sigma2 = sumx2 / 256.0 if kind != 's' else 2.0 * sumx2 / 256.0
        scales = np.zeros(256 // sub)
        max_scale = 0.0
        packed = []
        for ib in range(256 // sub):
            xb = blk[ib * sub:(ib + 1) * sub]
            qwi = np.ones(sub) if qw is None else qw[ib * sub:(ib + 1) * sub]
            if kind == 's':
                weight = 0.25 * sigma2 + xb ** 2 if qw is None else qwi * np.sqrt(sigma2 + xb ** 2)
            else:
                weight = qwi * np.sqrt(sigma2 + xb ** 2)
            waux = np.sqrt(weight)
            xval, block_signs = _abs_with_signs(xb, weight, parity_flip=parity_flip)
            if float(xval.max(initial=0.0)) < (1e-8 if kind == 's' else 1e-15):
                scales[ib] = 0.0
                packed.append((np.zeros(sub, dtype=int), block_signs, 0.0))
                continue
            L = np.zeros(sub, dtype=int)
            if seed == 'qp':
                scale = _make_qp_quants(sub, kMaxQ + 1, xval, weight)
                eff_max = scale * kMaxQ
                if eff_max <= 0:
                    scales[ib] = 0.0
                    packed.append((np.zeros(sub, dtype=int), block_signs, 0.0))
                    continue
                denom = eff_max
            else:
                scale = float(xval.max()) / (2 * kMaxQ - 1)
                denom = float(xval.max())
            best = 0.0
            is_on_grid = [True] * (sub // 8)
            for is_ in search:
                idv = (2 * kMaxQ - 1 + is_ * 0.1) / denom
                this_scale = 1.0 / idv
                Laux = np.zeros(sub, dtype=int)
                aux_on = [True] * (sub // 8)
                for k in range(sub // 8):
                    for i in range(8):
                        Laux[8 * k + i] = max(0, min(kMaxQ - 1, _ni(0.5 * (idv * xval[8 * k + i] - 1))))
                    u = sum(int(Laux[8 * k + i]) << (2 * i) for i in range(8))
                    if u in kmap:
                        _iq2_find_best_neighbour([kmap[u]], grid_arr, xval[8 * k:8 * k + 8], waux[8 * k:8 * k + 8], this_scale, Laux[8 * k:8 * k + 8])
                    else:
                        aux_on[k] = False
                        _iq2_find_best_neighbour(neighbours[u], grid_arr, xval[8 * k:8 * k + 8], waux[8 * k:8 * k + 8], this_scale, Laux[8 * k:8 * k + 8])
                sumqx = sum(float(waux[i] ** 2) * xval[i] * (2 * Laux[i] + 1) for i in range(sub))
                sumq2 = sum(float(waux[i] ** 2) * (2 * Laux[i] + 1) ** 2 for i in range(sub))
                if sumq2 > 0 and sumqx * sumqx > best * sumq2:
                    scale = sumqx / sumq2; best = scale * sumqx
                    L = Laux.copy(); is_on_grid = list(aux_on)
            n_off = sum(1 for v in is_on_grid if not v)
            if n_off > 0 and scale > 0:
                idv = 1.0 / scale
                for k in range(sub // 8):
                    if is_on_grid[k]:
                        continue
                    for i in range(8):
                        L[8 * k + i] = max(0, min(kMaxQ - 1, _ni(0.5 * (idv * xval[8 * k + i] - 1))))
                    u = sum(int(L[8 * k + i]) << (2 * i) for i in range(8))
                    if u not in kmap:
                        _iq2_find_best_neighbour(neighbours[u], grid_arr, xval[8 * k:8 * k + 8], waux[8 * k:8 * k + 8], scale, L[8 * k:8 * k + 8])
                sumqx = sum(float(waux[i] ** 2) * xval[i] * (2 * L[i] + 1) for i in range(sub))
                sumq2 = sum(float(waux[i] ** 2) * (2 * L[i] + 1) ** 2 for i in range(sub))
                if sumq2 > 0:
                    scale = sumqx / sumq2
            if scale < 0:
                scale = -scale
                block_signs = [(~s) & (127 if parity_flip else 255) for s in block_signs]
            packed.append((L, block_signs, scale))
            scales[ib] = scale
            max_scale = max(max_scale, scale)
        if not max_scale:
            out_blocks.append(np.zeros(66 if kind == 'xxs' else 74 if kind == 'xs' else 82, dtype=np.uint8))
            continue
        d = max_scale / 31.0
        out = np.zeros(66 if kind == 'xxs' else 74 if kind == 'xs' else 82, dtype=np.uint8)
        if kind == 'xxs':
            q2 = np.zeros(16, dtype=np.uint32)
            for ib, (L, block_signs, _scale) in enumerate(packed):
                if _scale == 0.0:
                    continue
                for k in range(4):
                    u = sum(int(L[8 * k + i]) << (2 * i) for i in range(8))
                    q2[2 * ib] |= np.uint32(kmap[u]) << np.uint32(8 * k)
                    q2[2 * ib + 1] |= np.uint32(block_signs[k]) << np.uint32(7 * k)
            for ib in range(8):
                l = max(0, min(15, _ni(0.5 * ((1.0 / d) * scales[ib] - 1))))
                q2[2 * ib + 1] |= np.uint32(l) << np.uint32(28)
            out[2:66] = q2.view(np.uint8)
        elif kind == 'xs':
            q2 = np.zeros(32, dtype=np.uint16)
            for ib, (L, block_signs, _scale) in enumerate(packed):
                if _scale == 0.0:
                    continue
                for k in range(2):
                    u = sum(int(L[8 * k + i]) << (2 * i) for i in range(8))
                    q2[2 * ib + k] = kmap[u] | (block_signs[k] << 9)
            for ib in range(16):
                l = max(0, min(15, _ni(0.5 * ((1.0 / d) * scales[ib] - 1))))
                if ib % 2 == 0:
                    out[66 + ib // 2] = l
                else:
                    out[66 + ib // 2] |= l << 4
            out[2:66] = q2.view(np.uint8)
        else:  # iq2_s
            for ib, (L, block_signs, _scale) in enumerate(packed):
                if _scale == 0.0:
                    continue
                for k in range(2):
                    i8 = 2 * ib + k
                    u = sum(int(L[8 * k + i]) << (2 * i) for i in range(8))
                    gi = kmap[u]
                    out[2 + i8] = gi & 255
                    out[2 + 64 + i8 // 4] |= ((gi >> 8) << (2 * (i8 % 4)))
                    out[2 + 32 + i8] = block_signs[k] & 0xFF
            for ib in range(16):
                l = max(0, min(15, _ni(0.5 * ((1.0 / d) * scales[ib] - 1))))
                if ib % 2 == 0:
                    out[74 + ib // 2] = l
                else:
                    out[74 + ib // 2] |= l << 4
            out[0:2] = _f16le(d * 0.9875)
        out[0:2] = np.asarray(_f16le(d))
        out_blocks.append(out)
    return np.concatenate(out_blocks).tobytes() if out_blocks else b""

def iq3_xxs(x: np.ndarray, quant_weights: np.ndarray | None = None) -> bytes:
    """IQ3_XXS: 32-value sub-blocks, 4-value groups on the 256-entry 3-bit grid."""
    return _iq3_quant(x, quant_weights, grid_size=256, kind='xxs')


def iq3_s(x: np.ndarray, quant_weights: np.ndarray | None = None) -> bytes:
    """IQ3_S: 32-value sub-blocks, 4-value groups on the 512-entry 3-bit grid,
    no parity flip, d stored with 1.033 fudge."""
    return _iq3_quant(x, quant_weights, grid_size=512, kind='s')


def _iq3_quant(x, quant_weights, *, grid_size, kind):
    arr = np.asarray(x, dtype=np.float32)
    grid_arr, kmap, neighbours = _iq3_grid(grid_size)
    kMaxQ = 8
    out_blocks = []
    for start in range(0, arr.size, 256):
        blk = arr[start:start + 256].astype(np.float64)
        qw = None if quant_weights is None else np.asarray(quant_weights, dtype=np.float64)[start:start + 256]
        sumx2 = float(np.sum(blk ** 2))
        sigma2 = 2.0 * sumx2 / 256.0
        scales = np.zeros(8)
        max_scale = 0.0
        packed = []  # (grid_indices[8], signs uint32, scale)
        for ib in range(8):
            xb = blk[32 * ib:32 * ib + 32]
            qwi = np.ones(32) if qw is None else qw[32 * ib:32 * ib + 32]
            weight = qwi * np.sqrt(sigma2 + xb ** 2) if qw is not None else xb ** 2
            waux = np.sqrt(weight)
            xval, block_signs = _abs_with_signs(xb, weight, parity_flip=(kind == 'xxs'))
            if float(xval.max(initial=0.0)) < 1e-15:
                scales[ib] = 0.0
                packed.append((np.zeros(8, dtype=int), 0, 0.0))
                continue
            L = np.zeros(32, dtype=int)
            scale = float(xval.max()) / (2 * kMaxQ - 1)
            best = 0.0
            is_on_grid = [True] * 8
            step, rng = (0.2, range(-15, 16)) if kind == 'xxs' else (0.2, range(-9, 10))
            for is_ in rng:
                idv = (2 * kMaxQ - 1 + is_ * step) / float(xval.max())
                this_scale = 1.0 / idv
                Laux = np.zeros(32, dtype=int)
                aux_on = [True] * 8
                for k in range(8):
                    for i in range(4):
                        Laux[4 * k + i] = max(0, min(kMaxQ - 1, _ni(0.5 * (idv * xval[4 * k + i] - 1))))
                    u = sum(int(Laux[4 * k + i]) << (3 * i) for i in range(4))
                    if u in kmap:
                        _iq3_find_best_neighbour([kmap[u]], grid_arr, xval[4 * k:4 * k + 4], waux[4 * k:4 * k + 4], this_scale, Laux[4 * k:4 * k + 4])
                    else:
                        aux_on[k] = False
                        _iq3_find_best_neighbour(neighbours[u], grid_arr, xval[4 * k:4 * k + 4], waux[4 * k:4 * k + 4], this_scale, Laux[4 * k:4 * k + 4])
                sumqx = sum(float(waux[i] ** 2) * xval[i] * (2 * Laux[i] + 1) for i in range(32))
                sumq2 = sum(float(waux[i] ** 2) * (2 * Laux[i] + 1) ** 2 for i in range(32))
                if sumq2 > 0 and sumqx * sumqx > best * sumq2:
                    scale = sumqx / sumq2; best = scale * sumqx
                    L = Laux.copy(); is_on_grid = list(aux_on)
            n_off = sum(1 for v in is_on_grid if not v)
            if n_off > 0 and scale > 0:
                idv = 1.0 / scale
                for k in range(8):
                    if kind == 's' or not is_on_grid[k]:
                        for i in range(4):
                            L[4 * k + i] = max(0, min(kMaxQ - 1, _ni(0.5 * (idv * xval[4 * k + i] - 1))))
                        u = sum(int(L[4 * k + i]) << (3 * i) for i in range(4))
                        if u not in kmap:
                            _iq3_find_best_neighbour(neighbours[u], grid_arr, xval[4 * k:4 * k + 4], waux[4 * k:4 * k + 4], scale, L[4 * k:4 * k + 4])
                sumqx = sum(float(waux[i] ** 2) * xval[i] * (2 * L[i] + 1) for i in range(32))
                sumq2 = sum(float(waux[i] ** 2) * (2 * L[i] + 1) ** 2 for i in range(32))
                if sumq2 > 0:
                    scale = sumqx / sumq2
            if scale < 0:
                scale = -scale
                block_signs = [((~s) & 127) if kind == 'xxs' else (~s) & 0xFF for s in block_signs]
            grid_indices = []
            for k in range(8):
                u = sum(int(L[4 * k + i]) << (3 * i) for i in range(4))
                grid_indices.append(kmap[u])
            if kind == 'xxs':
                signs32 = block_signs[0] | (block_signs[1] << 7) | (block_signs[2] << 14) | (block_signs[3] << 21)
            else:
                signs32 = list(block_signs)
            packed.append((np.array(grid_indices, dtype=int), signs32, scale))
            scales[ib] = scale
            max_scale = max(max_scale, scale)
        if not max_scale:
            out_blocks.append(np.zeros(98 if kind == 'xxs' else 110, dtype=np.uint8))
            continue
        d = max_scale / 31.0
        if kind == 'xxs':
            out = np.zeros(98, dtype=np.uint8)
            for ib, (grid_indices, signs32, _scale) in enumerate(packed):
                out[2 + 8 * ib:2 + 8 * ib + 8] = grid_indices.astype(np.uint8)
                int(signs32).to_bytes(4, 'little')
                out[66 + 4 * ib:66 + 4 * ib + 4] = np.array([np.uint32(signs32)], dtype=np.uint32).view(np.uint8)
            for ib in range(8):
                l = max(0, min(15, _ni(0.5 * ((1.0 / d) * scales[ib] - 1))))
                out[66 + 4 * ib:66 + 4 * ib + 4] = np.array(
                    [int.from_bytes(out[66 + 4 * ib:66 + 4 * ib + 4], 'little') | (l << 28)], dtype=np.uint32).view(np.uint8)
            out[0:2] = np.asarray(_f16le(d * 1.0125))
        else:
            out = np.zeros(110, dtype=np.uint8)
            for ib, (grid_indices, signs32, _scale) in enumerate(packed):
                for k, gi in enumerate(grid_indices):
                    out[2 + 8 * ib + k] = gi & 255
                    out[2 + 64 + (ib * 8 + k) // 8] |= ((gi >> 8) << ((ib * 8 + k) % 8))
                out[74 + 4 * ib:74 + 4 * ib + 4] = np.array(signs32, dtype=np.uint8)
            out[0:2] = np.asarray(_f16le(d * 1.033))
            for ib in range(0, 8, 2):
                l1 = max(0, min(15, _ni(0.5 * ((1.0 / d) * scales[ib] - 1))))
                l2 = max(0, min(15, _ni(0.5 * ((1.0 / d) * scales[ib + 1] - 1))))
                out[106 + ib // 2] = l1 | (l2 << 4)
        out_blocks.append(out)
    return np.concatenate(out_blocks).tobytes() if out_blocks else b""

def _iq1_find_best_neighbour2(neighbours, grid, xval, weight, scale, xx, L):
    best = np.inf; best_idx = -1
    for idx in neighbours:
        pg = grid[idx]
        d2 = float(np.sum(weight * (scale * np.array([xx[(int(v) - 1) // 2] for v in pg]) - xval) ** 2))
        if d2 < best:
            best = d2; best_idx = idx
    if best_idx < 0:
        for i in range(grid.shape[0]):
            pg = grid[i]
            d2 = float(np.sum(weight * (scale * np.array([xx[(int(v) - 1) // 2] for v in pg]) - xval) ** 2))
            if d2 < best:
                best = d2; best_idx = i
    L[:] = [(int(v) - 1) // 2 for v in grid[best_idx]]
    return best_idx


def _iq1_split_search(xb, weight, *, delta, two_groups):
    """Exhaustive 3-split search over sorted xb (iq1_s / iq1_m). Returns
    (L, scale, shift_or_best_k)."""
    order = np.argsort(xb, kind='stable')
    xs = xb[order]; ws = weight[order]
    cum_wx = np.concatenate([[0.0], np.cumsum(ws * xs)])
    cum_w = np.concatenate([[0.0], np.cumsum(ws)])
    xp = np.array([-1.0 + delta, delta, 1.0 + delta])
    xm = np.array([-1.0 - delta, -delta, 1.0 - delta])
    n = len(xb)
    best_score = -np.inf; scale = float(np.abs(xb).max()); best = None
    for i1 in range(n + 1):
        for i2 in range(i1, n + 1):
            if not two_groups:
                for shift, xx in ((1, xp), (-1, xm)):
                    sumqx = (cum_wx[i1] * xx[0] + (cum_wx[i2] - cum_wx[i1]) * xx[1]
                             + (cum_wx[n] - cum_wx[i2]) * xx[2])
                    sumq2 = (cum_w[i1] * xx[0] ** 2 + (cum_w[i2] - cum_w[i1]) * xx[1] ** 2
                             + (cum_w[n] - cum_w[i2]) * xx[2] ** 2)
                    if sumq2 > 0 and sumqx * sumqx > best_score * sumq2:
                        scale = sumqx / sumq2; best_score = scale * sumqx
                        best = (i1, i2, shift)
            else:
                # 4 combos of (first half, second half) sign patterns
                for k in range(4):
                    # k: 0 (+,+), 1 (+,-), 2 (-,+), 3 (-,-); halves by original index
                    sumqx = 0.0; sumq2 = 0.0
                    for j, v in enumerate(xs):
                        g = 0 if j < i1 else (1 if j < i2 else 2)
                        first = order[j] < n // 2
                        xx = xp if (first and k < 2) or (not first and k % 2 == 0) else xm
                        sumqx += ws[j] * xx[g] * v
                        sumq2 += ws[j] * xx[g] ** 2
                    if sumq2 > 0 and sumqx * sumqx > best_score * sumq2:
                        scale = sumqx / sumq2; best_score = scale * sumqx
                        best = (i1, i2, k)
    if best is None:
        return None
    i1, i2, shift = best
    L = np.empty(n, dtype=int)
    for j, orig in enumerate(order):
        L[orig] = 0 if j < i1 else (1 if j < i2 else 2)
    if scale < 0:
        L = 2 - L; scale = -scale
        shift = -shift if not two_groups else (3 - shift if shift in (0, 3) else (2 if shift == 1 else 1))
    return L, scale, shift


def iq1_s(x: np.ndarray, quant_weights: np.ndarray | None = None) -> bytes:
    """IQ1_S: 32-value blocks, exhaustive 3-split search on the 2048-entry grid."""
    arr = np.asarray(x, dtype=np.float32)
    grid_arr, kmap, neighbours = _iq2_grid('iq1')
    out_blocks = []
    for start in range(0, arr.size, 256):
        blk = arr[start:start + 256].astype(np.float64)
        qw = None if quant_weights is None else np.asarray(quant_weights, dtype=np.float64)[start:start + 256]
        sigma2 = 2.0 * float(np.sum(blk ** 2)) / 256.0
        scales = np.zeros(8); shifts = np.zeros(8, dtype=int)
        max_scale = 0.0
        out = np.zeros(50, dtype=np.uint8)
        for ib in range(8):
            xb = blk[32 * ib:32 * ib + 32]
            qwi = np.ones(32) if qw is None else qw[32 * ib:32 * ib + 32]
            weight = qwi * np.sqrt(sigma2 + xb ** 2)
            if float(np.abs(xb).max(initial=0.0)) < 1e-12:
                scales[ib] = 0.0; shifts[ib] = 1
                continue
            res = _iq1_split_search(xb, weight, delta=_IQ1S_DELTA, two_groups=False)
            if res is None:
                scales[ib] = 0.0; shifts[ib] = 1
                continue
            L, scale, shift = res
            xx = np.array([-1.0 + _IQ1S_DELTA, _IQ1S_DELTA, 1.0 + _IQ1S_DELTA]) if shift == 1 \
                else np.array([-1.0 - _IQ1S_DELTA, -_IQ1S_DELTA, 1.0 - _IQ1S_DELTA])
            all_on_grid = True
            indices = []
            for k in range(4):
                u = sum(int(L[8 * k + j]) << (2 * j) for j in range(8))
                if u in kmap:
                    gi = kmap[u]
                else:
                    all_on_grid = False
                    gi = _iq1_find_best_neighbour2(neighbours[u], grid_arr, xb[8 * k:8 * k + 8],
                                                   weight[8 * k:8 * k + 8], scale, xx, L[8 * k:8 * k + 8])
                indices.append(gi)
            if not all_on_grid:
                sumqx = sumq2 = 0.0
                for k, gi in enumerate(indices):
                    for j in range(8):
                        q = xx[(int(grid_arr[gi, j]) - 1) // 2]
                        sumqx += weight[8 * k + j] * q * xb[8 * k + j]
                        sumq2 += weight[8 * k + j] * q * q
                if sumqx > 0 and sumq2 > 0:
                    scale = sumqx / sumq2
            h = 0
            for k, gi in enumerate(indices):
                out[2 + 4 * ib + k] = gi & 255
                h |= (gi >> 8) << (3 * k)
            out[34 + 2 * ib:34 + 2 * ib + 2] = np.array([np.uint16(h)], dtype=np.uint16).view(np.uint8)
            scales[ib] = scale; shifts[ib] = shift
            max_scale = max(max_scale, scale)
        if max_scale:
            d = max_scale / 15.0
            out[0:2] = np.asarray(_f16le(d * 1.125))
            for ib in range(8):
                l = max(0, min(7, _ni(0.5 * ((1.0 / d) * scales[ib] - 1))))
                if shifts[ib] == -1:
                    l |= 8
                out[34 + 2 * ib:34 + 2 * ib + 2] = np.array(
                    [np.uint16(int.from_bytes(out[34 + 2 * ib:34 + 2 * ib + 2], 'little')) | np.uint16(l << 12)],
                    dtype=np.uint16).view(np.uint8)
        out_blocks.append(out)
    return np.concatenate(out_blocks).tobytes() if out_blocks else b""


def iq1_m(x: np.ndarray, quant_weights: np.ndarray | None = None) -> bytes:
    """IQ1_M: 16-value blocks, 4-combo 3-split search on the 2048-entry grid."""
    arr = np.asarray(x, dtype=np.float32)
    grid_arr, kmap, neighbours = _iq2_grid('iq1')
    masks = [0x00, 0x80, 0x08, 0x88]
    out_blocks = []
    for start in range(0, arr.size, 256):
        blk = arr[start:start + 256].astype(np.float64)
        qw = None if quant_weights is None else np.asarray(quant_weights, dtype=np.float64)[start:start + 256]
        sigma2 = 2.0 * float(np.sum(blk ** 2)) / 256.0
        scales = np.zeros(16); shifts = np.zeros(16, dtype=int)
        max_scale = 0.0
        out = np.zeros(56, dtype=np.uint8)
        for ib in range(16):
            xb = blk[16 * ib:16 * ib + 16]
            if qw is not None:
                qwi = qw[16 * ib:16 * ib + 16]
                weight = qwi * np.sqrt(sigma2 + xb ** 2)
            else:
                weight = xb ** 2
            if float(np.abs(xb).max(initial=0.0)) < 1e-7:
                scales[ib] = 0.0; shifts[ib] = 0
                out[2 * ib:2 * ib + 2] = 1
                continue
            res = _iq1_split_search(xb, weight, delta=0.125, two_groups=True)
            if res is None:
                scales[ib] = 0.0; shifts[ib] = 0
                out[2 * ib:2 * ib + 2] = 1
                continue
            L, scale, best_k = res
            indices = []
            for k in range(2):
                xx = np.array([-1.125, 0.125, 1.125]) if ((k == 0 and best_k < 2) or (k > 0 and best_k % 2 == 0)) \
                    else np.array([-1.125, -0.125, 1.125])
                u = sum(int(L[8 * k + j]) << (2 * j) for j in range(8))
                if u in kmap:
                    gi = kmap[u]
                else:
                    gi = _iq1_find_best_neighbour2(neighbours[u], grid_arr, xb[8 * k:8 * k + 8],
                                                   weight[8 * k:8 * k + 8], scale, xx, L[8 * k:8 * k + 8])
                indices.append(gi)
            out[2 * ib] = indices[0] & 255
            out[2 * ib + 1] = indices[1] & 255
            out[32 + ib] = ((indices[0] >> 8) | ((indices[1] >> 8) << 4)) & 0xFF
            scales[ib] = scale; shifts[ib] = best_k
            max_scale = max(max_scale, scale)
        if max_scale:
            d = max_scale / 15.0
            sc = out[48:56].view(np.uint16)
            sumqx_f = sumq2_f = 0.0
            for ib in range(16):
                l = max(0, min(7, _ni(0.5 * ((1.0 / d) * scales[ib] - 1))))
                sc[ib // 4] |= np.uint16(l << (3 * (ib % 4)))
                out[32 + ib] |= masks[shifts[ib]]
                xb = blk[16 * ib:16 * ib + 16]
                weight = xb ** 2 if qw is None else qw[16 * ib:16 * ib + 16] * np.sqrt(sigma2 + xb ** 2)
                for k in range(2):
                    xx = np.array([-1.125, 0.125, 1.125]) if ((k == 0 and shifts[ib] < 2) or (k > 0 and shifts[ib] % 2 == 0)) \
                        else np.array([-1.125, -0.125, 1.125])
                    pg_idx = int(out[2 * ib + k]) + ((int(out[32 + ib]) << (8 - 4 * k)) & 0x700)
                    for j in range(8):
                        q = xx[(int(grid_arr[pg_idx, j]) - 1) // 2] * (2 * l + 1)
                        sumqx_f += weight[8 * k + j] * q * xb[8 * k + j]
                        sumq2_f += weight[8 * k + j] * q * q
            if sumq2_f > 0:
                d = sumqx_f / sumq2_f
            s_u16 = np.float16(d * 1.1125).view(np.uint16)
            sc[0] |= np.uint16((s_u16 & np.uint16(0x000F)) << np.uint16(12))
            sc[1] |= np.uint16((s_u16 & np.uint16(0x00F0)) << np.uint16(8))
            sc[2] |= np.uint16((s_u16 & np.uint16(0x0F00)) << np.uint16(4))
            sc[3] |= np.uint16(s_u16 & np.uint16(0xF000))
            out[48:56] = sc.view(np.uint8).reshape(8)
        out_blocks.append(out)
    return np.concatenate(out_blocks).tobytes() if out_blocks else b""


def _best_index_int8(values, x):
    """best_index_int8(): binary search for the nearest sorted int8 value."""
    if x <= values[0]:
        return 0
    if x >= values[-1]:
        return len(values) - 1
    lo, hi = 0, len(values) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if x < values[mid]:
            hi = mid
        else:
            lo = mid
    return lo if (x - values[lo]) < (values[hi] - x) else hi


def _iq4_nl_impl(super_block, block_size, xv, quant_weights, ntry):
    """quantize_row_iq4_nl_impl() with kvalues_iq4nl. Returns (d, scales_h,
    scales_l, L) or (scale, None, None, L) for a single block."""
    xv = [float(v) for v in xv]
    values = IQ4_NL_TABLE
    sigma2 = sum(v * v for v in xv) * (2.0 / super_block)
    L = [0] * super_block
    scales = []
    max_scale = 0.0; amax_scale = 0.0
    for ib in range(super_block // block_size):
        xb = xv[ib * block_size:(ib + 1) * block_size]
        if quant_weights is not None:
            weight = [quant_weights[ib * block_size + j] * np.sqrt(sigma2 + xb[j] ** 2) for j in range(block_size)]
        else:
            weight = [v * v for v in xb]
        amax = 0.0; mx = 0.0
        for v in xb:
            if abs(v) > amax:
                amax = abs(v); mx = v
        if amax < 1e-15:
            scales.append(0.0)
            continue
        d = -mx / float(values[0]) if ntry > 0 else mx / float(values[0])
        idv = 1.0 / d
        sumqx = sumq2 = 0.0
        for j in range(block_size):
            l = _best_index_int8(values, idv * xb[j])
            L[ib * block_size + j] = l
            q = float(values[l])
            sumqx += weight[j] * q * xb[j]; sumq2 += weight[j] * q * q
        d = sumqx / sumq2 if sumq2 > 0 else 0.0
        best = d * sumqx
        for itry in range(-ntry, ntry + 1):
            idv = (itry + float(values[0])) / mx
            sumqx = sumq2 = 0.0
            for j in range(block_size):
                l = _best_index_int8(values, idv * xb[j])
                q = float(values[l])
                sumqx += weight[j] * q * xb[j]; sumq2 += weight[j] * q * q
            if sumq2 > 0 and sumqx * sumqx > best * sumq2:
                d = sumqx / sumq2; best = d * sumqx
        scales.append(d)
        if abs(d) > amax_scale:
            amax_scale = abs(d); max_scale = d
    if super_block // block_size > 1:
        nb = super_block // block_size
        scales_h = np.zeros((nb + 7) // 8, dtype=np.uint16)
        scales_l = np.zeros(nb // 2, dtype=np.uint8)
        d = -max_scale / 32.0
        idv = 1.0 / d if d else 0.0
        for ib in range(nb):
            l = max(-32, min(31, _ni(idv * scales[ib])))
            dl = d * l
            idl = 1.0 / dl if dl else 0.0
            for j in range(block_size):
                L[ib * block_size + j] = _best_index_int8(values, idl * xv[ib * block_size + j])
            l += 32
            if ib % 2 == 0:
                scales_l[ib // 2] = l & 0xF
            else:
                scales_l[ib // 2] |= (l & 0xF) << 4
            scales_h[ib // 8] |= np.uint16((l >> 4) << (2 * (ib % 8)))
        return d, scales_h, scales_l, L
    scale = scales[0] if scales else 0.0
    if ntry > 0:
        idv = 1.0 / scale if scale else 0.0
        for j in range(super_block):
            L[j] = _best_index_int8(values, idv * xv[j])
    return scale, None, None, L


def iq4_xs(x: np.ndarray, quant_weights: np.ndarray | None = None) -> bytes:
    """IQ4_XS: blocks of 256 via quantize_row_iq4_nl_impl(256, 32, ntry 7)."""
    arr = np.asarray(x, dtype=np.float32)
    qw = None if quant_weights is None else np.asarray(quant_weights, dtype=np.float64)
    out_blocks = []
    for start in range(0, arr.size, 256):
        d, scales_h, scales_l, L = _iq4_nl_impl(256, 32, arr[start:start + 256],
                                                None if qw is None else qw[start:start + 256], 7)
        out = np.zeros(136, dtype=np.uint8)
        out[0:2] = np.asarray(_f16le(d))
        out[2:4] = np.array([np.uint16(scales_h[0])], dtype=np.uint16).view(np.uint8)
        out[4:8] = scales_l
        for i in range(8):
            for j in range(16):
                out[8 + 16 * i + j] = L[32 * i + j] | (L[32 * i + 16 + j] << 4)
        out_blocks.append(out)
    return np.concatenate(out_blocks).tobytes() if out_blocks else b""

# ---- dequantizers (dequantize_row_*) ----------------------------------------

def _blocks(data, type_size):
    arr = np.frombuffer(data, dtype=np.uint8)
    if arr.size % type_size:
        raise ValueError(f"length {arr.size} is not a multiple of block size {type_size}")
    return arr.reshape(-1, type_size)


def dequant_q1_0(data: bytes) -> np.ndarray:
    b = _blocks(data, 18)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    bits = ((b[:, 2:, None] >> np.arange(8, dtype=np.uint8)[None, None, :]) & 1)
    vals = np.where(bits.astype(bool), d[:, None, None], -d[:, None, None])
    return vals.reshape(-1)


def dequant_q2_0(data: bytes) -> np.ndarray:
    b = _blocks(data, 18)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    codes = ((b[:, 2:, None] >> (np.arange(4, dtype=np.uint8)[None, None, :] * 2)) & 3).astype(np.int32)
    return ((codes - 1).reshape(-1) * np.repeat(d, 64))


def dequant_q4_0(data: bytes) -> np.ndarray:
    b = _blocks(data, 18)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    lo = (b[:, 2:] & 0xF).astype(np.int32) - 8
    hi = (b[:, 2:] >> 4).astype(np.int32) - 8
    out = np.empty((b.shape[0], 32), dtype=np.float32)
    out[:, :16] = lo * d[:, None]
    out[:, 16:] = hi * d[:, None]
    return out.reshape(-1)


def dequant_q4_1(data: bytes) -> np.ndarray:
    b = _blocks(data, 20)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    m = b[:, 2:4].view(np.float16)[:, 0].astype(np.float32)
    lo = (b[:, 4:] & 0xF).astype(np.float32)
    hi = (b[:, 4:] >> 4).astype(np.float32)
    out = np.empty((b.shape[0], 32), dtype=np.float32)
    out[:, :16] = lo * d[:, None] + m[:, None]
    out[:, 16:] = hi * d[:, None] + m[:, None]
    return out.reshape(-1)


def _dequant_q5(x, with_min):
    if with_min:
        b = _blocks(x, 24)
        d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
        m = b[:, 2:4].view(np.float16)[:, 0].astype(np.float32)
        qh = b[:, 4:8].view(np.uint32)[:, 0]
        qs = b[:, 8:]
    else:
        b = _blocks(x, 22)
        d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
        m = np.zeros_like(d)
        qh = b[:, 2:6].view(np.uint32)[:, 0]
        qs = b[:, 6:]
    hi_bit = (((qh[:, None] >> np.arange(32)) & 1) << 4).astype(np.uint8)
    lo = (qs & 0xF) | hi_bit[:, :16]
    hi = (qs >> 4) | hi_bit[:, 16:]
    out = np.empty((b.shape[0], 32), dtype=np.float32)
    if with_min:
        out[:, :16] = lo.astype(np.float32) * d[:, None] + m[:, None]
        out[:, 16:] = hi.astype(np.float32) * d[:, None] + m[:, None]
    else:
        out[:, :16] = (lo.astype(np.int32) - 16) * d[:, None]
        out[:, 16:] = (hi.astype(np.int32) - 16) * d[:, None]
    return out.reshape(-1)


def dequant_q5_0(data: bytes) -> np.ndarray:
    return _dequant_q5(data, with_min=False)


def dequant_q5_1(data: bytes) -> np.ndarray:
    return _dequant_q5(data, with_min=True)


def dequant_q8_0(data: bytes) -> np.ndarray:
    b = _blocks(data, 34)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    return (b[:, 2:].view(np.int8).astype(np.float32) * d[:, None]).reshape(-1)


def dequant_q8_k(data: bytes) -> np.ndarray:
    b = _blocks(data, 292)
    d = b[:, :4].view(np.float32)[:, 0]
    return (b[:, 4:260].view(np.int8).astype(np.float32) * d[:, None]).reshape(-1)


def dequant_q2_k(data: bytes) -> np.ndarray:
    b = _blocks(data, 84)
    d = b[:, 16:18].view(np.float16)[:, 0].astype(np.float32)
    dmin = b[:, 18:20].view(np.float16)[:, 0].astype(np.float32)
    scales = b[:, :16]
    qs = b[:, 20:]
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


def dequant_q6_k(data: bytes) -> np.ndarray:
    b = _blocks(data, 210)
    d = b[:, 208:210].view(np.float16)[:, 0].astype(np.float32)
    ql = b[:, :128]
    qh = b[:, 128:192]
    sc = b[:, 192:208].view(np.int8).astype(np.float32)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for n0 in (0, 128):
        ql0 = (n0 // 128) * 64; qh0 = (n0 // 128) * 32; sc0 = (n0 // 128) * 8
        for l in range(32):
            is_ = l // 16
            q1 = ((ql[:, ql0 + l] & 0xF) | (((qh[:, qh0 + l] >> 0) & 3) << 4)).astype(np.float32) - 32.0
            q2 = ((ql[:, ql0 + l + 32] & 0xF) | (((qh[:, qh0 + l] >> 2) & 3) << 4)).astype(np.float32) - 32.0
            q3 = ((ql[:, ql0 + l] >> 4) | (((qh[:, qh0 + l] >> 4) & 3) << 4)).astype(np.float32) - 32.0
            q4 = ((ql[:, ql0 + l + 32] >> 4) | (((qh[:, qh0 + l] >> 6) & 3) << 4)).astype(np.float32) - 32.0
            out[:, n0 + l] = d * sc[:, sc0 + is_] * q1
            out[:, n0 + 32 + l] = d * sc[:, sc0 + is_ + 2] * q2
            out[:, n0 + 64 + l] = d * sc[:, sc0 + is_ + 4] * q3
            out[:, n0 + 96 + l] = d * sc[:, sc0 + is_ + 6] * q4
    return out.reshape(-1)


def dequant_tq1_0(data: bytes) -> np.ndarray:
    b = _blocks(data, 54)
    d = b[:, 52:54].view(np.float16)[:, 0].astype(np.float32)
    pow3 = [1, 3, 9, 27, 81]
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    pos = 0
    for chunk in (b[:, :32], b[:, 32:48]):
        for n in range(5):
            xi = ((chunk.astype(np.uint16) * np.uint16(pow3[n])).astype(np.uint8).astype(np.uint16) * np.uint16(3) >> np.uint16(8)).astype(np.float32) - 1.0
            out[:, pos:pos + chunk.shape[1]] = xi * d[:, None]
            pos += chunk.shape[1]
    for n in range(4):
        xi = ((b[:, 48:52].astype(np.uint16) * np.uint16(pow3[n])).astype(np.uint8).astype(np.uint16) * np.uint16(3) >> np.uint16(8)).astype(np.float32) - 1.0
        out[:, pos:pos + 4] = xi * d[:, None]
        pos += 4
    return out.reshape(-1)


def dequant_tq2_0(data: bytes) -> np.ndarray:
    b = _blocks(data, 66)
    d = b[:, 64:66].view(np.float16)[:, 0].astype(np.float32)
    qs = b[:, :64].reshape(-1, 2, 32)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    pos = 0
    for chunk in range(2):
        for l in range(4):
            codes = ((qs[:, chunk] >> (2 * l)) & 3).astype(np.float32) - 1.0
            out[:, pos:pos + 32] = codes * d[:, None]
            pos += 32
    return out.reshape(-1)


def _iq_grid_bytes(name):
    from iq_grids_data import (kgrid_1bit_2048, kgrid_2bit_1024, kgrid_2bit_256,
                               kgrid_2bit_512, kgrid_256, kgrid_512)  # noqa: F401
    return None


def _dequant_iq2_xxs(data):
    b = _blocks(data, 66)
    grid = np.array([[2 * ((kgrid_2bit_256[k] >> (2 * i)) & 3) + 1 for i in range(8)] for k in range(256)],
                    dtype=np.int8)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    qs32 = b[:, 2:].view(np.uint32).reshape(-1, 8, 4)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for ib32 in range(8):
        aux = qs32[:, ib32]
        db = d * (0.5 + ((aux[:, 1] >> np.uint32(28)).astype(np.float32))) * np.float32(0.25)
        for l in range(4):
            idx = np.ascontiguousarray(aux[:, 0]).view(np.uint8).reshape(-1, 4)[:, l]
            signs = _KSIGNS_IQ2XS[((aux[:, 1] >> np.uint32(7 * l)) & np.uint32(127)).astype(int)]
            vals = grid[idx].astype(np.float32) * np.where((signs[:, None] & _KMASK_IQ2XS[None, :]).astype(bool), -1.0, 1.0)
            out[:, 32 * ib32 + 8 * l:32 * ib32 + 8 * l + 8] = db[:, None] * vals
    return out.reshape(-1)


def dequant_iq2_xxs(data: bytes) -> np.ndarray:
    from iq_grids_data import iq2xxs_grid
    b = _blocks(data, 66)
    grid = np.array(iq2xxs_grid, dtype=np.float32)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    qs32 = b[:, 2:66].reshape(-1, 8, 8).view(np.uint32)[:, :, :4]
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for ib32 in range(8):
        aux = qs32[:, ib32]
        db = d * (np.float32(0.5) + (aux[:, 1] >> np.uint32(28)).astype(np.float32)) * np.float32(0.25)
        for l in range(4):
            idx = np.ascontiguousarray(aux[:, 0]).view(np.uint8).reshape(-1, 4)[:, l]
            signs = _KSIGNS_IQ2XS[((aux[:, 1] >> np.uint32(7 * l)) & np.uint32(127)).astype(int)]
            vals = grid[idx].astype(np.float32) * np.where((signs[:, None] & _KMASK_IQ2XS[None, :]).astype(bool), np.float32(-1.0), np.float32(1.0))
            out[:, 32 * ib32 + 8 * l:32 * ib32 + 8 * l + 8] = db[:, None] * vals
    return out.reshape(-1)


def _dequant_iq2_generic(data, *, type_size, grid_table, with_signs, grid_bits, scale_offset):
    from iq_grids_data import iq2xs_grid, iq2s_grid
    grid = np.array(iq2xs_grid if grid_bits == 512 else iq2s_grid, dtype=np.float32)
    b = _blocks(data, type_size)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    if with_signs:  # iq2_s: d, qs[64] (indices[32] + signs[32]), qh[8], scales[8]
        qs = b[:, 2:34]; signs = b[:, 34:66]; qh = b[:, 66:74]; scales = b[:, 74:82]
        for ib32 in range(8):
            db = [d * (np.float32(0.5) + (scales[:, ib32] & 15).astype(np.float32)) * np.float32(0.25),
                  d * (np.float32(0.5) + (scales[:, ib32] >> 4).astype(np.float32)) * np.float32(0.25)]
            for l in range(4):
                gi = qs[:, 4 * ib32 + l].astype(int) | ((qh[:, ib32].astype(int) << (8 - 2 * l)) & 0x300)
                sgn = _KSIGNS_IQ2XS[np.minimum(signs[:, 4 * ib32 + l].astype(int), 127)] if False else None
                vals = grid[gi].astype(np.float32)
                # signs byte is raw (0..255); dequant uses ksigns_iq2xs[signs[l] & 127]? C: signs[l] & kmask
                mask = (signs[:, 4 * ib32 + l][:, None] & _KMASK_IQ2XS[None, :]).astype(bool)
                out[:, 32 * ib32 + 8 * l:32 * ib32 + 8 * l + 8] = db[l // 2][:, None] * vals * np.where(mask, np.float32(-1.0), np.float32(1.0))
    else:  # iq2_xs: d(2) qs[32] uint16, scales[8]
        qs16 = b[:, 2:66].view(np.uint16).reshape(-1, 32)
        scales = b[:, 66:74]
        for ib32 in range(8):
            db = [d * (np.float32(0.5) + (scales[:, ib32] & 15).astype(np.float32)) * np.float32(0.25),
                  d * (np.float32(0.5) + (scales[:, ib32] >> 4).astype(np.float32)) * np.float32(0.25)]
            for l in range(4):
                gi = (qs16[:, 4 * ib32 + l] & np.uint16(511)).astype(int)
                signs = _KSIGNS_IQ2XS[(qs16[:, 4 * ib32 + l] >> np.uint16(9)).astype(int)]
                vals = grid[gi].astype(np.float32) * np.where((signs[:, None] & _KMASK_IQ2XS[None, :]).astype(bool), np.float32(-1.0), np.float32(1.0))
                out[:, 32 * ib32 + 8 * l:32 * ib32 + 8 * l + 8] = db[l // 2][:, None] * vals
    return out.reshape(-1)


def dequant_iq2_xs(data: bytes) -> np.ndarray:
    return _dequant_iq2_generic(data, type_size=74, grid_table=None, with_signs=False, grid_bits=512, scale_offset=66)


def dequant_iq2_s(data: bytes) -> np.ndarray:
    return _dequant_iq2_generic(data, type_size=82, grid_table=None, with_signs=True, grid_bits=1024, scale_offset=106)


def _dequant_iq3_generic(data, *, type_size, grid_table, kind):
    b = _blocks(data, type_size)
    grid = np.array(grid_table, dtype=np.float32)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    if kind == 'xxs':
        qs = b[:, 2:66]
        ss = b[:, 66:98].view(np.uint32).reshape(-1, 8)
        for ib32 in range(8):
            db = d * (np.float32(0.5) + (ss[:, ib32] >> np.uint32(28)).astype(np.float32)) * np.float32(0.5)
            for l in range(4):
                signs = _KSIGNS_IQ2XS[((ss[:, ib32] >> np.uint32(7 * l)) & np.uint32(127)).astype(int)]
                g1 = grid[qs[:, 8 * ib32 + 2 * l]].astype(np.float32)
                g2 = grid[qs[:, 8 * ib32 + 2 * l + 1]].astype(np.float32)
                out[:, 32 * ib32 + 8 * l:32 * ib32 + 8 * l + 4] = db[:, None] * g1 * np.where((signs[:, None] & _KMASK_IQ2XS[None, :4]).astype(bool), np.float32(-1.0), np.float32(1.0))
                out[:, 32 * ib32 + 8 * l + 4:32 * ib32 + 8 * l + 8] = db[:, None] * g2 * np.where((signs[:, None] & _KMASK_IQ2XS[None, 4:]).astype(bool), np.float32(-1.0), np.float32(1.0))
    else:
        qs = b[:, 2:66]; qh = b[:, 66:74]; signs = b[:, 74:106]; scales = b[:, 106:110]
        for ib32 in range(0, 8, 2):
            db1 = d * (np.float32(1.0) + np.float32(2.0) * (scales[:, ib32 // 2] & 15).astype(np.float32))
            db2 = d * (np.float32(1.0) + np.float32(2.0) * (scales[:, ib32 // 2] >> 4).astype(np.float32))
            for l in range(4):
                g1 = grid[qs[:, 8 * ib32 + 2 * l].astype(int) | ((qh[:, ib32].astype(int) << (8 - 2 * l)) & 256)].astype(np.float32)
                g2 = grid[qs[:, 8 * ib32 + 2 * l + 1].astype(int) | ((qh[:, ib32].astype(int) << (7 - 2 * l)) & 256)].astype(np.float32)
                mask = (signs[:, 4 * ib32 + l][:, None] & _KMASK_IQ2XS[None, :4]).astype(bool)
                out[:, 32 * ib32 + 8 * l:32 * ib32 + 8 * l + 4] = db1[:, None] * g1 * np.where(mask, np.float32(-1.0), np.float32(1.0))
                mask2 = (signs[:, 4 * ib32 + l][:, None] & _KMASK_IQ2XS[None, 4:]).astype(bool)
                out[:, 32 * ib32 + 8 * l + 4:32 * ib32 + 8 * l + 8] = db1[:, None] * g2 * np.where(mask2, np.float32(-1.0), np.float32(1.0))
            for l in range(4):
                g1 = grid[qs[:, 8 * ib32 + 8 + 2 * l].astype(int) | ((qh[:, ib32 + 1].astype(int) << (8 - 2 * l)) & 256)].astype(np.float32)
                g2 = grid[qs[:, 8 * ib32 + 8 + 2 * l + 1].astype(int) | ((qh[:, ib32 + 1].astype(int) << (7 - 2 * l)) & 256)].astype(np.float32)
                mask = (signs[:, 4 * ib32 + 4 + l][:, None] & _KMASK_IQ2XS[None, :4]).astype(bool)
                out[:, 32 * ib32 + 32 + 8 * l:32 * ib32 + 32 + 8 * l + 4] = db2[:, None] * g1 * np.where(mask, np.float32(-1.0), np.float32(1.0))
                mask2 = (signs[:, 4 * ib32 + 4 + l][:, None] & _KMASK_IQ2XS[None, 4:]).astype(bool)
                out[:, 32 * ib32 + 32 + 8 * l + 4:32 * ib32 + 32 + 8 * l + 8] = db2[:, None] * g2 * np.where(mask2, np.float32(-1.0), np.float32(1.0))
    return out.reshape(-1)


def dequant_iq3_xxs(data: bytes) -> np.ndarray:
    from iq_grids_data import iq3xxs_grid
    return _dequant_iq3_generic(data, type_size=98, grid_table=iq3xxs_grid, kind='xxs')


def dequant_iq3_s(data: bytes) -> np.ndarray:
    from iq_grids_data import iq3s_grid
    return _dequant_iq3_generic(data, type_size=110, grid_table=iq3s_grid, kind='s')


def dequant_iq1_s(data: bytes) -> np.ndarray:
    from iq_grids_data import iq1s_grid
    grid = np.array(iq1s_grid, dtype=np.float32)
    b = _blocks(data, 50)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    qs = b[:, 2:34]
    qh = b[:, 34:50].view(np.uint16).reshape(-1, 8)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for ib in range(8):
        dl = d * (np.float32(2.0) * ((qh[:, ib] >> np.uint16(12)) & np.uint16(7)).astype(np.float32) + np.float32(1.0))
        delta = np.where((qh[:, ib] & np.uint16(0x8000)).astype(bool), np.float32(-_IQ1S_DELTA), np.float32(_IQ1S_DELTA))
        for l in range(4):
            gi = qs[:, 4 * ib + l].astype(int) | (((qh[:, ib] >> np.uint16(3 * l)) & np.uint16(7)).astype(int) << 8)
            out[:, 32 * ib + 8 * l:32 * ib + 8 * l + 8] = dl[:, None] * (grid[gi].astype(np.float32) + delta[:, None])
    return out.reshape(-1)


def dequant_iq1_m(data: bytes) -> np.ndarray:
    from iq_grids_data import iq1s_grid
    grid = np.array(iq1s_grid, dtype=np.float32)
    b = _blocks(data, 56)
    sc16 = b[:, 48:56].view(np.uint16).reshape(-1, 4)
    packed = ((sc16[:, 0] >> np.uint16(12)) | ((sc16[:, 1] >> np.uint16(8)) & np.uint16(0xF0))
              | ((sc16[:, 2] >> np.uint16(4)) & np.uint16(0xF00)) | (sc16[:, 3] & np.uint16(0xF000)))
    d = packed.view(np.float16).astype(np.float32)
    qs = b[:, :32]; qh = b[:, 32:48]
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for ib in range(8):
        dl1 = d * (np.float32(2.0) * ((sc16[:, ib // 2] >> np.uint16(6 * (ib % 2))) & np.uint16(7)).astype(np.float32) + np.float32(1.0))
        dl2 = d * (np.float32(2.0) * ((sc16[:, ib // 2] >> np.uint16(6 * (ib % 2) + 3)) & np.uint16(7)).astype(np.float32) + np.float32(1.0))
        idx = [qs[:, 4 * ib].astype(int) | ((qh[:, 2 * ib].astype(int) << 8) & 0x700),
               qs[:, 4 * ib + 1].astype(int) | ((qh[:, 2 * ib].astype(int) << 4) & 0x700),
               qs[:, 4 * ib + 2].astype(int) | ((qh[:, 2 * ib + 1].astype(int) << 8) & 0x700),
               qs[:, 4 * ib + 3].astype(int) | ((qh[:, 2 * ib + 1].astype(int) << 4) & 0x700)]
        deltas = [np.where((qh[:, 2 * ib] & np.uint8(0x08)).astype(bool), np.float32(-_IQ1S_DELTA), np.float32(_IQ1S_DELTA)),
                  np.where((qh[:, 2 * ib] & np.uint8(0x80)).astype(bool), np.float32(-_IQ1S_DELTA), np.float32(_IQ1S_DELTA)),
                  np.where((qh[:, 2 * ib + 1] & np.uint8(0x08)).astype(bool), np.float32(-_IQ1S_DELTA), np.float32(_IQ1S_DELTA)),
                  np.where((qh[:, 2 * ib + 1] & np.uint8(0x80)).astype(bool), np.float32(-_IQ1S_DELTA), np.float32(_IQ1S_DELTA))]
        for l in range(2):
            out[:, 32 * ib + 8 * l:32 * ib + 8 * l + 8] = dl1[:, None] * (grid[idx[l]].astype(np.float32) + deltas[l][:, None])
        for l in range(2, 4):
            out[:, 32 * ib + 8 * l:32 * ib + 8 * l + 8] = dl2[:, None] * (grid[idx[l]].astype(np.float32) + deltas[l][:, None])
    return out.reshape(-1)


def dequant_iq4_nl(data: bytes) -> np.ndarray:
    b = _blocks(data, 18)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    out = np.empty((b.shape[0], 32), dtype=np.float32)
    out[:, :16] = IQ4_NL_TABLE[b[:, 2:] & 0xF].astype(np.float32) * d[:, None]
    out[:, 16:] = IQ4_NL_TABLE[b[:, 2:] >> 4].astype(np.float32) * d[:, None]
    return out.reshape(-1)


def dequant_iq4_xs(data: bytes) -> np.ndarray:
    b = _blocks(data, 136)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    scales_h = b[:, 2:4].view(np.uint16)[:, 0]
    scales_l = b[:, 4:8]
    qs = b[:, 8:]
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for ib in range(8):
        ls = ((scales_l[:, ib // 2] >> np.uint8(4 * (ib % 2))) & np.uint8(0xF)).astype(int) \
            | (((scales_h >> np.uint16(2 * ib)) & np.uint16(3)).astype(int) << 4)
        dl = d * (ls.astype(np.float32) - np.float32(32.0))
        out[:, 32 * ib:32 * ib + 16] = IQ4_NL_TABLE[qs[:, 16 * ib:16 * ib + 16] & 0xF].astype(np.float32) * dl[:, None]
        out[:, 32 * ib + 16:32 * ib + 32] = IQ4_NL_TABLE[qs[:, 16 * ib:16 * ib + 16] >> 4].astype(np.float32) * dl[:, None]
    return out.reshape(-1)


# BLOCK_INFO: name -> (ggml_type id, block_size, type_size), from ggml-common.h
# at the pin.
BLOCK_INFO = {
    'Q1_0': (1, 128, 18), 'Q2_0': (42, 64, 18), 'Q4_0': (2, 32, 18),
    'Q4_1': (3, 32, 20), 'Q5_0': (4, 32, 22), 'Q5_1': (5, 32, 24),
    'Q8_0': (8, 32, 34), 'Q2_K': (10, 256, 84), 'Q3_K': (11, 256, 110),
    'Q4_K': (12, 256, 144), 'Q5_K': (13, 256, 176), 'Q6_K': (14, 256, 210),
    'Q8_K': (15, 256, 292), 'IQ2_XXS': (16, 256, 66), 'IQ2_XS': (17, 256, 74),
    'IQ3_XXS': (18, 256, 98), 'IQ1_S': (19, 256, 50), 'IQ4_NL': (20, 32, 18),
    'IQ3_S': (21, 256, 110), 'IQ2_S': (22, 256, 82), 'IQ4_XS': (23, 256, 136),
    'IQ1_M': (29, 256, 56), 'TQ1_0': (34, 256, 54), 'TQ2_0': (35, 256, 66),
}

_QUANTIZERS = {
    'Q1_0': q1_0, 'Q2_0': q2_0, 'Q4_0': q4_0, 'Q4_1': q4_1, 'Q5_0': q5_0,
    'Q5_1': q5_1, 'Q8_0': q8_0, 'Q2_K': q2_k, 'Q3_K': q3_k, 'Q4_K': q4_k,
    'Q5_K': q5_k, 'Q6_K': q6_k, 'Q8_K': q8_k, 'IQ2_XXS': iq2_xxs, 'IQ2_XS': iq2_xs,
    'IQ3_XXS': iq3_xxs, 'IQ1_S': iq1_s, 'IQ4_NL': iq4_nl, 'IQ3_S': iq3_s,
    'IQ2_S': iq2_s, 'IQ4_XS': iq4_xs, 'IQ1_M': iq1_m, 'TQ1_0': tq1_0, 'TQ2_0': tq2_0,
}
_DEQUANTIZERS = {
    'Q1_0': dequant_q1_0, 'Q2_0': dequant_q2_0, 'Q4_0': dequant_q4_0,
    'Q4_1': dequant_q4_1, 'Q5_0': dequant_q5_0, 'Q5_1': dequant_q5_1,
    'Q8_0': dequant_q8_0, 'Q2_K': dequant_q2_k, 'Q3_K': dequant_q3_k,
    'Q4_K': dequant_q4_k, 'Q5_K': dequant_q5_k, 'Q6_K': dequant_q6_k,
    'Q8_K': dequant_q8_k, 'IQ2_XXS': dequant_iq2_xxs, 'IQ2_XS': dequant_iq2_xs,
    'IQ3_XXS': dequant_iq3_xxs, 'IQ1_S': dequant_iq1_s, 'IQ4_NL': dequant_iq4_nl,
    'IQ3_S': dequant_iq3_s, 'IQ2_S': dequant_iq2_s, 'IQ4_XS': dequant_iq4_xs,
    'IQ1_M': dequant_iq1_m, 'TQ1_0': dequant_tq1_0, 'TQ2_0': dequant_tq2_0,
}


def quantize(x: np.ndarray, name: str, **kwargs) -> bytes:
    """Quantize a flat float32 array with the named raw block type."""
    if name not in _QUANTIZERS:
        raise ValueError(f"unknown quantization type {name!r}; expected one of {sorted(_QUANTIZERS)}")
    arr = np.asarray(x, dtype=np.float32)
    block_size = BLOCK_INFO[name][1]
    if arr.size % block_size:
        raise ValueError(f"{name} needs a multiple of {block_size} values, got {arr.size}")
    out = _QUANTIZERS[name](arr, **kwargs)
    return out.tobytes() if isinstance(out, np.ndarray) else out


def dequantize(data: bytes, name: str) -> np.ndarray:
    """Dequantize bytes of the named raw block type to float32."""
    if name not in _DEQUANTIZERS:
        raise ValueError(f"unknown quantization type {name!r}; expected one of {sorted(_DEQUANTIZERS)}")
    return _DEQUANTIZERS[name](data)
