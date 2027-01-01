"""Type registry and quantize/dequantize dispatch — transcribed from ggml/src/ggml-quants.c @ llama.cpp pin 3cf03257."""

from __future__ import annotations

import numpy as np
from . import iq1, iq2, iq3, kquants, legacy, tq  # noqa: F401
from .common import _blocks  # noqa: F401
from .legacy import (dequant_q1_0, dequant_q2_0, dequant_q4_0, dequant_q4_1, dequant_q5_0,
                     dequant_q5_1)
from .iq1 import dequant_iq4_nl
from .tq import dequant_tq1_0, dequant_tq2_0, tq1_0, tq2_0
# Byte-exact (float32, ggml-quants.c @ pin) quantizers live in the flat
# quant_k / quant_iq / quant_legacy modules; the quant/ package only keeps
# the registry, the TQ pair and the legacy dequantizers.
from quant_dequant import (dequant_iq1_m, dequant_iq1_s, dequant_iq2_s, dequant_iq2_xs,
                           dequant_iq2_xxs, dequant_iq3_s, dequant_iq3_xxs)
from quant_iq import (_iq1_m_impl as iq1_m, _iq1_s_impl as iq1_s, _iq2_s_impl as iq2_s,
                      _iq2_xs_impl as iq2_xs, _iq2_xxs_impl as iq2_xxs,
                      _iq3_s_impl as iq3_s, _iq3_xxs_impl as iq3_xxs, dequant_iq4_xs, iq4_xs)
from quant_k import dequant_q2_k, dequant_q3_k, dequant_q4_k, dequant_q5_k, dequant_q8_k
from quant_k import q2_k, q3_k, q4_k, q8_k, q5_k_ref as q5_k
from quant_legacy import q1_0, q4_0, q4_1, q5_0, q5_1
# The original fast Q2_0/Q8_0/IQ4_NL/Q5_K/Q6_K paths stay in quant_codecs.py;
# the shim imports this package only after defining them.
from quant_codecs import iq4_nl, q2_0, q5_k, q6_k, q8_0


def dequant_q8_0(data: bytes) -> np.ndarray:
    b = _blocks(data, 34)
    d = b[:, :2].view(np.float16)[:, 0].astype(np.float32)
    return (b[:, 2:].view(np.int8).astype(np.float32) * d[:, None]).reshape(-1)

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

BLOCK_INFO = {
    'Q1_0': (41, 128, 18), 'Q2_0': (42, 64, 18), 'Q4_0': (2, 32, 18),
    'Q4_1': (3, 32, 20), 'Q5_0': (6, 32, 22), 'Q5_1': (7, 32, 24),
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
