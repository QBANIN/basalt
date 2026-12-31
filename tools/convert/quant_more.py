"""Quantizers missing from quant_codecs.py, transcribed from ggml/src/ggml-quants.c
at llama.cpp pin 3cf03257f219afbe7334045ff7c6a06ac68c627d.

Implementation lives in quant_legacy.py / quant_k.py / quant_tq.py / quant_iq.py
(shared helpers in quant_common.py, dequantizers in quant_dequant.py); this
module re-exports the public API unchanged. Without an importance matrix the
``*_ref`` / NULL-weight paths are used, except IQ2_XXS/IQ2_XS/IQ1_S which ggml
only quantizes with weights: they default to all ones, i.e. the imatrix-less
``llama-quantize`` behaviour. Codebooks/grids are in quant_tables.py
(generated verbatim from the pin). All arithmetic is float32, matching C;
``nearest_int`` is ggml's round-half-away-from-zero.
"""
from __future__ import annotations

from quant_common import F, _EPS, _blocks, _f16, _h2, _ni, _ni1  # noqa: F401
from quant_legacy import q1_0, q4_0, q4_1, q5_0, q5_1  # noqa: F401
from quant_k import (dequant_q2_k, dequant_q3_k, dequant_q4_k, dequant_q5_k,  # noqa: F401
                     dequant_q8_k, q2_k, q3_k, q4_k, q5_k_ref, q8_k)
from quant_tq import dequant_tq1_0, dequant_tq2_0, tq1_0, tq2_0  # noqa: F401
from quant_iq import (_iq1_m_impl, _iq1_s_impl, _iq2_s_impl, _iq2_xs_impl,  # noqa: F401
                      _iq2_xxs_impl, _iq3_s_impl, _iq3_xxs_impl, dequant_iq4_xs,
                      iq4_xs)
from quant_dequant import (dequant_iq1_m, dequant_iq1_s, dequant_iq2_s,  # noqa: F401
                           dequant_iq2_xs, dequant_iq2_xxs, dequant_iq3_s,
                           dequant_iq3_xxs)

iq2_xxs = _iq2_xxs_impl
iq2_xs = _iq2_xs_impl
iq2_s = _iq2_s_impl
iq3_xxs = _iq3_xxs_impl
iq3_s = _iq3_s_impl
iq1_s = _iq1_s_impl
iq1_m = _iq1_m_impl

QUANTIZERS = {
    "Q1_0": q1_0, "Q4_0": q4_0, "Q4_1": q4_1, "Q5_0": q5_0, "Q5_1": q5_1,
    "Q2_K": q2_k, "Q3_K": q3_k, "Q4_K": q4_k, "Q5_K": q5_k_ref, "Q8_K": q8_k,
    "TQ1_0": tq1_0, "TQ2_0": tq2_0, "IQ4_XS": iq4_xs,
    "IQ1_S": iq1_s, "IQ1_M": iq1_m, "IQ2_XXS": iq2_xxs, "IQ2_XS": iq2_xs,
    "IQ2_S": iq2_s, "IQ3_XXS": iq3_xxs, "IQ3_S": iq3_s,
}
DEQUANTIZERS = {
    "Q2_K": dequant_q2_k, "Q3_K": dequant_q3_k, "Q4_K": dequant_q4_k,
    "Q5_K": dequant_q5_k, "Q8_K": dequant_q8_k, "TQ1_0": dequant_tq1_0,
    "TQ2_0": dequant_tq2_0, "IQ4_XS": dequant_iq4_xs,
    "IQ1_S": dequant_iq1_s, "IQ1_M": dequant_iq1_m, "IQ2_XXS": dequant_iq2_xxs,
    "IQ2_XS": dequant_iq2_xs, "IQ2_S": dequant_iq2_s, "IQ3_XXS": dequant_iq3_xxs,
    "IQ3_S": dequant_iq3_s,
}
