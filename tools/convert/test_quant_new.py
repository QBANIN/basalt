"""Round-trip tests for quant_new.py codecs (ggml-quants.c @ pin 3cf03257)."""

import numpy as np
import pytest

from quant_new import (
    dequantize_q1_0, dequantize_q2_k, dequantize_q3_k, dequantize_q4_0,
    dequantize_q4_1, dequantize_q4_k, dequantize_q5_0, dequantize_q5_1,
    dequantize_q5_k, dequantize_q8_k, dequantize_tq1_0, dequantize_tq2_0,
    q1_0, q2_k, q3_k, q4_0, q4_1, q4_k, q5_0, q5_1, q5_k_ref, q8_k,
    tq1_0, tq2_0,
)

CASES = [
    ("Q1_0", q1_0, dequantize_q1_0, 128, 18),
    ("Q4_0", q4_0, dequantize_q4_0, 32, 18),
    ("Q4_1", q4_1, dequantize_q4_1, 32, 20),
    ("Q5_0", q5_0, dequantize_q5_0, 32, 22),
    ("Q5_1", q5_1, dequantize_q5_1, 32, 24),
    ("Q8_K", q8_k, dequantize_q8_k, 256, 292),
    ("Q2_K", q2_k, dequantize_q2_k, 256, 84),
    ("Q3_K", q3_k, dequantize_q3_k, 256, 110),
    ("Q4_K", q4_k, dequantize_q4_k, 256, 144),
    ("Q5_K", q5_k_ref, dequantize_q5_k, 256, 176),
    ("TQ1_0", tq1_0, dequantize_tq1_0, 256, 54),
    ("TQ2_0", tq2_0, dequantize_tq2_0, 256, 66),
]

rng = np.random.default_rng(42)


@pytest.mark.parametrize("name,quant,dequant,block,bytes_per_block", CASES)
def test_roundtrip(name, quant, dequant, block, bytes_per_block):
    x = rng.standard_normal(2 * block).astype(np.float32)
    packed = quant(x)
    assert len(packed) == 2 * bytes_per_block
    y = dequant(packed)
    assert y.shape == x.shape
    assert np.isfinite(y).all()
    assert np.abs(y - x).max() < 3.0, name


@pytest.mark.parametrize("name,quant,dequant,block,bytes_per_block", CASES)
def test_zero_block(name, quant, dequant, block, bytes_per_block):
    z = np.zeros(block, dtype=np.float32)
    y = dequant(quant(z))
    assert np.isfinite(y).all()
    assert np.abs(y).max() == 0.0, name


@pytest.mark.parametrize("name,quant,dequant,block,bytes_per_block", CASES)
def test_bad_length(name, quant, dequant, block, bytes_per_block):
    with pytest.raises(ValueError):
        quant(np.zeros(block - 1, dtype=np.float32))
