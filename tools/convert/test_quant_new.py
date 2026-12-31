"""Round-trip tests for quant_new.py codecs (ggml-quants.c @ pin 3cf03257)."""

import numpy as np
import unittest

from quant_new import (
    dequantize_q1_0, dequantize_q2_k, dequantize_q3_k, dequantize_q4_0,
    dequantize_q4_1, dequantize_q4_k, dequantize_q5_0, dequantize_q5_1,
    dequantize_iq1_m, dequantize_iq1_s, dequantize_iq2_s, dequantize_iq2_xs,
    dequantize_iq2_xxs, dequantize_iq3_s, dequantize_iq3_xxs, dequantize_iq4_nl,
    dequantize_iq4_xs, dequantize_ptq1_0,
    dequantize_q5_k, dequantize_q8_k, dequantize_tq1_0, dequantize_tq2_0,
    iq1_m, iq1_s, iq2_s, iq2_xs, iq2_xxs, iq3_s, iq3_xxs, iq4_nl_ref, iq4_xs,
    ptq1_0,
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
    ("IQ2_XXS", iq2_xxs, dequantize_iq2_xxs, 256, 66),
    ("IQ2_XS", iq2_xs, dequantize_iq2_xs, 256, 74),
    ("IQ2_S", iq2_s, dequantize_iq2_s, 256, 82),
    ("IQ3_XXS", iq3_xxs, dequantize_iq3_xxs, 256, 98),
    ("IQ3_S", iq3_s, dequantize_iq3_s, 256, 110),
    ("IQ1_S", iq1_s, dequantize_iq1_s, 256, 50),
    ("IQ1_M", iq1_m, dequantize_iq1_m, 256, 56),
    ("IQ4_XS", iq4_xs, dequantize_iq4_xs, 256, 136),
    ("IQ4_NL", iq4_nl_ref, dequantize_iq4_nl, 32, 18),
    ("PTQ1_0", ptq1_0, dequantize_ptq1_0, 128, 28),
]

rng = np.random.default_rng(42)


class TestQuantNew(unittest.TestCase):
    def test_roundtrip(self):
        for name, quant, dequant, block, bytes_per_block in CASES:
            with self.subTest(name=name):
                x = rng.standard_normal(2 * block).astype(np.float32)
                packed = quant(x)
                self.assertEqual(len(packed), 2 * bytes_per_block)
                y = dequant(packed)
                self.assertEqual(y.shape, x.shape)
                self.assertTrue(np.isfinite(y).all())
                self.assertLess(np.abs(y - x).max(), 3.0)


    def test_zero_block(self):
        for name, quant, dequant, block, bytes_per_block in CASES:
            with self.subTest(name=name):
                z = np.zeros(block, dtype=np.float32)
                y = dequant(quant(z))
                self.assertTrue(np.isfinite(y).all())
                self.assertEqual(np.abs(y).max(), 0.0)


    def test_bad_length(self):
        for name, quant, dequant, block, bytes_per_block in CASES:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    quant(np.zeros(block - 1, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
