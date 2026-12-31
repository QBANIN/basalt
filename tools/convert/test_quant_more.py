"""Round-trip / size tests for the quantizers in quant_more.py and the
MOSTLY_* recipes, transcribed from ggml-quants.c @ 3cf03257. Reference
dequantizers live beside each quantizer so a test only proves that the pair
agrees; byte-exactness against llama-quantize is checked separately
(test_quant_crosscheck.py, skipped without the binary)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

import quant_more as qm  # noqa: E402
from quantize_recipes import Recipe  # noqa: E402

rng = np.random.default_rng(1234)
X256 = (rng.standard_normal(256) * 0.7).astype(np.float32)
X1024 = (rng.standard_normal(1024) * 0.7).astype(np.float32)

# name, quantizer, block size, block bytes, dequantizer (or None)
CASES = [
    ("Q1_0", qm.q1_0, 128, 18, None),
    ("Q4_0", qm.q4_0, 32, 18, None),
    ("Q4_1", qm.q4_1, 32, 20, None),
    ("Q5_0", qm.q5_0, 32, 22, None),
    ("Q5_1", qm.q5_1, 32, 24, None),
    ("Q2_K", qm.q2_k, 256, 84, qm.dequant_q2_k),
    ("Q3_K", qm.q3_k, 256, 110, qm.dequant_q3_k),
    ("Q4_K", qm.q4_k, 256, 144, qm.dequant_q4_k),
    ("Q5_K", qm.q5_k_ref, 256, 176, qm.dequant_q5_k),
    ("Q8_K", qm.q8_k, 256, 292, qm.dequant_q8_k),
    ("TQ1_0", qm.tq1_0, 256, 54, qm.dequant_tq1_0),
    ("TQ2_0", qm.tq2_0, 256, 66, qm.dequant_tq2_0),
    ("IQ4_XS", qm.iq4_xs, 256, 136, qm.dequant_iq4_xs),
    ("IQ2_XXS", qm.iq2_xxs, 256, 66, qm.dequant_iq2_xxs),
    ("IQ2_XS", qm.iq2_xs, 256, 74, qm.dequant_iq2_xs),
    ("IQ2_S", qm.iq2_s, 256, 82, qm.dequant_iq2_s),
    ("IQ3_XXS", qm.iq3_xxs, 256, 98, qm.dequant_iq3_xxs),
    ("IQ3_S", qm.iq3_s, 256, 110, qm.dequant_iq3_s),
    ("IQ1_S", qm.iq1_s, 256, 50, qm.dequant_iq1_s),
    ("IQ1_M", qm.iq1_m, 256, 56, qm.dequant_iq1_m),
]


@pytest.mark.parametrize("name,fn,bs,sz,dq", CASES)
def test_block_size(name, fn, bs, sz, dq):
    assert len(fn(np.zeros(bs, np.float32))) == sz
    assert len(fn(X1024)) == sz * (len(X1024) // bs)


@pytest.mark.parametrize("name,fn,bs,sz,dq", [c for c in CASES if c[4]])
def test_roundtrip(name, fn, bs, sz, dq):
    y = np.asarray(dq(fn(X1024))).reshape(-1)
    assert y.shape == X1024.shape
    assert np.isfinite(y).all()
    # looser than half a step for the coarse ternary/1.5-bpw types
    tol = 4.0 if name in ("IQ1_S", "IQ1_M") else (1.5 if name in ("TQ1_0", "TQ2_0") else (1.2 if name.startswith("IQ") else 0.8))
    assert np.abs(y - X1024).max() < tol, name


@pytest.mark.parametrize("name,fn,bs,sz,dq", CASES)
def test_zero_and_constant(name, fn, bs, sz, dq):
    assert len(fn(np.zeros(bs, np.float32))) == sz
    d = fn(np.full(bs, 0.5, np.float32))
    if dq:
        assert np.isfinite(np.asarray(dq(d))).all()


def test_dispatch_covers_every_case():
    assert set(qm.QUANTIZERS) == {c[0] for c in CASES}
    assert set(qm.DEQUANTIZERS) == {c[0] for c in CASES if c[4]}


def test_recipe_output_and_embd():
    r = Recipe("IQ3_XS", n_gqa=4, n_layers=32)
    assert r.type_for("output.weight") == "Q6_K"
    r = Recipe("Q4_K_M", n_gqa=4, n_layers=32)
    assert r.type_for("blk.0.attn_output.weight") == "Q4_K"
    assert r.type_for("blk.0.attn_v.weight") == "Q6_K"  # first attn_v: use_more_bits
    assert r.type_for("blk.0.attn_q.weight") == "Q4_K"


def test_recipe_iq3_xs_ffn_gate_up_middle_layers():
    r = Recipe("IQ3_XS", n_gqa=1, n_layers=32)
    assert r.type_for("blk.0.ffn_gate.weight") == "IQ3_S"
    for _ in range(3):
        assert r.type_for(f"blk.{_}.ffn_gate.weight") == "IQ3_S"
    assert r.type_for("blk.4.ffn_gate.weight") == "IQ3_XXS"
    assert r.type_for("blk.0.ffn_up.weight") == "IQ3_S"
    for _ in range(3):
        assert r.type_for("blk.1.ffn_up.weight") == "IQ3_S"
    assert r.type_for("blk.4.ffn_up.weight") == "IQ3_XXS"


def test_recipe_experts_keep_base_type():
    r = Recipe("Q4_K_M", n_gqa=4, n_layers=32)
    assert r.type_for("blk.0.ffn_gate_exps.weight", ndim=3) == "Q4_K"
    assert r.type_for("blk.0.ffn_gate_norm.weight", ndim=1) == "Q4_K"


def test_recipe_plain_type_is_unrefined():
    r = Recipe("Q2_K", n_gqa=8, n_layers=32)
    assert r.type_for("blk.0.attn_v.weight") == "Q2_K"
    assert r.type_for("blk.0.ffn_down.weight") == "Q2_K"


def test_recipe_q3_k_m_ffn_down_first_layers():
    r = Recipe("Q3_K_M", n_gqa=1, n_layers=32)
    assert r.type_for("blk.0.ffn_down.weight") == "Q5_K"  # i_layer < n/16
    assert r.type_for("blk.1.ffn_down.weight") == "Q5_K"
    assert r.type_for("blk.2.ffn_down.weight") == "Q4_K"  # use_more_bits(2, 32)


def test_recipe_quantize_roundtrip_via_dispatch():
    r = Recipe("Q4_K_M", n_gqa=4, n_layers=32)
    d = r.quantize("blk.0.attn_v.weight", X1024)
    assert len(d) == 840  # Q6_K: 512-value chunks
