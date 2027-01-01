import sys

import numpy as np
import pytest

sys.path.insert(0, __file__.rsplit("/", 2)[0])

import quant_codecs as qc
from quantize_recipes import QUANTIZATION_VERSION, RECIPES, get_layer_type, quantize_tensors


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.mark.parametrize("name", sorted(qc.BLOCK_INFO))
def test_roundtrip_size_and_error(name, rng):
    _, block_size, type_size = qc.BLOCK_INFO[name]
    x = rng.standard_normal(block_size * 4).astype(np.float32) * 0.5
    data = qc.quantize(x, name)
    assert len(data) == (x.size // block_size) * type_size
    y = qc.dequantize(data, name)
    assert y.shape == x.shape
    assert np.isfinite(y).all()
    # every raw type must stay within a few block scales of the input
    assert float(np.abs(x - y).max()) < 4.0


@pytest.mark.parametrize("name", sorted(qc.BLOCK_INFO))
def test_quantize_is_deterministic(name, rng):
    _, block_size, _ = qc.BLOCK_INFO[name]
    x = rng.standard_normal(block_size * 2).astype(np.float32) * 0.5
    assert qc.quantize(x, name) == qc.quantize(x, name)


def test_quantize_rejects_bad_length_and_name():
    with pytest.raises(ValueError):
        qc.quantize(np.zeros(10, dtype=np.float32), "Q8_0")
    with pytest.raises(ValueError):
        qc.quantize(np.zeros(32, dtype=np.float32), "NOPE")
    with pytest.raises(ValueError):
        qc.dequantize(b"\x00" * 10, "Q8_0")


def test_zero_block_roundtrip():
    for name, (_, block_size, _) in qc.BLOCK_INFO.items():
        x = np.zeros(block_size * 2, dtype=np.float32)
        y = qc.dequantize(qc.quantize(x, name), name)
        assert np.abs(y).max() <= 0.3, name  # IQ dequant of a zero block leaves denormal codes


def test_recipe_defaults_and_norms():
    assert QUANTIZATION_VERSION == 2
    for recipe in ("IQ3_XS", "Q5_K_M", "Q6_K", "Q4_K_M", "Q4_K_S", "Q5_K_S",
                   "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q2_K_S", "IQ3_M", "IQ2_M"):
        assert recipe in RECIPES
    assert get_layer_type("Q4_K_M", "blk.0.attn_norm.weight", n_layers=32) == "F32"
    assert get_layer_type("Q4_K_M", "blk.0.attn_q.weight", n_layers=32) == "Q4_K"
    assert get_layer_type("Q6_K", "blk.0.attn_q.weight", n_layers=32) == "Q6_K"
    assert get_layer_type("IQ3_XS", "blk.16.ffn_gate.weight", n_layers=32) == "IQ3_XXS"
    assert get_layer_type("IQ3_XS", "blk.0.ffn_gate.weight", n_layers=32) == "IQ3_S"
    assert get_layer_type("Q3_K_M", "blk.0.ffn_down.weight", n_layers=32) == "Q5_K"


def test_quantize_tensors_recipe(rng):
    tensors = {
        "token_embd.weight": rng.standard_normal((256, 256)).astype(np.float32) * 0.1,
        "blk.0.attn_q.weight": rng.standard_normal((256, 256)).astype(np.float32) * 0.1,
        "blk.0.attn_norm.weight": np.ones(256, dtype=np.float32),
        "output.weight": rng.standard_normal((256, 256)).astype(np.float32) * 0.1,
    }
    out = quantize_tensors(tensors, "Q4_K_M", n_layers=32)
    assert out["blk.0.attn_norm.weight"][1] == "F32"
    assert out["blk.0.attn_q.weight"][1] == "Q4_K"
    for name, (data, type_name) in out.items():
        if type_name != "F32":
            assert len(data) % qc.BLOCK_INFO[type_name][2] == 0, name
