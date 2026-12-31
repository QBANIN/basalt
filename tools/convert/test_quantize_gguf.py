"""quantize_gguf.py + quant_new MOSTLY_* recipes (llama-quantize @ pin 3cf03257)."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import quant_new as Q  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from quantize_gguf import quantize_gguf  # noqa: E402


def _make_f32_gguf(path):
    rng = np.random.default_rng(3)
    w = GGUFWriter()
    w.add("general.architecture", "llama", "string")
    w.add("general.name", "synthetic", "string")
    w.add_f32("token_embd.weight", rng.standard_normal((256, 64), dtype=np.float32))
    w.add_f32("blk.0.attn_q.weight", rng.standard_normal((256, 64), dtype=np.float32))
    w.add_f32("blk.0.attn_v.weight", rng.standard_normal((256, 64), dtype=np.float32))
    w.add_f32("blk.0.ffn_gate.weight", rng.standard_normal((256, 64), dtype=np.float32))
    w.add_f32("blk.0.ffn_down.weight", rng.standard_normal((256, 64), dtype=np.float32))
    w.add_f32("blk.0.attn_norm.weight", rng.standard_normal(64, dtype=np.float32))
    return w.write(path)


def test_quantize_gguf_iq2_xs(tmp_path):
    src = _make_f32_gguf(tmp_path / "in.gguf")
    dst = tmp_path / "out.gguf"
    chosen = quantize_gguf(src, dst, "IQ2_XS", n_layer=1, n_gqa=4)
    assert chosen["blk.0.attn_v.weight"] == "Q4_K"          # n_gqa >= 4
    assert chosen["blk.0.attn_q.weight"] == "IQ2_XS"        # default
    assert chosen["blk.0.ffn_gate.weight"] == "IQ2_XS"
    assert chosen["blk.0.attn_norm.weight"] == "F32"        # 1D copied
    g = GGUFFile(dst)
    assert g.metadata["general.quantization_version"] == 2
    assert g.metadata["general.file_type"] == Q.FTYPE_IDS["IQ2_XS"]
    types = {t.type_name for t in g.tensors}
    assert "IQ2_XS" in types


def test_quantize_gguf_pure_and_override(tmp_path):
    src = _make_f32_gguf(tmp_path / "in.gguf")
    dst = tmp_path / "out.gguf"
    chosen = quantize_gguf(src, dst, "IQ2_XS", pure=True,
                           overrides={"blk.0.ffn_gate.weight": "PTQ1_0"}, n_layer=1)
    assert chosen["blk.0.attn_v.weight"] == "IQ2_XS"        # pure: no mixture
    assert chosen["blk.0.ffn_gate.weight"] == "PTQ1_0"


def test_resolve_type_recipes():
    s = Q.RecipeState(n_layer=32, n_gqa=8)
    assert Q.resolve_type("IQ3_XS", "blk.5.ffn_gate.weight", s) == "IQ3_XXS"
    assert Q.resolve_type("IQ3_XS", "blk.31.ffn_gate.weight", s) == "IQ3_S"
    assert Q.resolve_type("IQ2_S", "token_embd.weight", s) == "IQ3_S"
    assert Q.resolve_type("IQ2_XS", "token_embd.weight", s) == "Q2_K"
    assert Q.resolve_type("IQ4_XS", "blk.0.output.weight", s, ne0=512) == "Q6_K"
    assert Q.resolve_type("IQ4_XS", "blk.0.output.weight", s, ne0=100) == "Q8_0"
    assert Q.resolve_type("TQ1_0", "token_embd.weight", s) == "Q4_K"
    assert Q.resolve_type("Q4_K_M", "blk.0.attn_v.weight", s) == "Q4_K"  # non-IQ: default only
    assert Q.resolve_type("IQ3_XXS", "blk.0.attn_k.weight", Q.RecipeState(n_layer=8, n_expert=8)) == "Q8_0"


def test_type_ids_and_geometry():
    assert Q.TYPE_IDS["PTQ1_0"] == 143 and Q.TYPE_IDS["IQ4_XS"] == 23
    assert Q.BLOCK_GEOMETRY["IQ2_XS"] == (256, 74)
    assert Q.FTYPE_IDS["IQ2_XS"] == 17 and Q.FTYPE_DEFAULTS["IQ2_S"] == "IQ2_XS"
