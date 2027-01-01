"""quantize_gguf.py + quant_new MOSTLY_* recipes (llama-quantize @ pin 3cf03257)."""
import pathlib
import sys

import tempfile
import unittest

import numpy as np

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



class TestQuantizeGGUF(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
    def tearDown(self):
        self._tmp.cleanup()
    def test_golden_vs_llama_quantize(self):
        """Golden bytes from `llama-quantize --pure --imatrix ones` @ 3cf03257."""
        for ftype in ["IQ2_S", "IQ4_XS"]:
            with self.subTest(ftype=ftype):
                src = _synth_like_llama().write(pathlib.Path(self._tmp.name) / "synth.gguf")
                dst = pathlib.Path(self._tmp.name) / f"out-{ftype}.gguf"
                quantize_gguf(src, dst, ftype, pure=True, n_layer=1, n_gqa=4, has_imatrix=True)
                g = GGUFFile(dst)
                with dst.open("rb") as fh:
                    for name in ["token_embd.weight", "blk.0.attn_q.weight", "blk.0.ffn_gate.weight"]:
                        ti = next(t for t in g.tensors if t.name == name)
                        fh.seek(g.data_start + ti.offset)
                        self.assertEqual(fh.read(ti.expected_bytes()), (
                            pathlib.Path(__file__).parent / f"golden/{ftype}-{name}.bin").read_bytes())


    def test_quantize_gguf_iq2_xs(self):
        src = _make_f32_gguf(pathlib.Path(self._tmp.name) / "in.gguf")
        dst = pathlib.Path(self._tmp.name) / "out.gguf"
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



    def test_quantize_gguf_pure_and_override(self):
        src = _make_f32_gguf(pathlib.Path(self._tmp.name) / "in.gguf")
        dst = pathlib.Path(self._tmp.name) / "out.gguf"
        chosen = quantize_gguf(src, dst, "IQ2_XS", pure=True,
                               overrides={"blk.0.ffn_gate.weight": "PTQ1_0"}, n_layer=1)
        assert chosen["blk.0.attn_v.weight"] == "IQ2_XS"        # pure: no mixture
        assert chosen["blk.0.ffn_gate.weight"] == "PTQ1_0"



    def test_resolve_type_recipes(self):
        s = Q.RecipeState(n_layer=32, n_gqa=8)
        assert Q.resolve_type("IQ3_XS", "blk.5.ffn_gate.weight", s) == "IQ3_XXS"
        assert Q.resolve_type("IQ3_XS", "blk.31.ffn_gate.weight", s) == "IQ3_S"
        assert Q.resolve_type("IQ2_S", "token_embd.weight", s) == "IQ3_S"
        assert Q.resolve_type("IQ2_XS", "token_embd.weight", s) == "Q2_K"
        assert Q.resolve_type("IQ4_XS", "output.weight", s, ne0=512) == "Q6_K"
        assert Q.resolve_type("IQ4_XS", "output.weight", s, ne0=100) == "Q8_0"
        assert Q.resolve_type("TQ1_0", "token_embd.weight", s) == "Q4_K"
        assert Q.resolve_type("Q4_K_M", "blk.0.attn_v.weight", s) == "Q6_K"  # Q*_K: use_more_bits(0, 32)
        assert Q.resolve_type("IQ3_XXS", "blk.0.attn_k.weight", Q.RecipeState(n_layer=8, n_expert=8)) == "Q8_0"



    def test_type_ids_and_geometry(self):
        assert Q.TYPE_IDS["PTQ1_0"] == 143 and Q.TYPE_IDS["IQ4_XS"] == 23
        assert Q.BLOCK_GEOMETRY["IQ2_XS"] == (256, 74)
        assert Q.FTYPE_IDS["IQ2_XS"] == 17 and Q.FTYPE_DEFAULTS["IQ2_S"] == "IQ2_XS"



    def test_blockers_type_ids_and_category(self):
        for k, v in {"F32": 0, "F16": 1, "Q4_0": 2, "Q4_1": 3, "Q5_0": 6, "Q5_1": 7,
                     "Q8_0": 8, "Q2_K": 10, "Q3_K": 11, "Q4_K": 12, "Q5_K": 13,
                     "Q6_K": 14, "Q8_K": 15, "IQ2_XXS": 16, "IQ2_XS": 17,
                     "IQ3_XXS": 18, "IQ1_S": 19, "IQ4_NL": 20, "IQ3_S": 21,
                     "IQ2_S": 22, "IQ4_XS": 23, "IQ1_M": 29, "TQ1_0": 34,
                     "TQ2_0": 35, "Q1_0": 41, "Q2_0": 42, "PTQ1_0": 143}.items():
            assert Q.TYPE_IDS[k] == v, k
        assert Q.tensor_category("blk.0.attn_output.weight") == "ATTN_OUTPUT"
        assert Q.tensor_category("output.weight") == "OUTPUT"
        assert Q.tensor_category("blk.0.attn_kv_b.weight") == "ATTN_KV_B"
        s = Q.RecipeState(n_layer=32, n_gqa=8)
        assert Q.resolve_type("IQ2_XS", "blk.0.attn_output.weight", s) == "IQ2_XS"
        assert Q.resolve_type("IQ2_XS", "blk.0.attn_kv_b.weight", s) == "Q4_K"
        assert s.i_attention_wv == 1
        # OUTPUT uses blck_size(default), not %256: IQ4_NL (block 32) with ne0=64 -> Q6_K
        assert Q.resolve_type("IQ4_NL", "output.weight", Q.RecipeState(), ne0=64) == "Q6_K"
        assert Q.resolve_type("IQ4_NL", "output.weight", Q.RecipeState(), ne0=100) == "Q8_0"



    def test_tq_layout_d_at_end(self):
        from quant_new import tq1_0, tq2_0, dequantize_tq1_0, dequantize_tq2_0
        rng = np.random.default_rng(0)
        x = rng.standard_normal(256).astype(np.float32)
        p1, p2 = tq1_0(x), tq2_0(x)
        assert len(p1) == 54 and len(p2) == 66
        assert np.abs(dequantize_tq1_0(p1) - x).max() < 1.6
        assert np.abs(dequantize_tq2_0(p2) - x).max() < 1.6
        # d is the last 2 bytes: zeroing qs must leave d alone
        z = bytearray(p1); z[:52] = b"\0" * 52
        assert bytes(z[52:]) == p1[52:].tobytes()



    def test_tensor_type_fallback_and_allows(self):
        from quantize_gguf import tensor_type_fallback, allows_quantization
        assert tensor_type_fallback("IQ4_XS", 64) == "IQ4_NL"
        with self.assertRaises(ValueError):
            tensor_type_fallback("IQ4_XS", 100)
        assert tensor_type_fallback("IQ4_XS", 256) == "IQ4_XS"
        assert tensor_type_fallback("Q6_K", 96) == "Q8_0"
        with self.assertRaises(ValueError):
            tensor_type_fallback("Q6_K", 30)
        class T: pass
        for name, ok in [("blk.0.attn_norm.weight", False), ("blk.0.ffn_gate_inp.weight", False),
                         ("blk.0.altup.weight", False), ("blk.0.attn_q.weight", True),
                         ("blk.0.attn_q.bias", False)]:
            t = T(); t.name = name; t.shape = [256, 64]
            assert allows_quantization(t) == ok, name


def _synth_like_llama():
    """Rebuild /tmp/synth.gguf exactly as the golden fixtures were made (seed 11)."""
    rng = np.random.default_rng(11)
    w = GGUFWriter()
    w.add("general.architecture", "llama", "string")
    w.add("general.name", "synth", "string")
    w.add("llama.block_count", 1, "u32"); w.add("llama.context_length", 512, "u32")
    w.add("llama.embedding_length", 64, "u32"); w.add("llama.feed_forward_length", 256, "u32")
    w.add("llama.attention.head_count", 4, "u32"); w.add("llama.attention.head_count_kv", 4, "u32")
    w.add("llama.attention.layer_norm_rms_epsilon", 1e-5, "f32")
    def add(name, arr):
        w.add_f32(name, np.ascontiguousarray(arr.T))
    add("token_embd.weight", rng.standard_normal((4, 256), dtype=np.float32))
    for nm in ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]:
        add(f"blk.0.{nm}.weight", rng.standard_normal((4, 256), dtype=np.float32))
    w.add_f32("blk.0.attn_norm.weight", rng.standard_normal(64, dtype=np.float32))
    return w


if __name__ == "__main__":
    unittest.main()
