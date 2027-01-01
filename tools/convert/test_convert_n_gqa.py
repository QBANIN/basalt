"""n_gqa for the --quantize --gguf path is n_head / n_kv_head (pin
n_gqa()), not head_count_kv. GQA model: 14 heads, 2 kv heads -> 7.
"""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import convert  # noqa: E402
import quantize_gguf  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402


def _gqa_gguf(path):
    rng = np.random.default_rng(11)
    w = GGUFWriter()
    w.add("general.architecture", "llama", "string")
    w.add("llama.block_count", 1, "u32")
    w.add("llama.embedding_length", 64, "u32")
    w.add("llama.feed_forward_length", 256, "u32")
    w.add("llama.attention.head_count", 14, "u32")
    w.add("llama.attention.head_count_kv", 2, "u32")
    w.add_f32("token_embd.weight", rng.standard_normal((64, 256), dtype=np.float32))
    w.add_f32("blk.0.attn_v.weight", rng.standard_normal((64, 256), dtype=np.float32))
    return w.write(path)


def test_n_gqa_is_ratio_not_kv_count(tmp_path):
    src = _gqa_gguf(tmp_path / "m.gguf")
    seen = {}

    def fake_quantize(src_, dst, ftype, **kw):
        seen.update(kw)
        raise SystemExit("captured")

    a = SimpleNamespace(gguf=[str(src)], quantize="Q2_K", quantize_pure=False,
                        quantize_imatrix=False, out=str(tmp_path / "out.basalt"),
                        force=True, dry_run=False)
    with mock.patch.object(quantize_gguf, "quantize_gguf", fake_quantize):
        with pytest.raises(SystemExit):
            convert.convert(a)
    assert seen["n_gqa"] == 7  # 14 // 2, not 2
    assert seen["n_layer"] == 1
