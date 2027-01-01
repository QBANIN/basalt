"""--quantize RECIPE --checkpoint DIR --out PACK.basalt: meta.quantization + per-tensor types."""
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quantize_recipes import BLOCK_INFO, get_layer_type  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model_file import ModelFile  # noqa: E402


def _write_safetensors(path: Path, tensors: dict) -> None:
    head, data, at = {}, [], 0
    for name, (dt, shape, raw) in tensors.items():
        head[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [at, at + len(raw)]}
        data.append(raw)
        at += len(raw)
    h = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(data))


def _bf16(arr: np.ndarray) -> bytes:
    return (arr.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()


def test_quantize_pack_writes_meta(tmp_path):
    rng = np.random.default_rng(7)
    ck = tmp_path / "ck"
    ck.mkdir()
    (ck / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"], "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2,
        "hidden_size": 256, "intermediate_size": 256, "vocab_size": 256,
    }))
    tensors = {}
    for name, shape in [
        ("model.embed_tokens.weight", (256, 256)),
        ("lm_head.weight", (256, 256)),
        ("model.norm.weight", (256,)),
    ]:
        tensors[name] = ("BF16", shape, _bf16(rng.standard_normal(shape).astype(np.float32) * 0.5))
    for layer in range(2):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            tensors[f"model.layers.{layer}.self_attn.{proj}.weight"] = (
                "BF16", (256, 256), _bf16(rng.standard_normal((256, 256)).astype(np.float32) * 0.5))
        for proj in ("gate_proj", "up_proj", "down_proj"):
            tensors[f"model.layers.{layer}.mlp.{proj}.weight"] = (
                "BF16", (256, 256), _bf16(rng.standard_normal((256, 256)).astype(np.float32) * 0.5))
        tensors[f"model.layers.{layer}.input_layernorm.weight"] = (
            "BF16", (256,), _bf16(rng.standard_normal(256).astype(np.float32)))
        tensors[f"model.layers.{layer}.post_attention_layernorm.weight"] = (
            "BF16", (256,), _bf16(rng.standard_normal(256).astype(np.float32)))
    _write_safetensors(ck / "model-00001-of-00001.safetensors", tensors)

    out = tmp_path / "model.basalt"
    subprocess.run([sys.executable, "tools/convert/convert.py", "--quantize", "Q4_K_M",
                    "--checkpoint", str(ck), "--out", str(out)],
                   check=True, cwd=str(Path(__file__).resolve().parent.parent.parent),
                   capture_output=True, text=True)

    pack = ModelFile(str(out))
    meta = json.loads(pack.read("meta"))
    assert meta["quantization"]["recipe"] == "Q4_K_M"
    assert meta["quantization"]["registry"] == 1
    assert meta["quantization"]["pin"].startswith("3cf03257")
    assert meta["quantization"]["roles"]["attn_v"] == BLOCK_INFO[
        get_layer_type("Q4_K_M", "blk.0.attn_v.weight", n_layers=2, n_gqa=2)][0]
    for name, entry in meta["tensors"].items():
        assert entry["type_id"] == (0 if entry["type"] == "F32" else BLOCK_INFO[entry["type"]][0])
        blob = pack.read("gguf")
        assert len(blob[entry["offset"]:entry["offset"] + entry["bytes"]]) == entry["bytes"]
        assert entry["offset"] % 4096 == 0
    assert not (tmp_path / "model.gguf").exists()
