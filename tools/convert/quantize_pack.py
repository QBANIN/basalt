"""`convert.py --quantize RECIPE --checkpoint DIR --out PACK.basalt`.

Quantizes a llama-style BF16/F32 checkpoint directly into a `.basalt` pack
with `quantize_tensors` (tools/quantize/quantize.cpp at the pin). The
quantized tensors live in the `gguf` section (raw tensors, any registry id),
`meta.tensors` records each tensor's block type and id, and
`meta.quantization` records the recipe, registry version, pin and the
resolved role -> block id map (docs/format-quantizations.md section 3).
No GGUF file is written.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import model_sections as S
from checkpoint_file import Checkpoint
from quant_codecs import BLOCK_INFO
from quantize_recipes import QUANTIZATION_VERSION, classify, quantize_tensors

PIN = "3cf03257f219afbe7334045ff7c6a06ac68c627d"

_ROLE = {
    "ATTENTION_Q": "attn_q", "ATTENTION_K": "attn_k", "ATTENTION_V": "attn_v",
    "ATTENTION_OUTPUT": "attn_output", "FFN_GATE": "ffn_gate", "FFN_UP": "ffn_up",
    "FFN_DOWN": "ffn_down", "TOKEN_EMBD": "token_embd", "OUTPUT": "output",
    "NORM": "norm",
}

_LAYERS = {
    "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
    "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm",
}


def hf_to_gguf(name: str) -> str | None:
    """llama-style HF name -> GGUF name, or None for tensors the recipe does not cover."""
    if name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if name == "lm_head.weight":
        return "output.weight"
    if name == "model.norm.weight":
        return "norm.weight"
    parts = name.split(".")
    if len(parts) >= 4 and parts[0] == "model" and parts[1] == "layers" and parts[2].isdigit():
        rest = ".".join(parts[3:])
        if rest.endswith(".weight"):
            rest = rest[:-len(".weight")]
        if rest in _LAYERS:
            return f"blk.{parts[2]}.{_LAYERS[rest]}.weight"
        if rest == "mlp.shared_expert.gate_proj":
            return f"blk.{parts[2]}.ffn_gate.weight"
    return None


def build(a, Job, source_record) -> None:
    """--quantize RECIPE with --checkpoint DIR and --out."""
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        raise SystemExit(f"convert: {out} exists (use --force to overwrite)")
    ck = Checkpoint(a.checkpoint)
    cfg = ck.text
    n_layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or 0)
    if not n_layers:
        raise S.ConvertError(f"{a.checkpoint}: config.json has no num_hidden_layers")
    n_heads = int(cfg.get("num_attention_heads") or cfg.get("n_head") or 1)
    n_kv = int(cfg.get("num_key_value_heads") or cfg.get("n_kv_heads") or n_heads)
    n_gqa = max(1, n_heads // max(1, n_kv))
    n_expert = int(cfg.get("num_experts") or 1)

    tensors: dict[str, np.ndarray] = {}
    for name in ck.order:
        dtype = ck.t[name][2]
        if dtype not in ("BF16", "F32"):
            continue
        gguf = hf_to_gguf(name)
        if gguf is not None:
            tensors[gguf] = ck.values(name)
    if not tensors:
        raise S.ConvertError(f"{a.checkpoint}: no llama-style BF16/F32 tensors found")

    result = quantize_tensors(tensors, a.quantize, n_layers=n_layers,
                              n_expert=n_expert, n_gqa=n_gqa)

    from model_file import ModelWriter, TENSOR_ALIGN

    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        blob = bytearray()
        meta_tensors: dict[str, dict] = {}
        roles: dict[str, int] = {}
        for name, arr in tensors.items():
            data, type_name = result[name]
            offset = (len(blob) + TENSOR_ALIGN - 1) // TENSOR_ALIGN * TENSOR_ALIGN
            blob += b"\0" * (offset - len(blob))
            blob += data
            meta_tensors[name] = {
                "type": type_name,
                "type_id": 0 if type_name == "F32" else BLOCK_INFO[type_name][0],
                "shape": [int(x) for x in arr.shape[::-1]],
                "bytes": len(data), "offset": offset,
            }
            role = _ROLE.get(classify(name))
            if role and role not in roles:
                roles[role] = 0 if type_name == "F32" else BLOCK_INFO[type_name][0]
        job.bytes("gguf", bytes(blob))
        meta = {
            "format": "basalt", "version": 2, "name": a.name or pathlib.Path(a.checkpoint).name,
            "converter": {"tool": "tools/convert/convert.py"},
            "sources": [{"path": p.name} for p in ck.files],
            "hf_config": ck.config,
            "tensors": meta_tensors,
            "quantization": {
                "recipe": a.quantize,
                "registry": 1,
                "pin": PIN,
                "roles": roles,
            },
        }
        job.bytes("meta", json.dumps(meta, indent=1, sort_keys=True).encode())
        w.close()
        partial.replace(out)
        ok = True
    finally:
        if not ok:
            partial.unlink(missing_ok=True)
