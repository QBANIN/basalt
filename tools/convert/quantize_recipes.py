"""MOSTLY_* quantization recipes, transcribed from src/llama-quant.cpp
(llama_tensor_get_type_impl) at llama.cpp pin 3cf03257f219afbe7334045ff7c6a06ac68c627d.

Each recipe maps a tensor (by GGUF name + model shape parameters) to a raw
block type from quant_codecs.BLOCK_INFO. 1-D tensors (norms, biases) stay F32
and are never quantized here. This module is pure: no GGUF I/O.
"""

from __future__ import annotations

import re

import numpy as np

from quant_codecs import BLOCK_INFO, quantize

QUANTIZATION_VERSION = 2  # GGML_QNT_VERSION at the pin

# ftype -> default raw type (llama_ftype_get_default_type).
_DEFAULT_TYPE = {
    "IQ2_M": "IQ2_S", "IQ2_S": "IQ2_XS", "IQ2_XS": "IQ2_XS", "IQ2_XXS": "IQ2_XXS",
    "IQ3_M": "IQ3_S", "IQ3_S": "IQ3_S", "IQ3_XS": "IQ3_S", "IQ3_XXS": "IQ3_XXS",
    "IQ4_NL": "IQ4_NL", "IQ4_XS": "IQ4_XS", "IQ1_S": "IQ1_S", "IQ1_M": "IQ1_M",
    "Q2_K_S": "Q2_K", "Q2_K": "Q2_K", "Q3_K_S": "Q3_K", "Q3_K_M": "Q3_K",
    "Q3_K_L": "Q3_K", "Q4_K_S": "Q4_K", "Q4_K_M": "Q4_K", "Q5_K_S": "Q5_K",
    "Q5_K_M": "Q5_K", "Q6_K": "Q6_K", "Q8_0": "Q8_0",
    "TQ1_0": "TQ1_0", "TQ2_0": "TQ2_0", "Q4_0": "Q4_0", "Q4_1": "Q4_1",
    "Q5_0": "Q5_0", "Q5_1": "Q5_1", "Q8_0": "Q8_0",
}

RECIPES = tuple(_DEFAULT_TYPE)


def _use_more_bits(i_layer: int, n_layers: int) -> bool:
    return i_layer < n_layers // 8 or i_layer >= 7 * n_layers // 8 or (i_layer - n_layers // 8) % 3 == 2


_LAYER_RE = re.compile(r"^blk\.(\d+)\.")


def classify(name: str) -> str:
    """GGUF tensor name -> tensor_category (llama-quant.cpp categories)."""
    if name == "token_embd.weight":
        return "TOKEN_EMBD"
    if name == "output.weight":
        return "OUTPUT"
    if name.endswith(".attn_norm.weight") or name.endswith(".attn_norm.bias") \
            or name.endswith(".ffn_norm.weight") or name.endswith(".ffn_norm.bias") \
            or name.endswith(".norm.weight") or name.endswith(".norm.bias") \
            or "norm" in name.split(".")[-1]:
        return "NORM"
    if ".attn_q.weight" in name or name.endswith(".attn_q.weight"):
        return "ATTENTION_Q"
    if ".attn_k.weight" in name:
        return "ATTENTION_K"
    if ".attn_v.weight" in name:
        return "ATTENTION_V"
    if ".attn_qkv.weight" in name:
        return "ATTENTION_QKV"
    if ".attn_output.weight" in name:
        return "ATTENTION_OUTPUT"
    if ".ffn_gate_up_exps.weight" in name or ".ffn_gate_exps.weight" in name \
            or ".ffn_up_exps.weight" in name:
        return "FFN_GATE" if "gate" in name else "FFN_UP"
    if ".ffn_down_exps.weight" in name:
        return "FFN_DOWN"
    if ".ffn_gate.weight" in name:
        return "FFN_GATE"
    if ".ffn_up.weight" in name:
        return "FFN_UP"
    if ".ffn_down.weight" in name:
        return "FFN_DOWN"
    return "OTHER"


def get_layer_type(recipe: str, name: str, *, n_layers: int, n_expert: int = 1,
                   n_gqa: int = 1, ncols: int | None = None, state: dict | None = None,
                   has_imatrix: bool = False) -> str:
    """Raw block type for one tensor under `recipe` (llama_tensor_get_type_impl).

    `state` carries the running i_attention_wv / i_ffn_down counters the C++
    implementation keeps across tensors; pass one dict per model.
    """
    if recipe not in _DEFAULT_TYPE:
        raise ValueError(f"unknown recipe {recipe!r}; expected one of {RECIPES}")
    state = state if state is not None else {}
    n_expert = max(1, n_expert)
    ftype = recipe
    new_type = _DEFAULT_TYPE[recipe]
    category = classify(name)
    if category == "NORM":
        return "F32"
    layer = 0
    m = _LAYER_RE.match(name)
    if m:
        layer = int(m.group(1))

    def attn_v() -> bool:
        return category == "ATTENTION_V"

    if category in ("OUTPUT",) or (category == "TOKEN_EMBD" and False):
        # output (and tied embeddings, handled by caller choosing OUTPUT)
        if ncols is not None and ncols % BLOCK_INFO[new_type][1] != 0:
            return "Q8_0"
        if ftype in ("IQ2_XXS", "IQ2_XS", "IQ1_S", "IQ1_M"):
            return "Q2_K"
        if ftype in ("IQ2_S", "IQ2_M"):
            return "IQ3_S"
        if ftype == "IQ3_XXS":
            return "IQ3_S"
        if ftype in ("TQ1_0", "TQ2_0", "Q2_0"):
            return "Q4_K"
        if ftype in ("IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ2_S", "IQ2_M", "IQ1_M"):
            return "Q5_K" if new_type != "Q8_0" else "Q8_0"
        return "Q6_K" if new_type != "Q8_0" else "Q8_0"
    if category == "TOKEN_EMBD":
        if ftype in ("IQ2_XXS", "IQ2_XS", "IQ1_S", "IQ1_M"):
            return "Q2_K"
        if ftype in ("IQ2_S", "IQ2_M"):
            return "IQ3_S"
        if ftype == "IQ3_XXS":
            return "IQ3_S"
        if ftype in ("TQ1_0", "TQ2_0", "Q2_0"):
            return "Q4_K"
        return new_type
    if ftype in ("IQ2_XXS", "IQ2_XS", "IQ1_S", "IQ2_S", "IQ2_M", "IQ1_M"):
        if attn_v():
            if n_gqa >= 4 or n_expert >= 4:
                return "Q4_K"
            return "IQ3_S" if ftype in ("IQ2_S", "IQ2_M") else "Q2_K"
        if n_expert == 8 and category == "ATTENTION_K":
            return "Q4_K"
        if category == "FFN_DOWN":
            if state.get("i_ffn_down", 0) < max(1, n_layers) // 8:
                return "IQ3_S" if ftype in ("IQ2_S", "IQ2_M") else "Q2_K"
        if category == "ATTENTION_OUTPUT":
            if n_expert == 8:
                return "Q5_K"
            if ftype in ("IQ1_S", "IQ1_M"):
                return "IQ2_XXS"
            if ftype in ("IQ2_S", "IQ2_M"):
                return "IQ3_S"
            return "Q2_K"
        return new_type
    if attn_v():
        # llama-quant.cpp:540-570 at the pin. idx is the running i_attention_wv
        # counter; n_layers is n_attention_wv (one attn_v per layer). The pin's
        # 70B-only Q3_K/Q4_K -> Q5_K bump needs the model type, which this
        # module does not take, so it is left out.
        idx = state.get("i_attention_wv", 0)
        if ftype == "Q2_K":
            return "Q4_K" if n_gqa >= 4 else "Q3_K"
        if ftype == "Q2_K_S" and n_gqa >= 4:
            return "Q4_K"
        if ftype == "IQ3_XXS":
            if n_gqa >= 4:
                return "Q4_K"
            return "IQ3_S" if not has_imatrix else "IQ3_XXS"
        if ftype in ("IQ3_XS", "IQ3_S") and n_gqa >= 4:
            return "Q4_K"
        if ftype == "IQ3_M":
            return "Q4_K"
        if ftype == "Q3_K_M":
            return "Q5_K" if idx < 2 else "Q4_K"
        if ftype == "Q3_K_L":
            return "Q5_K"
        if ftype in ("IQ4_NL", "IQ4_XS") and n_gqa >= 4:
            return "Q5_K"
        if ftype in ("Q4_K_M", "Q5_K_M") and _use_more_bits(idx, max(1, n_layers)):
            return "Q6_K"
        if ftype == "Q4_K_S" and idx < 4:
            return "Q5_K"
        if n_expert == 8:
            return "Q8_0"
        return new_type
    if category == "ATTENTION_K":
        if ftype == "IQ3_XS":
            return "IQ3_XXS"
        if ftype == "IQ3_XXS":
            return "IQ2_S"
        return new_type
    if category == "ATTENTION_Q":
        if ftype == "IQ3_XS":
            return "IQ3_XXS"
        if ftype == "IQ3_XXS":
            return "IQ2_S"
        return new_type
    if category == "FFN_DOWN":
        if ftype == "Q2_K":
            return "Q3_K"
        if ftype == "Q2_K_S":
            return "Q4_K" if layer < n_layers // 8 else "Q2_K"
        if ftype == "IQ3_XXS" and not has_imatrix:
            return "Q4_K" if layer < n_layers // 8 else "Q3_K"
        if ftype == "Q3_K_M":
            return "Q5_K" if layer < n_layers // 16 else ("Q4_K" if _use_more_bits(layer, n_layers) else "Q3_K")
        if ftype == "IQ3_M" and (layer < n_layers // 8 or (n_expert == 8 and _use_more_bits(layer, n_layers))):
            return "Q4_K"
        if ftype == "Q3_K_L":
            return "Q5_K" if layer < n_layers // 8 else "Q4_K"
        if ftype == "Q4_K_M":
            return "Q6_K" if _use_more_bits(layer, n_layers) else "Q4_K"  # non-FALCON branch, pin:612-617
        if ftype == "Q5_K_M" and _use_more_bits(layer, n_layers):
            return "Q6_K"
        if ftype == "Q4_K_S" and layer < n_layers // 8:
            return "Q5_K"
        if ftype == "Q3_K_S" and layer < n_layers // 8:
            return "Q4_K"
        return new_type
    if category == "ATTENTION_OUTPUT":
        if ftype in ("Q2_K", "IQ3_XS", "IQ3_XXS", "IQ2_XXS", "IQ2_XS", "IQ1_S", "IQ1_M"):
            return "Q5_K"
        if ftype == "Q3_K_M":
            return "Q4_K"
        if ftype == "Q3_K_L":
            return "Q5_K"
        if ftype == "IQ3_M":
            return "Q4_K"
        return new_type
    if category == "ATTENTION_QKV":
        if ftype in ("Q3_K_M", "Q3_K_L", "IQ3_M"):
            return "Q4_K"
        if ftype == "Q4_K_M":
            return "Q5_K"
        if ftype == "Q5_K_M":
            return "Q6_K"
        return new_type
    if category in ("FFN_GATE", "FFN_UP"):
        if ftype == "IQ3_XS" and n_layers // 8 <= layer < 7 * n_layers // 8:
            return "IQ3_XXS"
        return new_type
    return new_type


def quantize_tensors(tensors: dict[str, np.ndarray], recipe: str, *, n_layers: int,
                     n_expert: int = 1, n_gqa: int = 1, has_imatrix: bool = False) -> dict[str, tuple[bytes, str]]:
    """Quantize float tensors under a recipe. Returns name -> (bytes, type_name).

    1-D tensors (norms) pass through as F32 (stored as float32 bytes).
    """
    state: dict = {}
    out: dict[str, tuple[bytes, str]] = {}
    for name, arr in tensors.items():
        arr = np.asarray(arr)
        if arr.ndim <= 1:
            out[name] = (arr.astype(np.float32).tobytes(), "F32")
            continue
        flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
        ncols = arr.shape[-1] if arr.ndim >= 2 else arr.size
        type_name = get_layer_type(recipe, name, n_layers=n_layers, n_expert=n_expert,
                                   n_gqa=n_gqa, ncols=ncols, state=state, has_imatrix=has_imatrix)
        if category_is_counted(name):
            state["i_attention_wv"] = state.get("i_attention_wv", 0) + 1
        if classify(name) == "FFN_DOWN":
            state["i_ffn_down"] = state.get("i_ffn_down", 0) + 1
        if type_name == "F32":
            out[name] = (flat.tobytes(), "F32")
        else:
            out[name] = (quantize(flat, type_name), type_name)
    return out


def category_is_counted(name: str) -> bool:
    return classify(name) == "ATTENTION_V"
