"""MOSTLY_* quantization recipes, transcribed from src/llama-quant.cpp
(llama_tensor_get_type_impl) at llama.cpp pin 3cf03257f219afbe7334045ff7c6a06ac68c627d.

Each recipe maps a tensor (by GGUF name + model shape parameters) to a raw
block type from quant_codecs.BLOCK_INFO. 1-D tensors (norms, biases) stay F32
and are never quantized here. This module is pure: no GGUF I/O.

Counter semantics follow the C++ quantize_state_impl exactly: the
attn_v / ffn_down / ffn_gate / ffn_up branches use the running counters
(i_attention_wv / i_ffn_down / i_ffn_gate / i_ffn_up) when n_expert <= 1,
and parse blk.<layer>. from the tensor name only when n_expert > 1
(layer_info). Pass one shared `state` dict per model (quantize_tensors does
this); a standalone call without a counter key falls back to the parsed
layer, which equals the counter when tensors are visited in layer order.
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
    "Q5_0": "Q5_0", "Q5_1": "Q5_1", "Q1_0": "Q1_0", "Q2_0": "Q2_0",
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
    if ".attn_qkv.weight" in name:
        return "ATTENTION_QKV"
    if ".attn_kv_b.weight" in name:
        return "ATTENTION_KV_B"
    if ".attn_q.weight" in name or name.endswith(".attn_q.weight"):
        return "ATTENTION_Q"
    if ".attn_k.weight" in name:
        return "ATTENTION_K"
    if ".attn_v.weight" in name:
        return "ATTENTION_V"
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
                   has_imatrix: bool = False, has_tied_embeddings: bool = True,
                   falcon: bool = False, is_70b: bool = False) -> str:
    """Raw block type for one tensor under `recipe` (llama_tensor_get_type_impl).

    `state` carries the running i_attention_wv / i_ffn_down / i_ffn_gate /
    i_ffn_up counters and the n_attention_wv / n_ffn_* totals the C++
    implementation keeps across tensors; pass one dict per model.
    `has_tied_embeddings` defaults to True, as in C++ (assumed tied until an
    output.weight tensor is seen); quantize_tensors derives it from the
    tensor set. `falcon` / `is_70b` select the LLM_ARCH_FALCON and
    LLM_TYPE_70B branches.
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
    m = _LAYER_RE.match(name)
    layer = int(m.group(1)) if m else 0

    def layer_info(counter: str, total_key: str) -> tuple[int, int]:
        # C++ layer_info: parse blk.<layer>. only when n_expert > 1; otherwise
        # the running counter is the layer index (totals are n_layer_all).
        if n_expert > 1:
            return layer, state.get(total_key, n_layers)
        if counter in state:
            return state[counter], state.get(total_key, n_layers)
        return layer, state.get(total_key, n_layers)

    def attn_v() -> bool:
        # category_is_attn_v: ATTENTION_V, ATTENTION_QKV, ATTENTION_KV_B.
        return category in ("ATTENTION_V", "ATTENTION_QKV", "ATTENTION_KV_B")

    if category == "OUTPUT" or (has_tied_embeddings and category == "TOKEN_EMBD"):
        # Tied embeddings are quantized with the output tensor's type.
        if ncols is not None and ncols % BLOCK_INFO[new_type][1] != 0:
            return "Q8_0"
        if falcon:
            return "Q8_0"
        if ftype in ("IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ2_S", "IQ2_M", "IQ1_M"):
            return "Q5_K"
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
            i_ffn_down, n_ffn_down = layer_info("i_ffn_down", "n_ffn_down")
            if i_ffn_down < n_ffn_down // 8:
                return "IQ3_S" if ftype in ("IQ2_S", "IQ2_M") else "Q2_K"
        if category == "ATTENTION_OUTPUT":
            if n_expert == 8:
                return "Q5_K"
            if ftype in ("IQ1_S", "IQ1_M"):
                return "IQ2_XXS"
            if ftype in ("IQ2_S", "IQ2_M"):
                return "IQ3_S"
            return new_type  # IQ2_XXS/IQ2_XS fall through to the default type
        return new_type
    if attn_v():
        idx, n_attention_wv = layer_info("i_attention_wv", "n_attention_wv")
        if ftype == "Q2_K":
            new_type = "Q4_K" if n_gqa >= 4 else "Q3_K"
        elif ftype == "Q2_K_S" and n_gqa >= 4:
            new_type = "Q4_K"
        elif ftype == "IQ3_XXS":
            new_type = "Q4_K" if n_gqa >= 4 else ("IQ3_S" if not has_imatrix else "IQ3_XXS")
        elif ftype in ("IQ3_XS", "IQ3_S") and n_gqa >= 4:
            new_type = "Q4_K"
        elif ftype == "IQ3_M":
            new_type = "Q4_K"
        elif ftype == "Q3_K_M":
            new_type = "Q5_K" if idx < 2 else "Q4_K"
        elif ftype == "Q3_K_L":
            new_type = "Q5_K"
        elif ftype in ("IQ4_NL", "IQ4_XS") and n_gqa >= 4:
            new_type = "Q5_K"
        elif ftype in ("Q4_K_M", "Q5_K_M") and _use_more_bits(idx, n_attention_wv):
            new_type = "Q6_K"
        elif ftype == "Q4_K_S" and idx < 4:
            new_type = "Q5_K"
        if is_70b and new_type in ("Q3_K", "Q4_K"):
            new_type = "Q5_K"
        if n_expert == 8:
            return "Q8_0"
        return new_type
    if category == "ATTENTION_K":
        if n_expert == 8:
            return "Q8_0"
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
        i_layer, n_layer = layer_info("i_ffn_down", "n_ffn_down")
        if ftype == "Q2_K":
            return "Q3_K"
        if ftype == "Q2_K_S":
            return "Q4_K" if i_layer < n_layer // 8 else new_type
        if ftype == "IQ3_XXS" and not has_imatrix:
            return "Q4_K" if i_layer < n_layer // 8 else "Q3_K"
        if ftype == "Q3_K_M":
            if i_layer < n_layer // 16:
                return "Q5_K"
            return "Q4_K" if (not falcon or _use_more_bits(i_layer, n_layer)) else "Q3_K"
        if ftype == "IQ3_M" and (i_layer < n_layer // 8
                                 or (n_expert == 8 and _use_more_bits(i_layer, n_layer))):
            return "Q4_K"
        if ftype == "Q3_K_L":
            return "Q4_K" if falcon else "Q5_K"
        if ftype == "Q4_K_M":
            if falcon:
                if i_layer < n_layer // 16:
                    return "Q6_K"
                return "Q5_K" if _use_more_bits(i_layer, n_layer) else "Q4_K"
            return "Q6_K" if _use_more_bits(i_layer, n_layer) else new_type
        if i_layer < n_layer // 8 and ftype in ("IQ4_NL", "IQ4_XS") and not has_imatrix:
            return "Q5_K"
        if ftype == "Q5_K_M" and _use_more_bits(i_layer, n_layer):
            return "Q6_K"
        if ftype == "Q4_K_S" and not falcon and i_layer < n_layer // 8:
            return "Q5_K"
        if (ftype == "Q4_0" or ftype == "Q5_0") and has_imatrix and i_layer < n_layer // 8:
            return "Q4_1" if ftype == "Q4_0" else "Q5_1"
        return new_type
    if category == "ATTENTION_OUTPUT":
        if falcon:
            return "Q4_K" if ftype == "Q3_K_L" else new_type
        if n_expert == 8:
            if ftype in ("Q2_K", "IQ3_XS", "IQ3_XXS", "Q3_K_S", "Q3_K_M", "IQ4_NL",
                         "Q4_K_S", "Q4_K_M", "IQ3_S", "IQ3_M", "IQ4_XS"):
                return "Q5_K"
            return new_type
        if ftype == "Q2_K":
            return "Q3_K"
        if ftype == "IQ3_XXS":
            return "IQ3_S"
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
        counter = "i_ffn_gate" if category == "FFN_GATE" else "i_ffn_up"
        total_key = "n_ffn_gate" if category == "FFN_GATE" else "n_ffn_up"
        i_layer, n_layer = layer_info(counter, total_key)
        if ftype == "IQ3_XS" and n_layer // 8 <= i_layer < 7 * n_layer // 8:
            return "IQ3_XXS"
        return new_type
    return new_type


def quantize_tensors(tensors: dict[str, np.ndarray], recipe: str, *, n_layers: int,
                     n_expert: int = 1, n_gqa: int = 1, has_imatrix: bool = False,
                     falcon: bool = False, is_70b: bool = False) -> dict[str, tuple[bytes, str]]:
    """Quantize float tensors under a recipe. Returns name -> (bytes, type_name).

    1-D tensors (norms) pass through as F32 (stored as float32 bytes).
    Counters advance exactly as in llama-quant.cpp; tied embeddings
    (no output.weight in the tensor set) take the OUTPUT rule.
    """
    state: dict = {
        "i_attention_wv": 0, "i_ffn_down": 0, "i_ffn_gate": 0, "i_ffn_up": 0,
        "n_attention_wv": sum(1 for n in tensors if category_is_counted(n)),
        "n_ffn_down": n_layers, "n_ffn_gate": n_layers, "n_ffn_up": n_layers,
    }
    has_tied_embeddings = "output.weight" not in tensors
    out: dict[str, tuple[bytes, str]] = {}
    for name, arr in tensors.items():
        arr = np.asarray(arr)
        if arr.ndim <= 1:
            out[name] = (arr.astype(np.float32).tobytes(), "F32")
            continue
        flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
        ncols = arr.shape[-1] if arr.ndim >= 2 else arr.size
        type_name = get_layer_type(recipe, name, n_layers=n_layers, n_expert=n_expert,
                                   n_gqa=n_gqa, ncols=ncols, state=state,
                                   has_imatrix=has_imatrix,
                                   has_tied_embeddings=has_tied_embeddings,
                                   falcon=falcon, is_70b=is_70b)
        if category_is_counted(name):
            state["i_attention_wv"] = state.get("i_attention_wv", 0) + 1
        if classify(name) == "FFN_DOWN":
            state["i_ffn_down"] = state.get("i_ffn_down", 0) + 1
        if classify(name) == "FFN_GATE":
            state["i_ffn_gate"] = state.get("i_ffn_gate", 0) + 1
        if classify(name) == "FFN_UP":
            state["i_ffn_up"] = state.get("i_ffn_up", 0) + 1
        if type_name == "F32":
            out[name] = (flat.tobytes(), "F32")
        else:
            out[name] = (quantize(flat, type_name), type_name)
    return out


def category_is_counted(name: str) -> bool:
    return classify(name) in ("ATTENTION_V", "ATTENTION_QKV", "ATTENTION_KV_B")
