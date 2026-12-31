"""MOSTLY_* recipes: tensor role -> ggml type, transcribed from
``src/llama-quant.cpp`` (``llama_tensor_get_type`` / ``get_new_type``) at
llama.cpp pin 3cf03257f219afbe7334045ff7c6a06ac68c627d, and the role
classification from ``tensor_get_category``.

``--quantize <NAME>`` takes either a plain type (Q2_K, IQ3_S, TQ2_0, ...) or a
recipe (Q4_K_M, IQ3_XS, Q5_K_M, Q6_K, Q4_K_S, Q5_K_S, Q3_K_S/M/L, Q2_K_S,
IQ3_M, IQ2_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M, IQ4_NL, IQ4_XS, TQ1_0,
TQ2_0, Q2_0, Q4_0, Q5_0, Q8_0, ...). Plain types quantize every 2D/3D weight;
recipes refine the type by role, layer fraction and GQA/expert counts, exactly
as ``llama-quantize`` does without an imatrix (``has_imatrix`` is always False
here, matching a plain ``llama-quantize`` run). 1D / non-``weight`` tensors are
never quantized (``tensor_allows_quantization``). Counters (``i_attention_wv``,
``i_ffn_down``) advance in tensor order, as in the C loop.
"""
from __future__ import annotations

import quant_more as _qm
import quant_codecs as _qc

# Plain type name -> quantizer (from quant_codecs for the pre-existing types,
# quant_more for the new ones). Q5_K uses the pin's quantize_row_q5_K_ref
# (32-value groups); quant_codecs.q5_k keeps its own 16-group variant.
QUANTIZERS = {
    **_qm.QUANTIZERS,
    "Q6_K": _qc.q6_k, "Q8_0": _qc.q8_0, "IQ4_NL": _qc.iq4_nl,
    "Q2_0": _qc.q2_0, "Q5_K": _qm.q5_k_ref,
}
DEQUANTIZERS = dict(_qm.DEQUANTIZERS)
DEQUANTIZERS.update({"Q6_K": None, "Q8_0": None, "IQ4_NL": None, "Q2_0": None})


def category(name: str) -> str:
    """tensor_get_category, simplified to the roles the recipes distinguish."""
    if "attn_output.weight" in name:
        return "ATTN_OUT"
    if name == "output.weight" or name.endswith(".output.weight") or name.endswith("lm_head.weight"):
        return "OUTPUT"
    if "token_embd" in name:
        return "TOKEN_EMBD"
    if "attn_qkv.weight" in name:
        return "ATTN_QKV"
    if "attn_kv_b.weight" in name:
        return "ATTN_KV_B"
    if "attn_v.weight" in name:
        return "ATTN_V"
    if "attn_k.weight" in name:
        return "ATTN_K"
    if "attn_q.weight" in name:
        return "ATTN_Q"
    if "ffn_up" in name:
        return "FFN_UP"
    if "ffn_gate" in name:
        return "FFN_GATE"
    if "ffn_down" in name:
        return "FFN_DOWN"
    return "OTHER"


def allows_quantization(name: str, ndim: int) -> bool:
    return ndim >= 2 and name.endswith("weight")


# Plain type names: --quantize Q2_K means Q2_K everywhere (no MOSTLY_* rules).
_PLAIN = {"Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K", "Q8_0",
          "Q1_0", "Q4_1", "Q5_1", "IQ3_S", "IQ3_XXS"}

# get_new_type: the type a recipe starts from before role refinement.
_BASE = {
    "Q2_K": "Q2_K", "Q2_K_S": "Q2_K", "Q3_K_S": "Q3_K", "Q3_K_M": "Q3_K",
    "Q3_K_L": "Q3_K", "Q4_K_S": "Q4_K", "Q4_K_M": "Q4_K", "Q5_K_S": "Q5_K",
    "Q5_K_M": "Q5_K", "Q6_K": "Q6_K", "TQ1_0": "TQ1_0", "TQ2_0": "TQ2_0",
    "IQ3_XS": "IQ3_S", "IQ3_S": "IQ3_S", "IQ3_M": "IQ3_S",
    "IQ2_XXS": "IQ2_XXS", "IQ2_XS": "IQ2_XS", "IQ2_S": "IQ2_XS",
    "IQ2_M": "IQ2_S", "IQ1_S": "IQ1_S", "IQ1_M": "IQ1_M",
    "IQ4_NL": "IQ4_NL", "IQ4_XS": "IQ4_XS", "Q2_0": "Q2_0", "Q4_0": "Q4_0",
    "Q5_0": "Q5_0", "Q8_0": "Q8_0", "Q1_0": "Q1_0", "Q4_1": "Q4_1",
    "Q5_1": "Q5_1", "Q8_K": "Q8_K",
}


def _use_more_bits(i_layer: int, n_layers: int) -> bool:
    return i_layer < n_layers // 8 or i_layer >= 7 * n_layers // 8 or (i_layer - n_layers // 8) % 3 == 2


class Recipe:
    """Stateful role->type resolver; feed tensors in model order."""

    def __init__(self, name: str, *, n_gqa: int = 1, n_expert: int = 1,
                 n_layers: int = 1, tied_embeddings: bool = False):
        if name not in _BASE and name not in QUANTIZERS:
            raise ValueError(f"unknown --quantize value {name!r}")
        self.name = name
        self.base = _BASE.get(name, name)  # plain type: no refinement
        self.n_gqa, self.n_expert, self.n_layers = n_gqa, n_expert, n_layers
        self.tied_embeddings = tied_embeddings
        self.i_attn_wv = 0
        self.i_ffn_down = 0
        self.i_ffn_gate = 0
        self.i_ffn_up = 0
        self.n_attn_wv = max(1, n_layers)

    def _attn_v(self, t: str) -> str:
        f, r = self.name, self.base
        if f in ("IQ2_XXS", "IQ2_XS", "IQ1_S", "IQ2_S", "IQ2_M", "IQ1_M"):
            if self.n_gqa >= 4 or self.n_expert >= 4:
                return "Q4_K"
            return "IQ3_S" if f in ("IQ2_S", "IQ2_M") else "Q2_K"
        if f == "Q2_K":
            return "Q4_K" if self.n_gqa >= 4 else "Q3_K"
        if f == "Q2_K_S" and self.n_gqa >= 4:
            return "Q4_K"
        if f == "IQ3_XXS":
            return "Q4_K" if self.n_gqa >= 4 else "IQ3_S"
        if f in ("IQ3_XS", "IQ3_S") and self.n_gqa >= 4:
            return "Q4_K"
        if f == "IQ3_M":
            return "Q4_K"
        if f == "Q3_K_M":
            return "Q5_K" if self.i_attn_wv < 2 else "Q4_K"
        if f == "Q3_K_L":
            return "Q5_K"
        if f in ("IQ4_NL", "IQ4_XS") and self.n_gqa >= 4:
            return "Q5_K"
        if f in ("Q4_K_M", "Q5_K_M") and _use_more_bits(self.i_attn_wv, self.n_attn_wv):
            return "Q6_K"
        if f == "Q4_K_S" and self.i_attn_wv < 4:
            return "Q5_K"
        return r

    def _ffn_down(self, t: str) -> str:
        f, r = self.name, self.base
        i_layer = self.i_ffn_down % max(1, self.n_layers)
        n_layer = max(1, self.n_layers)
        if f == "Q2_K":
            return "Q3_K"
        if f == "Q2_K_S":
            return "Q4_K" if i_layer < n_layer // 8 else r
        if f == "IQ3_XXS":
            return "Q4_K" if i_layer < n_layer // 8 else "Q3_K"
        if f == "Q3_K_M":
            if i_layer < n_layer // 16:
                return "Q5_K"
            return "Q4_K" if _use_more_bits(i_layer, n_layer) else "Q3_K"
        if f == "IQ3_M" and (i_layer < n_layer // 8 or _use_more_bits(i_layer, n_layer)):
            return "Q4_K"
        if f == "Q3_K_L":
            return "Q5_K"
        if f == "Q4_K_M":
            return "Q6_K" if _use_more_bits(i_layer, n_layer) else r
        if i_layer < n_layer // 8 and f in ("IQ4_NL", "IQ4_XS"):
            return "Q5_K"
        if f == "Q5_K_M" and _use_more_bits(i_layer, n_layer):
            return "Q6_K"
        if f == "Q4_K_S" and i_layer < n_layer // 8:
            return "Q5_K"
        if f in ("IQ2_XXS", "IQ2_XS", "IQ1_S", "IQ2_S", "IQ2_M", "IQ1_M") \
                and self.i_ffn_down < self.n_layers // 8:
            return "IQ3_S" if f in ("IQ2_S", "IQ2_M") else "Q2_K"
        return r

    def type_for(self, name: str, ndim: int = 2) -> str:
        """ggml type for a tensor (the base type for plain --quantize values)."""
        if not allows_quantization(name, ndim) or self.name in _PLAIN:
            return self.base
        cat = category(name)
        f, r = self.name, self.base
        # Experts (3D tensors) keep the base type in every recipe.
        if ndim >= 3:
            return r
        if cat == "OUTPUT" or (self.tied_embeddings and cat == "TOKEN_EMBD"):
            if f in ("IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ2_S", "IQ2_M", "IQ1_M"):
                return "Q5_K"
            return "Q6_K" if r != "Q8_0" else "Q8_0"
        if cat == "TOKEN_EMBD":
            if f in ("IQ2_XXS", "IQ2_XS", "IQ1_S", "IQ1_M"):
                return "Q2_K"
            if f in ("IQ2_S", "IQ2_M"):
                return "IQ3_S"
            if f == "IQ3_XXS":
                return "IQ3_S"
            if f in ("TQ1_0", "TQ2_0", "Q2_0"):
                return "Q4_K"
            return r
        if cat == "ATTN_V":
            t = self._attn_v(r)
            self.i_attn_wv += 1
            return t
        if cat == "ATTN_K":
            self.i_attn_wv += 1
            if self.n_expert == 8:
                return "Q8_0"
            if f == "IQ3_XS":
                return "IQ3_XXS"
            if f == "IQ3_XXS":
                return "IQ2_S"
            return self._attn_v(r)
        if cat == "ATTN_Q":
            if f == "IQ3_XS":
                return "IQ3_XXS"
            if f == "IQ3_XXS":
                return "IQ2_S"
            return r
        if cat == "ATTN_OUT":
            if self.n_expert == 8 and f in (
                    "Q2_K", "IQ3_XS", "IQ3_XXS", "Q3_K_S", "Q3_K_M", "IQ4_NL",
                    "Q4_K_S", "Q4_K_M", "IQ3_S", "IQ3_M", "IQ4_XS"):
                return "Q5_K"
            if f == "Q2_K":
                return "Q3_K"
            if f == "IQ3_XXS":
                return "IQ3_S"
            if f == "Q3_K_M":
                return "Q4_K"
            if f == "Q3_K_L":
                return "Q5_K"
            if f == "IQ3_M":
                return "Q4_K"
            return r
        if cat == "ATTN_QKV":
            if f in ("Q3_K_M", "Q3_K_L", "IQ3_M"):
                return "Q4_K"
            if f == "Q4_K_M":
                return "Q5_K"
            if f == "Q5_K_M":
                return "Q6_K"
            return r
        if cat == "FFN_DOWN":
            t = self._ffn_down(r)
            self.i_ffn_down += 1
            return t
        if cat in ("FFN_GATE", "FFN_UP"):
            i_layer = (self.i_ffn_gate if cat == "FFN_GATE" else self.i_ffn_up) % max(1, self.n_layers)
            if cat == "FFN_GATE":
                self.i_ffn_gate += 1
            else:
                self.i_ffn_up += 1
            if f == "IQ3_XS" and self.n_layers // 8 <= i_layer < 7 * self.n_layers // 8:
                return "IQ3_XXS"
            return r
        return r

    def quantize(self, name: str, values, ndim: int = 2) -> bytes:
        """Quantize one tensor by role; values are flat float32 row-major."""
        return QUANTIZERS[self.type_for(name, ndim)](values)
