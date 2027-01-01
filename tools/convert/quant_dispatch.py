"""Split from quant_new.py (ggml-quants.c @ pin 3cf03257)."""
import numpy as np
from quant_helpers import *  # noqa: F401,F403
from quant_legacy import *  # noqa: F401,F403
from quant_k import *  # noqa: F401,F403
from quant_tq import *  # noqa: F401,F403
from quant_iq2_dequant import *  # noqa: F401,F403
from quant_iq3 import *  # noqa: F401,F403
from quant_iq1 import *  # noqa: F401,F403
from quant_iq4 import *  # noqa: F401,F403
from quant_ptq import *  # noqa: F401,F403
# ggml_type ids (ggml/include/ggml.h @ pin 3cf03257) and block geometry.

GGML_QNT_VERSION = 2  # GGML_QNT_VERSION: general.quantization_version written by llama-quantize



TYPE_IDS = {

    "F32": 0, "F16": 1, "Q4_0": 2, "Q4_1": 3, "Q5_0": 6, "Q5_1": 7, "Q8_0": 8,

    "Q2_K": 10, "Q3_K": 11, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "Q8_K": 15,

    "IQ2_XXS": 16, "IQ2_XS": 17, "IQ3_XXS": 18, "IQ1_S": 19, "IQ4_NL": 20,

    "IQ3_S": 21, "IQ2_S": 22, "IQ4_XS": 23, "IQ1_M": 29, "TQ1_0": 34, "TQ2_0": 35,

    "Q1_0": 41, "Q2_0": 42, "PTQ1_0": 143,

}

BLOCK_GEOMETRY = {  # name -> (block elems, block bytes)

    "Q1_0": (128, 18), "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22),

    "Q5_1": (32, 24), "Q8_0": (32, 34), "Q2_0": (64, 18), "Q2_K": (256, 84),

    "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210),

    "Q8_K": (256, 292), "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98),

    "IQ1_S": (256, 50), "IQ4_NL": (32, 18), "IQ3_S": (256, 110), "IQ2_S": (256, 82),

    "IQ4_XS": (256, 136), "IQ1_M": (256, 56), "TQ1_0": (256, 54), "TQ2_0": (256, 66),

    "PTQ1_0": (128, 28),

}



QUANTIZERS = {

    "Q1_0": q1_0, "Q4_0": q4_0, "Q4_1": q4_1, "Q5_0": q5_0, "Q5_1": q5_1,

    "Q2_K": q2_k, "Q3_K": q3_k, "Q4_K": q4_k, "Q5_K": q5_k_ref, "Q8_K": q8_k,

    "IQ2_XXS": iq2_xxs, "IQ2_XS": iq2_xs, "IQ3_XXS": iq3_xxs, "IQ1_S": iq1_s,

    "IQ4_NL": iq4_nl_ref, "IQ3_S": iq3_s, "IQ2_S": iq2_s, "IQ4_XS": iq4_xs,

    "IQ1_M": iq1_m, "TQ1_0": tq1_0, "TQ2_0": tq2_0, "PTQ1_0": ptq1_0,

}

DEQUANTIZERS = {

    "Q1_0": dequantize_q1_0, "Q4_0": dequantize_q4_0, "Q4_1": dequantize_q4_1,

    "Q5_0": dequantize_q5_0, "Q5_1": dequantize_q5_1, "Q2_K": dequantize_q2_k,

    "Q3_K": dequantize_q3_k, "Q4_K": dequantize_q4_k, "Q5_K": dequantize_q5_k,

    "Q8_K": dequantize_q8_k, "IQ2_XXS": dequantize_iq2_xxs, "IQ2_XS": dequantize_iq2_xs,

    "IQ3_XXS": dequantize_iq3_xxs, "IQ1_S": dequantize_iq1_s, "IQ4_NL": dequantize_iq4_nl,

    "IQ3_S": dequantize_iq3_s, "IQ2_S": dequantize_iq2_s, "IQ4_XS": dequantize_iq4_xs,

    "IQ1_M": dequantize_iq1_m, "TQ1_0": dequantize_tq1_0, "TQ2_0": dequantize_tq2_0,

    "PTQ1_0": dequantize_ptq1_0,

}





def quantize_values(type_name, values):

    """float32 values (length a multiple of the block) -> packed bytes of `type_name`."""

    fn = QUANTIZERS.get(type_name)

    if fn is None:

        raise ValueError(f"no quant_new quantizer for {type_name}")

    return fn(np.ascontiguousarray(values, dtype=np.float32).reshape(-1))





def dequantize_values(type_name, data):

    fn = DEQUANTIZERS.get(type_name)

    if fn is None:

        raise ValueError(f"no quant_new dequantizer for {type_name}")

    return fn(bytes(data))





# llama_ftype ids (llama.h enum, in declaration order) and the default type of each

# MOSTLY_* recipe (llama_ftype_get_default_type, src/llama-quant.cpp).

FTYPE_IDS = {

    "Q4_0": 1, "Q4_1": 2, "Q5_0": 3, "Q5_1": 4, "Q8_0": 5, "Q2_K": 6, "Q3_K_S": 7,

    "Q3_K_M": 8, "Q3_K_L": 9, "Q4_K_S": 10, "Q4_K_M": 11, "Q5_K_S": 12, "Q5_K_M": 13,

    "Q6_K": 14, "Q2_K_S": 15, "IQ2_XXS": 16, "IQ2_XS": 17, "IQ3_XXS": 18, "IQ1_S": 19,

    "IQ4_NL": 20, "IQ3_S": 21, "IQ2_S": 22, "IQ4_XS": 23, "IQ3_M": 24, "IQ2_M": 25,

    "IQ1_M": 26, "BF16": 27, "F16": 28, "TQ1_0": 29, "TQ2_0": 30, "Q1_0": 31,

    "Q2_0": 32, "MXFP4_MOE": 33, "IQ3_XS": 34, "F32": 0,

}

FTYPE_DEFAULTS = {

    "Q1_0": "Q1_0", "Q2_0": "Q2_0", "Q4_0": "Q4_0", "Q4_1": "Q4_1", "Q5_0": "Q5_0",

    "Q5_1": "Q5_1", "Q8_0": "Q8_0", "Q2_K": "Q2_K", "Q2_K_S": "Q2_K", "Q3_K_S": "Q3_K",

    "Q3_K_M": "Q3_K", "Q3_K_L": "Q3_K", "Q4_K_S": "Q4_K", "Q4_K_M": "Q4_K",

    "Q5_K_S": "Q5_K", "Q5_K_M": "Q5_K", "Q6_K": "Q6_K", "IQ2_XXS": "IQ2_XXS",

    "IQ2_XS": "IQ2_XS", "IQ2_S": "IQ2_XS", "IQ2_M": "IQ2_S", "IQ3_XXS": "IQ3_XXS",

    "IQ1_S": "IQ1_S", "IQ1_M": "IQ1_M", "IQ4_NL": "IQ4_NL", "IQ4_XS": "IQ4_XS",

    "IQ3_S": "IQ3_S", "IQ3_M": "IQ3_S", "IQ3_XS": "IQ3_S", "TQ1_0": "TQ1_0",

    "TQ2_0": "TQ2_0", "BF16": "BF16", "F16": "F16", "F32": "F32",

}

# The MOSTLY_* recipes this module implements: the IQ/TQ ones whose quantizers live

# here. Other ftypes resolve to their default type only.

# K-quants and legacy ftypes: resolve_type delegates these to
# quantize_recipes.get_layer_type (the full llama_tensor_get_type_impl).
_QK_RECIPES = {"Q2_K", "Q2_K_S", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_K_S",
               "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_0", "Q1_0", "Q2_0",
               "Q4_0", "Q4_1", "Q5_0", "Q5_1"}

MOSTLY_RECIPES = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M",

                  "IQ3_XXS", "IQ3_S", "IQ3_XS", "IQ3_M", "IQ4_NL", "IQ4_XS",

                  "TQ1_0", "TQ2_0"}





def tensor_category(name):

    """llama-quant.cpp tensor_get_category, by name pattern."""

    if name == "output.weight":
        return "OUTPUT"

    if name in ("token_embd.weight", "per_layer_token_embd.weight"):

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

    if "attn_output.weight" in name:

        return "ATTN_OUTPUT"

    if "ffn_up" in name:

        return "FFN_UP"

    if "ffn_gate" in name:

        return "FFN_GATE"

    if "ffn_down" in name:

        return "FFN_DOWN"

    return "OTHER"





class RecipeState:

    """The running counters llama-quant.cpp keeps while choosing types."""



    def __init__(self, n_layer=0, n_gqa=1, n_expert=0, has_imatrix=False, has_tied_embeddings=False):

        self.n_layer = n_layer

        self.n_gqa = n_gqa

        self.n_expert = n_expert

        self.has_imatrix = has_imatrix

        self.has_tied_embeddings = has_tied_embeddings

        self.i_attention_wv = 0

        self.i_ffn_down = 0

        self.i_ffn_gate = 0

        self.i_ffn_up = 0

        # totals (C: init_quantize_state_counters: n_ffn_* = n_layer_all,
        # n_attention_wv = count of attn_v-like tensors; default to n_layer
        # until a caller counts the real tensor list)
        self.n_attention_wv = n_layer

        self.n_ffn_down = n_layer

        self.n_ffn_gate = n_layer

        self.n_ffn_up = n_layer



    def layer_info(self, counter):
        """(layer, total) parsed from the name by llama-quant.cpp's layer_info:
        second element is the counter total (n_layer_all)."""
        import re
        m = re.match(r"blk\.(\d+)\.", self._name)
        total = getattr(self, "n_ffn_down", self.n_layer)
        return (int(m.group(1)), total) if m else (0, total)





def resolve_type(ftype, name, state, pure=False, ne0=None):

    """The ggml type llama-quant.cpp would pick for this tensor under MOSTLY_* `ftype`.



    Implements llama_tensor_get_type_impl: the IQ/TQ branches here and, for
    Q*_K and legacy ftypes, quantize_recipes.get_layer_type. `pure`

    skips the mixture entirely. Counters in `state` advance exactly as in C.

    """

    default = FTYPE_DEFAULTS[ftype]

    if pure:

        return default

    if ftype in _QK_RECIPES:

        from quantize_recipes import get_layer_type as _recipe_type

        _state = {
            "i_attention_wv": state.i_attention_wv,
            "i_ffn_down": state.i_ffn_down,
            "i_ffn_gate": state.i_ffn_gate,
            "i_ffn_up": state.i_ffn_up,
            "n_attention_wv": getattr(state, "n_attention_wv", state.n_layer),
            "n_ffn_down": getattr(state, "n_ffn_down", state.n_layer),
            "n_ffn_gate": getattr(state, "n_ffn_gate", state.n_layer),
            "n_ffn_up": getattr(state, "n_ffn_up", state.n_layer),
        }

        result = _recipe_type(ftype, name, n_layers=state.n_layer,
                              n_expert=state.n_expert, n_gqa=state.n_gqa,
                              ncols=ne0, state=_state,
                              has_imatrix=state.has_imatrix,
                              has_tied_embeddings=state.has_tied_embeddings)

        # Advance counters exactly as quantize_tensors / llama-quant.cpp.
        _cat = tensor_category(name)

        if _cat in ("ATTN_V", "ATTN_QKV", "ATTN_KV_B"):

            state.i_attention_wv += 1

        if _cat == "FFN_DOWN":

            state.i_ffn_down += 1

        if _cat == "FFN_GATE":

            state.i_ffn_gate += 1

        if _cat == "FFN_UP":

            state.i_ffn_up += 1

        return result

    if ftype not in MOSTLY_RECIPES:

        return default

    cat = tensor_category(name)

    state._name = name

    iq2 = ftype in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M")

    iq2_hi = ftype in ("IQ2_S", "IQ2_M")

    if cat == "OUTPUT" or (cat == "TOKEN_EMBD" and state.has_tied_embeddings):

        if ne0 is not None and ne0 % BLOCK_GEOMETRY[default][0] != 0:

            return "Q8_0"

        if ftype in ("IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ2_S", "IQ2_M", "IQ1_M"):

            return "Q5_K"

        return "Q6_K"

    if cat == "TOKEN_EMBD":

        if ftype in ("IQ2_XXS", "IQ2_XS", "IQ1_S", "IQ1_M"):

            return "Q2_K"

        if iq2_hi:

            return "IQ3_S"

        if ftype == "IQ3_XXS":

            return "IQ3_S"

        if ftype in ("TQ1_0", "TQ2_0"):

            return "Q4_K"

        return default

    if iq2 or ftype == "IQ1_S" or ftype == "IQ1_M":

        if cat in ("ATTN_V", "ATTN_QKV", "ATTN_KV_B"):

            if state.n_gqa >= 4 or state.n_expert >= 4:

                new = "Q4_K"

            else:

                new = "IQ3_S" if iq2_hi else "Q2_K"

            state.i_attention_wv += 1

            return new

        if state.n_expert == 8 and cat == "ATTN_K":

            return "Q4_K"

        if cat == "FFN_DOWN":
            if state.i_ffn_down < getattr(state, "n_ffn_down", 0) // 8:
                state.i_ffn_down += 1
                return "IQ3_S" if iq2_hi else "Q2_K"
            state.i_ffn_down += 1
            return default

        if cat == "ATTN_OUTPUT":

            if state.n_expert == 8:

                return "Q5_K"

            if ftype in ("IQ1_S", "IQ1_M"):

                return "IQ2_XXS"

            return "IQ3_S" if iq2_hi else default

        return default

    if cat in ("ATTN_V", "ATTN_QKV", "ATTN_KV_B"):

        if ftype == "IQ3_XXS":

            new = "Q4_K" if state.n_gqa >= 4 else ("IQ3_S" if not state.has_imatrix else "IQ3_XXS")

        elif ftype in ("IQ3_XS", "IQ3_S") and state.n_gqa >= 4:

            new = "Q4_K"

        elif ftype == "IQ3_M":

            new = "Q4_K"

        elif ftype in ("IQ4_NL", "IQ4_XS") and state.n_gqa >= 4:

            new = "Q5_K"

        else:

            new = default

        if state.n_expert == 8:

            new = "Q8_0"

        state.i_attention_wv += 1

        return new

    if cat == "ATTN_K":

        if state.n_expert == 8:

            return "Q8_0"

        if ftype == "IQ3_XS":

            return "IQ3_XXS"

        if ftype == "IQ3_XXS":

            return "IQ2_S"

        return default

    if cat == "ATTN_Q":

        if ftype == "IQ3_XS":

            return "IQ3_XXS"

        if ftype == "IQ3_XXS":

            return "IQ2_S"

        return default

    if cat == "FFN_DOWN":

        i_layer, n_layer = state.layer_info(0)

        if ftype == "IQ3_XXS" and not state.has_imatrix:

            new = "Q4_K" if i_layer < n_layer // 8 else "Q3_K"

        elif ftype == "IQ3_M" and i_layer < n_layer // 8:

            new = "Q4_K"

        elif ftype in ("IQ4_NL", "IQ4_XS") and i_layer < n_layer // 8 and not state.has_imatrix:

            new = "Q5_K"

        else:

            new = default

        state.i_ffn_down += 1

        return new

    if cat == "ATTN_OUTPUT":

        if state.n_expert == 8:

            if ftype in ("IQ3_XS", "IQ3_XXS", "IQ4_NL", "IQ4_XS", "IQ3_S", "IQ3_M"):

                return "Q5_K"

            return default

        if ftype == "IQ3_XXS":

            return "IQ3_S"

        if ftype == "IQ3_M":

            return "Q4_K"

        return default

    if cat in ("FFN_GATE", "FFN_UP"):

        i_layer, n_layer = state.layer_info(0)

        if ftype == "IQ3_XS" and n_layer // 8 <= i_layer < 7 * n_layer // 8:

            return "IQ3_XXS"

        return default

    return default

__all__ = [n for n in list(globals()) if not n.startswith('__')]
