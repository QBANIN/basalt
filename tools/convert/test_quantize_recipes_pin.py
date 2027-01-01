"""Pin-exact mapping checks vs src/llama-quant.cpp @ 3cf03257.

Values below are hand-derived from llama_tensor_get_type_impl (dense model,
n_layers=24, n_gqa=2, tied embeddings, no imatrix unless stated). The
counter-based branches (attn_v / ffn_down) are exercised with one shared
state dict, exactly as quantize_tensors drives them.
"""
import sys

sys.path.insert(0, __file__.rsplit("/", 2)[0])

import quant_new as Q
from quantize_recipes import classify, get_layer_type, quantize_tensors


def _dump(recipe, names, **kw):
    state = {"i_attention_wv": 0, "i_ffn_down": 0, "i_ffn_gate": 0, "i_ffn_up": 0,
             "n_attention_wv": kw.get("n_layers", 24),
             "n_ffn_down": kw.get("n_layers", 24),
             "n_ffn_gate": kw.get("n_layers", 24),
             "n_ffn_up": kw.get("n_layers", 24)}
    out = {}
    for name in names:
        out[name] = get_layer_type(recipe, name, state=state, **kw)
        if classify(name) in ("ATTENTION_V", "ATTENTION_QKV", "ATTENTION_KV_B"):
            state["i_attention_wv"] = state.get("i_attention_wv", 0) + 1
        if classify(name) == "FFN_DOWN":
            state["i_ffn_down"] = state.get("i_ffn_down", 0) + 1
        if classify(name) == "FFN_GATE":
            state["i_ffn_gate"] = state.get("i_ffn_gate", 0) + 1
        if classify(name) == "FFN_UP":
            state["i_ffn_up"] = state.get("i_ffn_up", 0) + 1
    return out


def test_tied_token_embd_takes_output_rule():
    # C++: has_tied_embeddings && TOKEN_EMBD -> OUTPUT rule (Q5_K / Q6_K / Q8_0).
    # Qwen2.5-0.5B hidden 896 % 256 != 0 -> Q8_0 (the verifier's 1/290 diff);
    # a divisible ncols takes the Q6_K arm instead.
    assert get_layer_type("Q5_K_S", "token_embd.weight", n_layers=24, ncols=896) == "Q8_0"
    assert get_layer_type("IQ3_M", "token_embd.weight", n_layers=24, ncols=896) == "Q8_0"
    assert get_layer_type("Q4_K_M", "token_embd.weight", n_layers=24, ncols=896) == "Q8_0"
    assert get_layer_type("Q5_K_S", "token_embd.weight", n_layers=24, ncols=256) == "Q6_K"
    # Untied: the TOKEN_EMBD branch (default type for Q5_K_S / IQ3_M).
    assert get_layer_type("Q5_K_S", "token_embd.weight", n_layers=24,
                          has_tied_embeddings=False) == "Q5_K"
    assert get_layer_type("IQ3_M", "token_embd.weight", n_layers=24,
                          has_tied_embeddings=False) == "IQ3_S"
    assert get_layer_type("IQ2_XXS", "token_embd.weight", n_layers=24,
                          has_tied_embeddings=False) == "Q2_K"


def test_output_rule():
    # IQ ftypes -> Q5_K, others -> Q6_K, incompatible ne[0] -> Q8_0.
    assert get_layer_type("IQ2_XXS", "output.weight", n_layers=24, ncols=256) == "Q5_K"
    assert get_layer_type("IQ4_XS", "output.weight", n_layers=24, ncols=256) == "Q6_K"
    assert get_layer_type("IQ4_NL", "output.weight", n_layers=24, ncols=100) == "Q8_0"
    assert get_layer_type("Q8_0", "output.weight", n_layers=24, ncols=256) == "Q8_0"


def test_ffn_down_counter_not_layer_heuristic():
    # Q3_K_M: i < n/16 -> Q5_K; non-FALCON -> Q4_K afterwards (no use_more_bits).
    assert get_layer_type("Q3_K_M", "blk.0.ffn_down.weight", n_layers=24) == "Q5_K"
    assert get_layer_type("Q3_K_M", "blk.1.ffn_down.weight", n_layers=24) == "Q4_K"
    assert get_layer_type("Q3_K_M", "blk.12.ffn_down.weight", n_layers=24) == "Q4_K"
    # Q3_K_L (non-FALCON): always Q5_K. Q3_K_S: no branch, default Q3_K.
    assert get_layer_type("Q3_K_L", "blk.12.ffn_down.weight", n_layers=24) == "Q5_K"
    assert get_layer_type("Q3_K_S", "blk.0.ffn_down.weight", n_layers=24) == "Q3_K"
    # IQ4_*: i < n/8 and no imatrix -> Q5_K.
    assert get_layer_type("IQ4_XS", "blk.0.ffn_down.weight", n_layers=24) == "Q5_K"
    assert get_layer_type("IQ4_XS", "blk.12.ffn_down.weight", n_layers=24) == "IQ4_XS"
    assert get_layer_type("IQ4_XS", "blk.0.ffn_down.weight", n_layers=24,
                          has_imatrix=True) == "IQ4_XS"
    # Q4_K_M / Q5_K_M: use_more_bits on the counter; layer 3 of 24 is a
    # use_more_bits layer ((3-3)%3==0 -> False), layer 5 is ((5-3)%3==2).
    assert get_layer_type("Q4_K_M", "blk.5.ffn_down.weight", n_layers=24) == "Q6_K"
    assert get_layer_type("Q4_K_M", "blk.3.ffn_down.weight", n_layers=24) == "Q4_K"


def test_attn_v_counter_sequence():
    # Q4_K_M, n_attention_wv=24: use_more_bits(idx, 24) is True for
    # idx 0,1,2 (idx < 3) and 5 ((5-3)%3==2), False for 3,4.
    names = [f"blk.{i}.attn_v.weight" for i in range(6)]
    out = _dump("Q4_K_M", names, n_layers=24, n_gqa=2)
    assert [out[n] for n in names] == ["Q6_K", "Q6_K", "Q6_K", "Q4_K", "Q4_K", "Q6_K"]
    # Q3_K_M: first two attn_v -> Q5_K, rest -> Q4_K.
    out = _dump("Q3_K_M", names[:4], n_layers=24, n_gqa=2)
    assert [out[n] for n in names[:4]] == ["Q5_K", "Q5_K", "Q4_K", "Q4_K"]
    # Q4_K_S: idx < 4 -> Q5_K.
    out = _dump("Q4_K_S", names[:5], n_layers=24, n_gqa=2)
    assert [out[n] for n in names[:5]] == ["Q5_K"] * 4 + ["Q4_K"]


def test_attn_v_qkv_kv_b_are_attn_v_like():
    assert get_layer_type("Q2_K", "blk.0.attn_qkv.weight", n_layers=24, n_gqa=2) == "Q3_K"
    assert get_layer_type("Q2_K", "blk.0.attn_kv_b.weight", n_layers=24, n_gqa=8) == "Q4_K"
    assert get_layer_type("IQ2_XS", "blk.0.attn_qkv.weight", n_layers=24, n_gqa=2) == "Q2_K"


def test_attn_output_and_k():
    assert get_layer_type("Q2_K", "blk.0.attn_output.weight", n_layers=24) == "Q3_K"
    assert get_layer_type("Q3_K_L", "blk.0.attn_output.weight", n_layers=24) == "Q5_K"
    # IQ branch: IQ2_XXS/IQ2_XS fall through to the default type, not Q2_K.
    assert get_layer_type("IQ2_XS", "blk.0.attn_output.weight", n_layers=24) == "IQ2_XS"
    assert get_layer_type("IQ2_XXS", "blk.0.attn_output.weight", n_layers=24) == "IQ2_XXS"
    assert get_layer_type("IQ3_XS", "blk.0.attn_k.weight", n_layers=24) == "IQ3_XXS"
    assert get_layer_type("IQ3_XS", "blk.0.attn_k.weight", n_layers=24,
                          n_expert=8) == "Q8_0"


def test_resolve_type_qk_branches():
    s = Q.RecipeState(n_layer=32, n_gqa=2)
    assert Q.resolve_type("Q4_K_M", "blk.0.attn_v.weight", s) == "Q6_K"
    assert Q.resolve_type("Q4_K_M", "blk.1.attn_v.weight", s) == "Q6_K"
    assert Q.resolve_type("Q4_K_M", "blk.2.attn_v.weight", s) == "Q6_K"
    assert Q.resolve_type("Q4_K_M", "blk.3.attn_v.weight", s) == "Q6_K"  # 3 < 32//8
    assert Q.resolve_type("Q4_K_M", "blk.4.attn_v.weight", s) == "Q4_K"  # (4-4)%3 == 0
    assert s.i_attention_wv == 5
    s = Q.RecipeState(n_layer=24, n_gqa=2, has_tied_embeddings=True)
    assert Q.resolve_type("Q5_K_S", "token_embd.weight", s, ne0=151936) == "Q8_0"
    assert Q.resolve_type("Q5_K_S", "token_embd.weight",
                          Q.RecipeState(n_layer=24, n_gqa=2,
                                        has_tied_embeddings=False),
                          ne0=256) == "Q5_K"
    assert Q.resolve_type("Q2_K_S", "blk.0.ffn_down.weight",
                          Q.RecipeState(n_layer=24)) == "Q4_K"
    assert Q.resolve_type("Q6_K", "blk.5.ffn_gate.weight",
                          Q.RecipeState(n_layer=32)) == "Q6_K"
    assert Q.resolve_type("Q4_K_M", "blk.0.attn_v.weight",
                          Q.RecipeState(n_layer=32), pure=True) == "Q4_K"


def test_quantize_tensors_tied_embd():
    import numpy as np
    rng = np.random.default_rng(0)
    tensors = {"token_embd.weight": rng.standard_normal((256, 256)).astype("float32") * 0.1}
    assert quantize_tensors(tensors, "Q5_K_S", n_layers=24)["token_embd.weight"][1] == "Q6_K"
    tensors["output.weight"] = rng.standard_normal((256, 256)).astype("float32") * 0.1
    assert quantize_tensors(tensors, "Q5_K_S", n_layers=24)["token_embd.weight"][1] == "Q5_K"


def test_quantize_tensors_reverse_order_uses_counter():
    # Counters start at 0, so visit order (not blk.N) decides: the first
    # ffn_down seen is layer 0 for Q3_K_M (i < n/16 -> Q5_K).
    import numpy as np
    rng = np.random.default_rng(0)
    tensors = {f"blk.{i}.ffn_down.weight": rng.standard_normal((256, 256)).astype("float32") * 0.1
               for i in (5, 0, 1)}
    out = quantize_tensors(tensors, "Q3_K_M", n_layers=24)
    assert [out[n][1] for n in tensors] == ["Q5_K", "Q4_K", "Q4_K"]
