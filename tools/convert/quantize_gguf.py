"""GGUF -> GGUF requantization with quant_new.py (llama-quantize @ pin 3cf03257).

    python3 tools/convert/quantize_gguf.py IN.gguf OUT.gguf IQ2_XS [--pure]
        [--tensor-type NAME=TYPE ...] [--n-layer N] [--n-gqa N] [--n-expert N]
        [--imatrix] [--tied-embeddings]

Quantizes every tensor that allows it (2D+ weights whose row length is a
multiple of the target block), dequantizing the source through ggufq and
requantizing with quant_new. Sets general.quantization_version = 2
(GGML_QNT_VERSION) and general.file_type to the llama_ftype id, as
llama-quantize does (src/llama-quant.cpp). 1D tensors (norms, biases) are
copied byte for byte, as in llama-quantize.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import ggufq  # noqa: E402
import quant_new as Q  # noqa: E402
from gguf_reader import GGUFFile, GGML_TYPES  # noqa: E402
from gguf_writer import GGUFWriter, TYPE_IDS  # noqa: E402

# Extra writer ids for the new types (gguf_writer.TYPE_IDS lacks them).
TYPE_IDS.update({k: v for k, v in Q.TYPE_IDS.items() if k not in TYPE_IDS})

# ggml_type -> quant_new quantizer, for types quant_new implements. Q8_0/Q6_K
# quantizers live in quant_codecs (the engine's own, ggml-faithful ones).
_EXTRA = {}
try:
    from quant_codecs import q6_k, q8_0  # noqa: E402
    _EXTRA = {"Q8_0": q8_0, "Q6_K": q6_k}
except Exception:  # pragma: no cover - quant_codecs needs numpy only
    pass


def _quantize(type_name, values):
    if type_name in _EXTRA:
        return _EXTRA[type_name](values)
    return Q.quantize_values(type_name, values)


def allows_quantization(t) -> bool:
    """llama-quant.cpp tensor_allows_quantization, simplified: 2D+ and not a
    norm/bias by name. Row length must divide the target block (checked by caller)."""
    if len(t.shape) < 2:
        return False
    if re.search(r"\.(weight|scale|bias)$", t.name) and "norm" in t.name:
        return False
    return True


def quantize_gguf(src: pathlib.Path, dst: pathlib.Path, ftype: str, *,
                  pure=False, overrides=None, n_layer=0, n_gqa=1, n_expert=0,
                  has_imatrix=False, has_tied_embeddings=False) -> dict:
    overrides = overrides or {}
    g = GGUFFile(src)
    state = Q.RecipeState(n_layer=n_layer, n_gqa=n_gqa, n_expert=n_expert,
                          has_imatrix=has_imatrix,
                          has_tied_embeddings=has_tied_embeddings)
    state.n_ffn_down = sum(1 for t in g.tensors if Q.tensor_category(t.name) == "FFN_DOWN")
    w = GGUFWriter(alignment=g.alignment)
    for key, val in g.metadata.items():
        if key in ("general.quantization_version", "general.file_type",
                   "split.no", "split.count", "split.tensors_count"):
            continue
        w.add(key, val, g.meta_types.get(key))
    w.add("general.quantization_version", Q.GGML_QNT_VERSION, "u32")
    w.add("general.file_type", Q.FTYPE_IDS[ftype], "u32")

    with src.open("rb") as fh:
        chosen = {}
        file_size = src.stat().st_size
        for idx, t in enumerate(g.tensors):
            if t.name in overrides:
                new_type = overrides[t.name]
            elif allows_quantization(t):
                new_type = Q.resolve_type(ftype, t.name, state, pure=pure, ne0=t.shape[0])
            else:
                new_type = t.type_name
            fh.seek(g.data_start + t.offset)
            nbytes = t.expected_bytes()
            if nbytes is None:  # unknown geometry: span to the next tensor (or EOF)
                later = [o for o in (x.offset for x in g.tensors[idx + 1:]) if o > t.offset]
                nbytes = (min(later) - t.offset) if later else file_size - g.data_start - t.offset
                nbytes -= nbytes % g.alignment
            raw = fh.read(nbytes) if nbytes else b""
            geom = Q.BLOCK_GEOMETRY.get(new_type)
            if (new_type != t.type_name and geom and t.shape[0] % geom[0] == 0
                    and len(t.shape) >= 2):
                values = ggufq.dequantize(np.frombuffer(raw, dtype=np.uint8),
                                          ggufq.GGMLQuantizationType[t.type_name])
                # GGUF stores ne[0] fastest; reshape to numpy (row-major) order, then
                # quantize row by row along ne[0], as llama-quantize does.
                values = np.ascontiguousarray(values.reshape(t.shape[::-1]),
                                              dtype=np.float32).reshape(-1)
                packed = _quantize(new_type, values)
                if len(packed) != t.elements // geom[0] * geom[1]:
                    raise ValueError(f"{t.name}: {new_type} packed {len(packed)} bytes, expected "
                                     f"{t.elements // geom[0] * geom[1]}")
                w.add_raw(t.name, list(t.shape), new_type, packed)
            else:
                w.add_raw(t.name, list(t.shape), t.type_name, raw)
            chosen[t.name] = new_type
    w.write(dst)
    return chosen


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("ftype", choices=sorted(Q.FTYPE_IDS))
    ap.add_argument("--pure", action="store_true")
    ap.add_argument("--tensor-type", action="append", default=[], metavar="NAME=TYPE")
    ap.add_argument("--n-layer", type=int, default=0)
    ap.add_argument("--n-gqa", type=int, default=1)
    ap.add_argument("--n-expert", type=int, default=0)
    ap.add_argument("--imatrix", action="store_true")
    ap.add_argument("--tied-embeddings", action="store_true")
    a = ap.parse_args(argv)
    overrides = {}
    for spec in a.tensor_type:
        name, _, typ = spec.partition("=")
        if not typ or typ not in Q.TYPE_IDS:
            ap.error(f"--tensor-type {spec}: unknown type {typ!r}")
        overrides[name] = typ
    quantize_gguf(pathlib.Path(a.src), pathlib.Path(a.dst), a.ftype, pure=a.pure,
                  overrides=overrides, n_layer=a.n_layer, n_gqa=a.n_gqa,
                  n_expert=a.n_expert, has_imatrix=a.imatrix,
                  has_tied_embeddings=a.tied_embeddings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
