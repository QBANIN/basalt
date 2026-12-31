"""Byte-exact cross-verification vs llama-quantize built from the pin
(3cf03257f219afbe7334045ff7c6a06ac68c627d). Skipped when the binary is absent
(env LLAMA_QUANTIZE, default /tmp/llama-build/bin/llama-quantize).

A synthetic F32 GGUF with a few 256x256 tensors is quantized by llama-quantize
and by quant_more/quantize_recipes; the tensor payloads must match byte for
byte (same quantize_row_*_ref implementations, same input values)."""
import os
import shutil
import subprocess
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

import quant_more as qm  # noqa: E402
from quantize_recipes import Recipe  # noqa: E402

LLAMA_QUANTIZE = os.environ.get("LLAMA_QUANTIZE", "/tmp/llama-build/bin/llama-quantize")
pytestmark = pytest.mark.skipif(not os.path.exists(LLAMA_QUANTIZE),
                                reason="llama-quantize not built")

rng = np.random.default_rng(42)
TENSORS = {}
for name in ("blk.0.attn_v.weight", "blk.0.attn_q.weight", "blk.0.ffn_down.weight",
             "token_embd.weight", "output.weight"):
    TENSORS[name] = (rng.standard_normal((256, 256)) * 0.5).astype(np.float32)

# gguf writer (minimal: header + kv + tensor infos, F32 tensors)
GGML_TYPE_F32 = 0


def _write_gguf(path, tensors):
    kv = [("general.architecture", "llama"), ("general.name", "xcheck"),
          ("llama.context_length", 512), ("llama.embedding_length", 256),
          ("llama.block_count", 1), ("llama.feed_forward_length", 256),
          ("llama.attention.head_count", 1), ("llama.attention.head_count_kv", 1),
          ("llama.attention.layer_norm_rms_epsilon", 1e-5),
          ("tokenizer.ggml.model", "llama"), ("tokenizer.ggml.tokens", ["<pad>", "a"]),
          ("tokenizer.ggml.eos_token_id", 0)]
    infos = []
    data = bytearray()
    offset = 0
    for name, arr in tensors.items():
        infos.append((name, arr.shape[::-1]))  # ggml dims: innermost first
        data += arr.astype("<f4").tobytes()
        offset += arr.nbytes
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(kv)))
        for k, v in kv:
            f.write(struct.pack("<Q", len(k.encode())) + k.encode())
            if isinstance(v, str):
                f.write(struct.pack("<I", 8) + struct.pack("<Q", len(v.encode())) + v.encode())
            elif isinstance(v, list):
                f.write(struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", len(v)))
                for s in v:
                    f.write(struct.pack("<Q", len(s.encode())) + s.encode())
            elif isinstance(v, int):
                f.write(struct.pack("<I", 4) + struct.pack("<I", v))
            elif isinstance(v, float):
                f.write(struct.pack("<I", 6) + struct.pack("<f", v))
        # tensor infos (data offsets filled below after header size known)
        blob = bytearray()
        for name, dims in infos:
            blob += struct.pack("<Q", len(name.encode())) + name.encode()
            blob += struct.pack("<I", len(dims))
            for d in dims:
                blob += struct.pack("<Q", d)
            blob += struct.pack("<I", GGML_TYPE_F32)
            blob += struct.pack("<Q", 0)  # offset placeholder
        # recompute offsets: data starts after header+kv+infos (infos built above)
        header_size = f.tell() + len(blob)
        pos = 0
        for i, (name, arr) in enumerate(tensors.items()):
            blob = blob[:]
            # patch offset of i-th info: find by scanning (offsets are 8-byte at fixed spots)
            # simpler: rebuild with correct offsets
            pass
        # rebuild infos with real offsets
        blob = bytearray()
        off = 0
        for name, arr in tensors.items():
            blob += struct.pack("<Q", len(name.encode())) + name.encode()
            blob += struct.pack("<I", len(arr.shape[::-1]))
            for d in arr.shape[::-1]:
                blob += struct.pack("<Q", d)
            blob += struct.pack("<I", GGML_TYPE_F32)
            blob += struct.pack("<Q", off)
            off += arr.nbytes
        f.write(bytes(blob))
        f.write(b"\x00" * ((32 - (f.tell() % 32)) % 32))
        f.write(bytes(data))


def _read_tensor(path, want):
    """Return (type_id, payload bytes) for tensor `want` from a GGUF file."""
    raw = open(path, "rb").read()
    _ver, n_t, n_kv = struct.unpack_from("<IQQ", raw, 4)
    pos = 24
    for _ in range(n_kv):
        klen, = struct.unpack_from("<Q", raw, pos); pos += 8 + klen
        vtype, = struct.unpack_from("<I", raw, pos); pos += 4
        if vtype == 8:
            slen, = struct.unpack_from("<Q", raw, pos); pos += 8 + slen
        elif vtype == 9:
            et, cnt = struct.unpack_from("<IQ", raw, pos); pos += 12
            for _ in range(cnt):
                slen, = struct.unpack_from("<Q", raw, pos); pos += 8 + slen
        elif vtype in (4, 5):
            pos += 4
        elif vtype == 6:
            pos += 4
        else:
            raise AssertionError(f"kv type {vtype}")
    infos = []
    for _ in range(n_t):
        nlen, = struct.unpack_from("<Q", raw, pos); pos += 8
        name = raw[pos:pos + nlen].decode(); pos += nlen
        ndim, = struct.unpack_from("<I", raw, pos); pos += 4
        dims = struct.unpack_from(f"<{ndim}Q", raw, pos); pos += 8 * ndim
        ttype, = struct.unpack_from("<I", raw, pos); pos += 4
        off, = struct.unpack_from("<Q", raw, pos); pos += 8
        infos.append((name, dims, ttype, off))
    data_start = (pos + 31) & ~31
    for name, dims, ttype, off in infos:
        if name == want:
            size = 256 * 256  # bytes read by caller via block table
            return ttype, raw[data_start + off:data_start + off + 10**9]
    raise KeyError(want)


@pytest.fixture(scope="module", autouse=True)
def _make(tmp_path_factory):
    src = tmp_path_factory.mktemp("x") / "src.gguf"
    _write_gguf(str(src), TENSORS)
    _make.path = src


def _write_imatrix(path, tensors):
    """Legacy imatrix: qw = 1.0 for every input (matches quant_more's qw=None)."""
    with open(path, "wb") as f:
        f.write(struct.pack("<i", len(tensors)))
        for name, arr in tensors.items():
            f.write(struct.pack("<i", len(name.encode())) + name.encode())
            f.write(struct.pack("<ii", 1, arr.shape[1]))
            f.write(np.ones(arr.shape[1], "<f4").tobytes())


@pytest.mark.parametrize("qtype,fn", [
    ("Q2_K", qm.q2_k), ("Q3_K", qm.q3_k), ("Q4_K", qm.q4_k), ("Q5_K", qm.q5_k_ref),
("IQ4_XS", qm.iq4_xs), ("IQ2_XXS", qm.iq2_xxs),
    ("IQ2_XS", qm.iq2_xs), ("IQ2_S", qm.iq2_s), ("IQ3_XXS", qm.iq3_xxs),
    ("IQ3_S", qm.iq3_s), ("IQ1_S", qm.iq1_s), ("IQ1_M", qm.iq1_m),
    ("TQ1_0", qm.tq1_0), ("TQ2_0", qm.tq2_0),
])
def test_plain_type_byte_exact(tmp_path, qtype, fn):
    out = tmp_path / "out.gguf"
    # llama-quantize recipes: IQ2_S (MOSTLY_IQ2_S) defaults to IQ2_XS, IQ2_M
    # defaults to IQ2_S; IQ3_XXS maps attn_q -> IQ2_S. Pick (recipe, tensor)
    # pairs whose produced type is the one under test.
    recipe, tensor = {"IQ2_S": ("IQ2_M", "blk.0.attn_q.weight"),
                      "IQ3_XXS": ("IQ3_XXS", "blk.0.attn_v.weight")}.get(
                          qtype, (qtype, "blk.0.attn_q.weight"))
    if qtype.startswith("IQ"):
        imu = tmp_path / "imu.bin"; _write_imatrix(str(imu), TENSORS)
        subprocess.run([LLAMA_QUANTIZE, "--imatrix", str(imu), str(_make.path), str(out), recipe],
                       check=True, capture_output=True, text=True)
    else:
        subprocess.run([LLAMA_QUANTIZE, str(_make.path), str(out), recipe],
                       check=True, capture_output=True, text=True)
    _, payload = _read_tensor(str(out), tensor)
    arr = TENSORS[tensor].reshape(-1)
    mine = fn(arr, np.ones_like(arr)) if qtype.startswith("IQ") else fn(arr)
    assert payload[:len(mine)] == mine, qtype


def test_recipe_q4_k_m_byte_exact(tmp_path):
    out = tmp_path / "out.gguf"
    subprocess.run([LLAMA_QUANTIZE, str(_make.path), str(out), "Q4_K_M"],
                   check=True, capture_output=True, text=True)
    r = Recipe("Q4_K_M", n_gqa=1, n_layers=1)
    for name, arr in TENSORS.items():
        _, payload = _read_tensor(str(out), name)
        t = r.type_for(name)
        from quantize_recipes import QUANTIZERS
        mine = QUANTIZERS[t](arr.reshape(-1))
        assert payload[:len(mine)] == mine, (name, t)
